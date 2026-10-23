# unlearn/ate.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import time

class IndexedSubset(Dataset):
    """
    Return (x, y, local_idx) for a subset.
    local_idx is 0..len(indices)-1, used to maintain [l_x, u_x] bounds.
    """
    def __init__(self, dataset: Dataset, indices: Sequence[int]):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        item = self.dataset[self.indices[i]]
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = item[0], item[1]
            return x, y, i
        raise ValueError("Dataset item must be at least (x, y).")


def _parse_xy(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
        return batch[0], batch[1]
    raise ValueError("Unsupported batch format. Expect (x, y, ...).")


def _parse_xyi(batch: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(batch, (list, tuple)) and len(batch) >= 3:
        return batch[0], batch[1], batch[2]
    raise ValueError("Unsupported forget batch format. Expect (x, y, idx).")


def snapshot_params(model: nn.Module, device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for n, p in model.named_parameters():
        t = p.detach().clone()
        if device is not None:
            t = t.to(device)
        out[n] = t
    return out


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """
    logits: [B, C]
    soft_targets: [B, C] or [B, S, C]
    """
    if soft_targets.dim() == 2:
        logp = F.log_softmax(logits, dim=-1)
        loss = -(soft_targets * logp).sum(dim=-1)  # [B]
    elif soft_targets.dim() == 3:
        logp = F.log_softmax(logits, dim=-1).unsqueeze(1)  # [B,1,C]
        loss = -(soft_targets * logp).sum(dim=-1)         # [B,S]
    else:
        raise ValueError(f"soft_targets must have dim 2 or 3, got {soft_targets.shape}")

    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unsupported reduction: {reduction}")


def soft_action_logprob(policy_output: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    """
    Surrogate policy log-prob for a soft action.

    policy_output:
      - raw logits with shape [B,C], or
      - normalized probabilities / soft targets with shape [B,C] or [B,S,C]
    soft_targets: [B,C] or [B,S,C]
    returns: [B] or [B,S]
    """
    if soft_targets.dim() not in (2, 3):
        raise ValueError(f"soft_targets must have dim 2 or 3, got {soft_targets.shape}")
    if policy_output.dim() not in (2, 3):
        raise ValueError(f"policy_output must have dim 2 or 3, got {policy_output.shape}")

    def _to_log_probs(x: torch.Tensor) -> torch.Tensor:
        probs_sum = x.sum(dim=-1)
        looks_like_probs = bool(torch.all(x >= 0.0)) and torch.allclose(
            probs_sum, torch.ones_like(probs_sum), atol=1e-4, rtol=1e-4
        )
        if looks_like_probs:
            return x.clamp_min(1e-8).log()
        return F.log_softmax(x, dim=-1)

    logp = _to_log_probs(policy_output)

    if soft_targets.dim() == 2:
        if logp.dim() != 2:
            raise ValueError(f"Expected policy_output with dim 2 for 2D soft_targets, got {policy_output.shape}")
        return (soft_targets * logp).sum(dim=-1)

    if logp.dim() == 2:
        logp = logp.unsqueeze(1)
    elif logp.dim() != 3:
        raise ValueError(f"Unsupported policy_output shape: {policy_output.shape}")

    return (soft_targets * logp).sum(dim=-1)


def build_policy_targets(
    labels: torch.Tensor,              # [B]
    num_classes: int,
    sample_size: int,
    default_value: float = 1e-8,
) -> torch.Tensor:
    """
    Build policy targets of the form [default, ..., 1, ..., default],
    then normalize so they define a valid soft action distribution.
    Returns [B,S,C].
    """
    B = labels.shape[0]
    policy = torch.full(
        (B, sample_size, num_classes),
        float(default_value),
        device=labels.device,
        dtype=torch.float32,
    )
    scatter_idx = labels.view(B, 1, 1).expand(B, sample_size, 1)
    policy.scatter_(2, scatter_idx, 1.0)
    policy = policy / policy.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return policy


def policy_target_logprob_from_labels(
    log_probs: torch.Tensor,
    labels: torch.Tensor,
    default_value: float,
    sample_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Equivalent to (build_policy_targets(labels, C, S, default_value) * log_probs).sum(-1)
    without materializing the [B,S,C] policy tensor.
    """
    if log_probs.dim() not in (2, 3):
        raise ValueError(f"log_probs must have dim 2 or 3, got {log_probs.shape}")

    C = log_probs.size(-1)
    default = float(default_value)
    denom = 1.0 + (C - 1) * default
    target_weight = 1.0 / denom
    default_weight = default / denom

    if log_probs.dim() == 2:
        label_logp = log_probs.gather(1, labels.view(-1, 1)).squeeze(1)
        out = default_weight * log_probs.sum(dim=-1) + (target_weight - default_weight) * label_logp
        if sample_size is not None:
            out = out.unsqueeze(1).expand(-1, int(sample_size))
        return out

    label_idx = labels.view(-1, 1, 1).expand(-1, log_probs.size(1), 1)
    label_logp = log_probs.gather(2, label_idx).squeeze(2)
    return default_weight * log_probs.sum(dim=-1) + (target_weight - default_weight) * label_logp


def build_soft_targets_from_confidences(
    orig_probs: torch.Tensor,          # [B, C]
    labels: torch.Tensor,              # [B]
    confidences: torch.Tensor,         # [B, S]
) -> torch.Tensor:
    """
    Build soft labels by:
      - set target-class probability directly to confidence
      - redistribute the remaining mass 1-confidence to non-target classes
        according to their original relative probabilities
    """
    B, C = orig_probs.shape
    S = confidences.shape[1]

    # Original probability of target class: [B, 1]
    p_y = orig_probs.gather(1, labels.unsqueeze(1)).clamp(max=1.0 - 1e-8)

    # Sum of non-target probabilities: [B, 1]
    non_target_sum = (1.0 - p_y).clamp_min(1e-8)

    # Remove target class from original probabilities
    non_target_probs = orig_probs.clone()
    non_target_probs.scatter_(1, labels.unsqueeze(1), 0.0)  # [B, C]

    # Normalize non-target probabilities among non-target classes
    non_target_ratio = non_target_probs / non_target_sum  # [B, C]

    # Allocate remaining mass 1-confidence to non-target classes
    soft = non_target_ratio.unsqueeze(1) * (1.0 - confidences).unsqueeze(-1)  # [B, S, C]

    # Set target class directly to confidence
    scatter_idx = labels.view(B, 1, 1).expand(B, S, 1)
    soft = soft.scatter(2, scatter_idx, confidences.unsqueeze(-1))

    return soft


@torch.no_grad()
def init_sampling_bounds(
    orig_model: nn.Module,
    forget_loader: DataLoader,
    device: torch.device,
    return_orig_probs: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Initialize [l_x, u_x] = [0, p_orig(y|x)] for each forget sample.
    Returns CPU tensors of shape [N_forget]. If return_orig_probs=True, also
    returns cached original probabilities [N_forget, C] on CPU.
    """
    orig_model.eval()
    n = len(forget_loader.dataset)
    lower = torch.zeros(n, dtype=torch.float32)
    upper = torch.zeros(n, dtype=torch.float32)
    orig_probs_cache: Optional[torch.Tensor] = None

    for batch in tqdm(forget_loader, desc="init-bounds", leave=False):
        x, y, idx = _parse_xyi(batch)
        x = x.to(device, non_blocking=True)
        y = torch.as_tensor(y, device=device).long()
        idx = torch.as_tensor(idx, dtype=torch.long)

        probs = F.softmax(orig_model(x), dim=-1)
        if return_orig_probs and orig_probs_cache is None:
            orig_probs_cache = torch.empty(n, probs.size(1), dtype=torch.float32)
        if orig_probs_cache is not None:
            orig_probs_cache[idx] = probs.detach().cpu()
        p_y = probs.gather(1, y.unsqueeze(1)).squeeze(1).detach().cpu()
        upper[idx] = p_y

    if return_orig_probs:
        if orig_probs_cache is None:
            raise RuntimeError("Cannot build orig_probs cache from an empty forget loader.")
        return lower, upper, orig_probs_cache
    return lower, upper


def normalize_group_rewards(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    rewards: [B,S]
    group-relative advantage for each forget sample across its s candidates.
    """
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps)


def _find_last_linear(model: nn.Module) -> nn.Linear:
    last_linear: Optional[nn.Linear] = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    if last_linear is None:
        raise ValueError("Cannot compute grad reward: model has no nn.Linear layer.")
    return last_linear


class LastLinearInputCache:
    """
    Cache the input activation of the final linear layer during existing forwards.
    This lets grad reward use the closed-form final-layer gradient without extra
    forward/backward passes.
    """
    def __init__(self, linear: nn.Linear) -> None:
        self.value: Optional[torch.Tensor] = None
        self._handle = linear.register_forward_hook(self._hook)

    def _hook(self, module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        if not inputs:
            raise ValueError("Final linear hook did not receive an input tensor.")
        self.value = inputs[0].detach()

    def pop(self) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("Final linear activation cache is empty.")
        value = self.value
        self.value = None
        return value

    def close(self) -> None:
        self._handle.remove()


@torch.no_grad()
def _build_retain_final_linear_grad_direction(
    logits_r: torch.Tensor,
    labels_r: torch.Tensor,
    features_r: torch.Tensor,
    include_bias: bool,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Return a unit vector with shape [C,D(+1)] for the retain CE gradient direction
    of the final linear layer.
    """
    grad_logits_r = F.softmax(logits_r.detach(), dim=-1)
    grad_logits_r = grad_logits_r.clone()
    grad_logits_r[torch.arange(labels_r.numel(), device=labels_r.device), labels_r] -= 1.0

    features_r = features_r.detach()
    if include_bias:
        ones_r = torch.ones(features_r.size(0), 1, device=features_r.device, dtype=features_r.dtype)
        features_r = torch.cat([features_r, ones_r], dim=1)

    retain_grad = torch.einsum("bc,bd->cd", grad_logits_r, features_r)
    retain_grad = retain_grad / max(int(features_r.size(0)), 1)
    return retain_grad / retain_grad.norm().clamp_min(eps)


@torch.no_grad()
def final_linear_grad_rewards(
    logits_f: torch.Tensor,
    soft_targets: torch.Tensor,
    features_f: torch.Tensor,
    retain_grad_direction: torch.Tensor,
    include_bias: bool,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Cosine similarity between each forget candidate's final-linear CE gradient and
    the cached retain final-linear CE gradient direction. Returns [B,S] in [-1,1].
    """
    probs_f = F.softmax(logits_f.detach(), dim=-1)
    grad_logits_f = probs_f.unsqueeze(1) - soft_targets.detach()  # [B,S,C]

    features_f = features_f.detach()
    if include_bias:
        ones = torch.ones(features_f.size(0), 1, device=features_f.device, dtype=features_f.dtype)
        features_f = torch.cat([features_f, ones], dim=1)

    dot = torch.einsum("bsc,cd,bd->bs", grad_logits_f, retain_grad_direction, features_f)
    cand_norm = grad_logits_f.norm(dim=-1) * features_f.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (dot / cand_norm.clamp_min(eps)).clamp(-1.0, 1.0)


def _next_batch(it, loader):
    try:
        batch = next(it)
    except StopIteration:
        it = iter(loader)
        batch = next(it)
    return batch, it


@dataclass
class ATEEpochStats:
    loss: float
    distill_loss: float
    policy_loss: float
    retain_loss: float
    reward_mean: float
    reward_loss_mean: float
    grad_reward_mean: float
    bound_width_mean: float


def ate_unlearning_epoch(
    model: nn.Module,
    orig_model: nn.Module,
    forget_loader: DataLoader,   # must return (x,y,local_idx)
    retain_loader: DataLoader,   # normal retain loader
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lower_bounds: torch.Tensor,  # CPU [N_forget]
    upper_bounds: torch.Tensor,  # CPU [N_forget]
    sample_size: int = 4,
    clip_eps: float = 0.2,
    forget_weight: float = 2.0,
    retain_weight: float = 1.0,
    policy_default: float = 0.0,
    orig_probs_cache: Optional[torch.Tensor] = None,
) -> ATEEpochStats:
    """
    One epoch of ATE unlearning.

    Reward:
      r_loss = normalized confidence reward for sampled forget targets
      r_grad = final-layer gradient alignment with retain batches
    """
    model.train()
    orig_model.eval()
    
    print(device)

    seen_batches = 0
    total_loss_t = torch.zeros((), device=device)
    total_distill_loss_t = torch.zeros((), device=device)
    total_policy_loss_t = torch.zeros((), device=device)
    total_retain_loss_t = torch.zeros((), device=device)
    total_reward_t = torch.zeros((), device=device)
    total_reward_loss_t = torch.zeros((), device=device)
    total_grad_reward_t = torch.zeros((), device=device)
    total_bound_width_t = torch.zeros((), device=device)

    retain_iter = iter(retain_loader)
    t = 0
    final_linear = _find_last_linear(model)
    activation_cache = LastLinearInputCache(final_linear)
    include_grad_bias = final_linear.bias is not None
    
    time0 = time.time()
    try:
        for batch_f in tqdm(forget_loader, desc="ate-unlearn", leave=False):
            

            
            t += 1
            batch_r, retain_iter = _next_batch(retain_iter, retain_loader)

            x_f, y_f, idx_f = _parse_xyi(batch_f)
            x_r, y_r = _parse_xy(batch_r)

            x_f = x_f.to(device, non_blocking=True)
            y_f = torch.as_tensor(y_f).long().to(device, non_blocking=True)
            idx_f_cpu = torch.as_tensor(idx_f, dtype=torch.long)
            idx_f = idx_f_cpu.to(device, non_blocking=True)

            x_r = x_r.to(device, non_blocking=True)
            y_r = torch.as_tensor(y_r).long().to(device, non_blocking=True)

            B = x_f.size(0)
            S = int(sample_size)

            # -----------------------------
            # Step 1: sample confidences and construct soft targets
            # -----------------------------
            with torch.no_grad():
                if orig_probs_cache is None:
                    p_orig = F.softmax(orig_model(x_f), dim=-1)                         # [B,C]
                    p_orig_y = p_orig.gather(1, y_f.unsqueeze(1)).squeeze(1)
                elif orig_probs_cache.device.type == "cpu":
                    p_orig_cpu = orig_probs_cache[idx_f_cpu]
                    y_f_cpu = y_f.detach().cpu()
                    p_orig_y = p_orig_cpu.gather(1, y_f_cpu.view(-1, 1)).squeeze(1).to(device, non_blocking=True)
                    p_orig = p_orig_cpu.to(device, non_blocking=True)
                else:
                    p_orig = orig_probs_cache[idx_f]
                    p_orig_y = p_orig.gather(1, y_f.unsqueeze(1)).squeeze(1)

                bounds_idx = idx_f_cpu if lower_bounds.device.type == "cpu" else idx_f
                low = lower_bounds[bounds_idx].to(device, non_blocking=True)
                up = torch.minimum(upper_bounds[bounds_idx].to(device, non_blocking=True), p_orig_y)
                low = torch.minimum(low, up)

                # Sample uniformly in logit space, then map back to probabilities.
                eps = 1e-6
                low_logit = torch.logit(low.clamp(min=eps, max=1.0 - eps))
                up_logit = torch.logit(up.clamp(min=eps, max=1.0 - eps))
                rand = torch.rand(B, S, device=device)
                rand = torch.sort(rand, dim=1).values
                confs_logit = low_logit.unsqueeze(1) + rand * (up_logit - low_logit).unsqueeze(1)
                confs = torch.sigmoid(confs_logit)                                      # [B,S], ordered low -> up
            
                soft_targets = build_soft_targets_from_confidences(p_orig, y_f, confs)  # [B,S,C]
            

            # -----------------------------
            # Step 2: retain loss + rewards
            # -----------------------------
            logits_r = model(x_r)
            features_r = activation_cache.pop()
            loss_retain = F.cross_entropy(logits_r, y_r, reduction="mean")
            with torch.no_grad():
                retain_grad_direction = _build_retain_final_linear_grad_direction(
                    logits_r, y_r, features_r, include_bias=include_grad_bias
                )

            logits_old = model(x_f)
            features_f = activation_cache.pop()
            logp_old_logits = F.log_softmax(logits_old, dim=-1)
            with torch.no_grad():
                logp_old = policy_target_logprob_from_labels(
                    logp_old_logits, y_f, policy_default, sample_size=S
                )  # [B,S]

            losses_f = -(soft_targets * logp_old_logits.unsqueeze(1)).sum(dim=-1)  # [B,S]

            conf_reward = -confs.detach()
            mean_conf_reward = conf_reward.mean(dim=1, keepdim=True)
            std_conf_reward = conf_reward.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-8)
            reward_loss = torch.tanh((conf_reward - mean_conf_reward) / std_conf_reward)  # [B,S] in [-1,1]
            
            
            grad_reward = final_linear_grad_rewards(
                logits_old,
                soft_targets,
                features_f,
                retain_grad_direction,
                include_bias=include_grad_bias,
            )
            mean_grad_reward = grad_reward.mean(dim=1, keepdim=True)
            std_grad_reward = grad_reward.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-8)
            grad_reward = torch.tanh((grad_reward - mean_grad_reward) / std_grad_reward)
            rewards = reward_loss
            advantages = normalize_group_rewards(rewards).detach()
            advantages = torch.where(grad_reward < 0.0, torch.full_like(advantages, -10.0), advantages)

            # print(advantages)
            # -----------------------------
            # Step 3: ATE policy-weighted distillation objective
            # -----------------------------
            optimizer.zero_grad(set_to_none=True)

            # Policy-ratio weighting over candidate forget targets.
            with torch.no_grad():
                logp_curr = policy_target_logprob_from_labels(
                    soft_targets.clamp_min(eps).log(), y_f, policy_default
                )
                ratio = torch.exp(logp_curr - logp_old)
                ratio_mean = ratio.mean(dim=1, keepdim=True)
                ratio_std = ratio.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
                ratio = torch.sigmoid((ratio - ratio_mean) / ratio_std)
                unclipped = ratio * advantages
                # unclipped = advantages
                clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
                objective = torch.minimum(unclipped, clipped)
                loss_policy = -objective.mean()
                topk = min(2, objective.size(1))
                topk_idx = torch.topk(objective, k=topk, dim=1).indices
                topk_mask = torch.zeros_like(objective, dtype=torch.bool)
                topk_mask.scatter_(1, topk_idx, True)
                distill_weights = torch.softmax(objective, dim=1)
                distill_weights = distill_weights * topk_mask.to(distill_weights.dtype)
                distill_weights = distill_weights / distill_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
            loss_distill = (distill_weights * losses_f).sum(dim=1).mean()
            loss_total = forget_weight * loss_distill + retain_weight * loss_retain

            
            
            loss_total.backward()
            optimizer.step()


            # -----------------------------
            # Step 4: update bounds
            # -----------------------------
            with torch.no_grad():
                pos = advantages >= 0.0
                has_pos = pos.any(dim=1)
                pos_min = confs.masked_fill(~pos, float("inf")).amin(dim=1)
                pos_max = confs.masked_fill(~pos, float("-inf")).amax(dim=1)
                new_lower = torch.where(has_pos, pos_min.clamp_min(0.0), low)
                new_upper = torch.where(has_pos, pos_max.clamp_max(1.0), up)
                if lower_bounds.device.type == "cpu":
                    lower_bounds[idx_f_cpu] = new_lower.detach().cpu()
                    upper_bounds[idx_f_cpu] = new_upper.detach().cpu()
                else:
                    lower_bounds[idx_f] = new_lower
                    upper_bounds[idx_f] = new_upper
                total_bound_width_t += (new_upper - new_lower).mean()

            total_loss_t += loss_total.detach()
            total_distill_loss_t += loss_distill.detach()
            total_policy_loss_t += loss_policy.detach()
            total_retain_loss_t += loss_retain.detach()
            total_reward_t += rewards.mean()
            total_reward_loss_t += reward_loss.mean()
            total_grad_reward_t += grad_reward.mean()
            seen_batches += 1
            
    finally:
        activation_cache.close()

    if seen_batches == 0:
        return ATEEpochStats(
            loss=0.0,
            distill_loss=0.0,
            policy_loss=0.0,
            retain_loss=0.0,
            reward_mean=0.0,
            reward_loss_mean=0.0,
            grad_reward_mean=0.0,
            bound_width_mean=0.0,
        )
        
    time10 = time.time()
    
    print(f"Total time for ate_unlearning_epoch: {time10 - time0:.3f} seconds")

    return ATEEpochStats(
        loss=float((total_loss_t / seen_batches).item()),
        distill_loss=float((total_distill_loss_t / seen_batches).item()),
        policy_loss=float((total_policy_loss_t / seen_batches).item()),
        retain_loss=float((total_retain_loss_t / seen_batches).item()),
        reward_mean=float((total_reward_t / seen_batches).item()),
        reward_loss_mean=float((total_reward_loss_t / seen_batches).item()),
        grad_reward_mean=float((total_grad_reward_t / seen_batches).item()),
        bound_width_mean=float((total_bound_width_t / seen_batches).item()),
    )
