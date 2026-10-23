from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet50


DEIT_TINY_TIMM_NAME = "deit_tiny_patch16_224"
BERT_TINY_HF_NAME = "prajjwal1/bert-tiny"
QWEN3_SMALL_HF_NAME = "Qwen/Qwen3-0.6B"


class BertTinyClassifier(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, pad_token_id: int = 0) -> None:
        super().__init__()
        self.pad_token_id = int(pad_token_id)
        try:
            from transformers import AutoConfig, AutoModel
        except ImportError as exc:
            raise ImportError(
                "bert_tiny requires transformers. Install it with: pip install transformers"
            ) from exc

        if pretrained:
            self.encoder = AutoModel.from_pretrained(BERT_TINY_HF_NAME)
            hidden = int(self.encoder.config.hidden_size)
            print(f"[model] initialized {BERT_TINY_HF_NAME} from pretrained weights")
        else:
            config = AutoConfig.from_pretrained(BERT_TINY_HF_NAME)
            self.encoder = AutoModel.from_config(config)
            hidden = int(config.hidden_size)
            print(f"[model] initialized {BERT_TINY_HF_NAME} without pretrained weights")
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, input_ids):
        attention_mask = (input_ids != self.pad_token_id).long()
        outputs = self.encoder(input_ids=input_ids.long(), attention_mask=attention_mask)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(pooled)


class Qwen3FourLayerClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        hf_name: str = QWEN3_SMALL_HF_NAME,
        num_hidden_layers: int = 4,
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoConfig, AutoModel
        except ImportError as exc:
            raise ImportError(
                "qwen3_0_5b requires transformers. Install it with: pip install transformers"
            ) from exc

        config = AutoConfig.from_pretrained(hf_name, trust_remote_code=True)
        config.num_hidden_layers = int(num_hidden_layers)
        if getattr(config, "pad_token_id", None) is None:
            config.pad_token_id = getattr(config, "eos_token_id", None)
        self.pad_token_id = int(config.pad_token_id)

        if pretrained:
            self.encoder = AutoModel.from_pretrained(hf_name, config=config, trust_remote_code=True)
            print(
                f"[model] initialized {hf_name} first {num_hidden_layers} layers "
                "from pretrained weights with a fresh classification head"
            )
        else:
            self.encoder = AutoModel.from_config(config, trust_remote_code=True)
            print(f"[model] initialized {hf_name} first {num_hidden_layers} layers without pretrained weights")
        self.classifier = nn.Linear(int(config.hidden_size), num_classes)

    def forward(self, input_ids):
        input_ids = input_ids.long()
        attention_mask = (input_ids != self.pad_token_id).long()
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        lengths = attention_mask.sum(dim=1).clamp_min(1) - 1
        pooled = outputs.last_hidden_state[torch.arange(input_ids.size(0), device=input_ids.device), lengths]
        return self.classifier(pooled)


def _build_timm_deit_tiny(num_classes: int, input_size: int, pretrained: bool = True) -> nn.Module:
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "diet_tiny/deit_tiny now uses the official timm DeiT model. "
            "Please install timm in your training environment, e.g. `pip install timm`."
        ) from exc

    model = timm.create_model(
        DEIT_TINY_TIMM_NAME,
        pretrained=pretrained,
        num_classes=num_classes,
        img_size=input_size,
    )
    if pretrained:
        print(
            f"[model] initialized {DEIT_TINY_TIMM_NAME} from ImageNet-1K pretrained weights "
            f"with num_classes={num_classes}, img_size={input_size}"
        )
    else:
        print(f"[model] initialized {DEIT_TINY_TIMM_NAME} without pretrained weights")
    return model


def build_model(
    name: str,
    num_classes: int,
    for_small_images: bool = True,
    input_size: Optional[int] = None,
    pretrained: Optional[bool] = None,
) -> nn.Module:
    name = name.lower().replace("-", "_")
    input_size = input_size or (32 if for_small_images else 64)
    if name == "resnet18":
        model = resnet18(weights=None, num_classes=num_classes)
    elif name == "resnet50":
        model = resnet50(weights=None, num_classes=num_classes)
    elif name in {"deit_tiny", "diet_tiny", "deit_tiny_patch16", "diet_tiny_patch16"}:
        return _build_timm_deit_tiny(
            num_classes=num_classes,
            input_size=input_size,
            pretrained=True if pretrained is None else pretrained,
        )
    elif name in {"bert_tiny", "bert_tiny_uncased"}:
        return BertTinyClassifier(
            num_classes=num_classes,
            pretrained=True if pretrained is None else pretrained,
        )
    elif name in {"qwen3_0_5b", "qwen3_0_6b", "qwen3_4layer"}:
        return Qwen3FourLayerClassifier(
            num_classes=num_classes,
            pretrained=True if pretrained is None else pretrained,
        )
    else:
        raise ValueError("model must be one of: resnet18, resnet50, deit_tiny/diet_tiny, bert_tiny, qwen3_0_5b")

    if for_small_images:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

    return model
