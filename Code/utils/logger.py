from __future__ import annotations

import json
import os
import time
from typing import Any, Dict


class JsonlLogger:
    def __init__(self, out_path: str) -> None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        self.out_path = out_path

    def log(self, record: Dict[str, Any]) -> None:
        record = dict(record)
        record.setdefault("ts", time.time())
        with open(self.out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
