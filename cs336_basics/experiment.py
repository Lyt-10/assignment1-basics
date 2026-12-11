"""实验记录：每次运行一个目录，配置写 JSON，指标逐点写 CSV。"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

FIELDS = ["step", "wall_s", "train_loss", "val_loss", "lr", "tokens", "grad_norm", "vram_gb"]


class ExperimentLogger:
    def __init__(self, run_dir: str | Path, config: dict):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.metrics_path = self.dir / "metrics.csv"
        self._fh = open(self.metrics_path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=FIELDS)
        self._writer.writeheader()
        self._t0 = time.time()

    def log(self, step: int, *, train_loss=None, val_loss=None, lr=None,
            tokens=None, grad_norm=None, vram_gb=None) -> None:
        """一次只写一部分字段也可以，没给的留空。"""
        self._writer.writerow({
            "step": step,
            "wall_s": round(time.time() - self._t0, 1),
            "train_loss": "" if train_loss is None else round(float(train_loss), 5),
            "val_loss": "" if val_loss is None else round(float(val_loss), 5),
            "lr": "" if lr is None else f"{lr:.3e}",
            "tokens": "" if tokens is None else int(tokens),
            "grad_norm": "" if grad_norm is None else round(float(grad_norm), 3),
            "vram_gb": "" if vram_gb is None else round(float(vram_gb), 2),
        })
        self._fh.flush()          # 及时落盘：进程被杀也能保留到最后一个点

    def close(self) -> None:
        self._fh.close()
