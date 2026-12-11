"""跑 §7.3 的四组消融 + baseline，结果落在 runs/ 下。"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

# 每个变体在基准配置上覆盖的字段
VARIANTS = {
    "baseline": {},
    "no_rmsnorm": {"norm_type": "none", "lr": 1e-4},   # 去归一化要降 lr 才可能稳住
    "post_norm": {"norm_position": "post"},
    "no_rope": {"pos_emb": "none"},
    "silu_ffn": {"ffn_type": "silu", "d_ff": 2048},    # 4 × d_model，参数量对齐
}

BASE = dict(
    device="cuda", batch_size=32, context_length=256,
    d_model=512, num_layers=4, num_heads=16, d_ff=1344,
    lr=1e-3, warmup=100, min_lr_ratio=0.1,
    weight_decay=0.1, beta2=0.95, clip=1.0, seed=0,
)


def last_val(run_dir: Path):
    path = run_dir / "metrics.csv"
    if not path.exists():
        return None
    vals = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["val_loss"]:
                vals.append(float(row["val_loss"]))
    return vals[-1] if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1200, help="每个变体的训练步数")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--tag", default="abl")
    ap.add_argument("--log-dir", default="runs")
    args = ap.parse_args()

    for name in args.variants:
        cfg = {**BASE, **VARIANTS[name]}
        run_name = f"{args.tag}_{name}"
        cmd = [
            sys.executable, "-u", "-m", "cs336_basics.train",
            "--device", cfg["device"],
            "--batch-size", str(cfg["batch_size"]),
            "--grad-accum", "1",
            "--context-length", str(cfg["context_length"]),
            "--d-model", str(cfg["d_model"]),
            "--num-layers", str(cfg["num_layers"]),
            "--num-heads", str(cfg["num_heads"]),
            "--d-ff", str(cfg["d_ff"]),
            "--max-iters", str(args.iters),
            "--lr", str(cfg["lr"]),
            "--warmup", str(cfg["warmup"]),
            "--min-lr-ratio", str(cfg["min_lr_ratio"]),
            "--weight-decay", str(cfg["weight_decay"]),
            "--beta2", str(cfg["beta2"]),
            "--clip", str(cfg["clip"]),
            "--eval-every", str(max(1, args.iters // 4)),
            "--eval-batches", "20",
            "--log-every", str(max(10, args.iters // 12)),
            "--norm-type", cfg.get("norm_type", "rmsnorm"),
            "--norm-position", cfg.get("norm_position", "pre"),
            "--pos-emb", cfg.get("pos_emb", "rope"),
            "--ffn-type", cfg.get("ffn_type", "swiglu"),
            "--run-name", run_name,
            "--log-dir", args.log_dir,
            "--checkpoint", f"{args.log_dir}/{run_name}/last.pt",
        ]
        print("\n$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    print("\n===== ablation summary =====")
    for name in args.variants:
        val = last_val(Path(args.log_dir) / f"{args.tag}_{name}")
        print(f"{name:12s} val={val}")


if __name__ == "__main__":
    main()