"""批量跑 lr / batch 组合，跑完打印汇总表（只用标准库，不依赖 pandas）。"""
from __future__ import annotations

import argparse
import csv
import itertools
import subprocess
import sys
from pathlib import Path


def read_last_val(run_dir: Path):
    """读 metrics.csv，返回最后一个非空的 val_loss。"""
    csv_path = run_dir / "metrics.csv"
    if not csv_path.exists():
        return None
    vals = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["val_loss"]:
                vals.append(float(row["val_loss"]))
    return vals[-1] if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lr", "batch"], default="lr")
    ap.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    ap.add_argument("--batches", nargs="+", type=int, default=[32])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--total-tokens", type=int, default=16_000_000,
                    help="batch 模式下固定的 token 预算")
    ap.add_argument("--context-length", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-dir", default="runs")
    ap.add_argument("--tag", default="sweep")
    args = ap.parse_args()

    runs = []
    for lr, bs in itertools.product(args.lrs, args.batches):
        if args.mode == "batch":
            steps = args.total_tokens // (bs * args.context_length)
            lr_use = lr * bs / 32          # 线性缩放规则，作为初值
        else:
            steps = args.iters
            lr_use = lr

        name = f"{args.tag}_{args.mode}_lr{lr_use:g}_bs{bs}"
        cmd = [
            sys.executable, "-u", "-m", "cs336_basics.train",
            "--device", args.device,
            "--batch-size", str(bs), "--grad-accum", "1",
            "--context-length", str(args.context_length),
            "--max-iters", str(steps),
            "--lr", str(lr_use), "--warmup", "100", "--min-lr-ratio", "0.1",
            "--eval-every", str(max(1, steps // 4)), "--eval-batches", "20",
            "--log-every", str(max(10, steps // 20)),
            "--run-name", name, "--log-dir", args.log_dir,
            "--checkpoint", f"{args.log_dir}/{name}/last.pt",
        ]
        print("\n$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        runs.append(name)

    print("\n===== summary =====")
    best_name, best_val = None, None
    for name in runs:
        val = read_last_val(Path(args.log_dir) / name)
        print(f"{name:44s} val={val}")
        if val is not None and (best_val is None or val < best_val):
            best_name, best_val = name, val
    if best_name is not None:
        print(f"\nbest: {best_name} -> val={best_val:.4f}")


if __name__ == "__main__":
    main()
