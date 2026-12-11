"""训练 Transformer LM（CPU / CUDA 均可）。"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from cs336_basics.checkpoint import load_checkpoint, save_checkpoint
from cs336_basics.data import get_batch
from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import cross_entropy, gradient_clipping
from cs336_basics.optimizer import AdamW, get_lr_cosine_schedule

from pathlib import Path
from cs336_basics.experiment import ExperimentLogger



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/tinystories_train_ids.npy")
    p.add_argument("--valid", default="data/tinystories_valid_ids.npy")
    p.add_argument("--checkpoint", default="data/lm_checkpoint.pt")
    p.add_argument("--resume", default=None)

    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--rope-theta", type=float, default=10000.0)

    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-iters", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=1.0)

    p.add_argument("--device", default="auto")
    p.add_argument("--amp", default="off", choices=["off", "bf16"])
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None, help="默认用时间戳")
    p.add_argument("--log-dir", default="runs")
    p.add_argument("--best-checkpoint", default=None)
    p.add_argument("--norm-type", choices=["rmsnorm", "none"], default="rmsnorm")
    p.add_argument("--norm-position", choices=["pre", "post"], default="pre")
    p.add_argument("--pos-emb", choices=["rope", "none"], default="rope")
    p.add_argument("--ffn-type", choices=["swiglu", "silu"], default="swiglu")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, data, batch_size, context_length, device, num_batches):
    model.eval()
    total = 0.0
    for _ in range(num_batches):
        x, y = get_batch(data, batch_size, context_length, device)
        logits = model(x)
        total += cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
    model.train()
    return total / num_batches


def grad_norm(parameters) -> float:
    """所有参数梯度的全局 L2 范数（与梯度裁剪用的是同一个量）。"""
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total ** 0.5


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")      # Ampere+ 的 TF32
        torch.backends.cuda.matmul.allow_tf32 = True
    use_amp = args.amp == "bf16" and device.startswith("cuda")

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        norm_type=args.norm_type,
        norm_position=args.norm_position,
        ffn_type=args.ffn_type,
        pos_emb=args.pos_emb,
    ).to(device)

    train_data = np.load(args.train, mmap_mode="r")
    valid_data = np.load(args.valid, mmap_mode="r")

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, args.beta2),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )

    start_iter = 0
    if args.resume:
        start_iter = load_checkpoint(args.resume, model, optimizer)
        print(f"resumed at iter {start_iter}")

    run_name = args.run_name or time.strftime("run-%Y%m%d-%H%M%S")
    logger = ExperimentLogger(Path(args.log_dir) / run_name, vars(args))
    best_val = float("inf")
    print(f"run dir: {logger.dir}")

    tokens_per_step = args.batch_size * args.context_length * args.grad_accum
    print(f"device {device} | amp {'bf16' if use_amp else 'off'} | "
          f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M | "
          f"{tokens_per_step} tok/step | total {tokens_per_step*args.max_iters/1e6:.1f}M")

    started = time.time()
    for it in range(start_iter, args.max_iters):
        # 1) 学习率（按优化器步数走，不是 micro-batch）
        lr_t = get_lr_cosine_schedule(it, args.lr, args.lr * args.min_lr_ratio,
                                      args.warmup, args.max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr_t

        optimizer.zero_grad(set_to_none=True)

        # 2) 梯度累积：显存不够时用多个 micro-batch 拼出等效 batch
        loss_value = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, args.context_length, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            # 损失用 float32 算，避免 bf16 下 logsumexp 精度不够
            loss = cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
            (loss / args.grad_accum).backward()
            loss_value += loss.item() / args.grad_accum

        # 3) 裁剪 + 更新
        gradient_clipping(model.parameters(), args.clip)
        optimizer.step()

        # 4) 日志
        if it % args.log_every == 0:
            elapsed = max(time.time() - started, 1e-9)
            done = (it + 1 - start_iter) * tokens_per_step
            gn = grad_norm(model.parameters())
            vram = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0
            msg = (f"iter {it:5d} | loss {loss_value:.4f} | lr {lr_t:.2e} | "
                   f"{done/elapsed/1e3:.1f}k tok/s | grad {gn:.2f}")
            if device.startswith("cuda"):
                msg += f" | vram {vram:.2f}G"
            print(msg)
            logger.log(it, train_loss=loss_value, lr=lr_t, tokens=done,
                       grad_norm=gn, vram_gb=vram)

        # 5) 评估 + 存盘
        if it > 0 and it % args.eval_every == 0:
            val = evaluate(model, valid_data, args.batch_size, args.context_length,
                           device, args.eval_batches)
            print(f"  eval @ {it}: valid loss {val:.4f}")
            logger.log(it, val_loss=val)
            save_checkpoint(model, optimizer, it, args.checkpoint)      # last：用于续训
            if val < best_val:
                best_val = val
                target = args.best_checkpoint or str(logger.dir / "best.pt")
                save_checkpoint(model, optimizer, it, target)           # best：用于生成

    save_checkpoint(model, optimizer, args.max_iters, args.checkpoint)
    logger.close()
    print(f"done in {(time.time() - started)/60:.1f} min | best valid {best_val:.4f}")


if __name__ == "__main__":
    main()