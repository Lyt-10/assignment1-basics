"""解码：加载 checkpoint，从 prompt 生成文本。"""
from __future__ import annotations

import argparse
import pickle

import torch

from cs336_basics.model import TransformerLM
from cs336_basics.nn_utils import softmax
from cs336_basics.tokenizer import Tokenizer

DEFAULT_PROMPT = "Once upon a time"


def top_p_filter(probs: torch.Tensor, p: float) -> torch.Tensor:
    sorted_probs, sorted_idx = probs.sort(descending=True)
    cumulative = sorted_probs.cumsum(dim=-1)
    keep = (cumulative - sorted_probs) < p
    keep[0] = True
    filtered = torch.zeros_like(probs)
    filtered[sorted_idx[keep]] = sorted_probs[keep]
    return filtered / filtered.sum()


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt: str = DEFAULT_PROMPT,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_p: float | None = 0.9,
    context_length: int = 256,
    eot_token: str = "<|endoftext|>",
    device: str = "cpu",
    seed: int | None = None,
) -> str:
    """从 prompt 续写，返回生成的部分（不含 prompt 本身）。"""
    if seed is not None:
        torch.manual_seed(seed)
    model.eval()

    eot_id = tokenizer.encode(eot_token)[0]
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)

    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(ids[:, -context_length:])[0, -1]
        if temperature == 0:                      # 贪心
            next_id = int(logits.argmax())
        else:
            probs = softmax(logits / temperature, dim=-1)
            if top_p is not None:
                probs = top_p_filter(probs, top_p)
            next_id = int(torch.multinomial(probs, num_samples=1))
        if next_id == eot_id:
            break
        out.append(next_id)
        ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)

    return tokenizer.decode(out)


def build_model(args) -> TransformerLM:
    return TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    ).to(args.device)


def parse_args():
    p = argparse.ArgumentParser(description="从训练好的 TinyStories LM 生成文本")
    p.add_argument("--checkpoint", default="data/lm_checkpoint.pt")
    p.add_argument("--tokenizer", default="data/tinystories_bpe_10k.pkl")
    # prompt：不给就用默认开头
    p.add_argument("--prompt", default=None, help=f"默认 {DEFAULT_PROMPT!r}")
    # 模型结构（必须与训练时一致）
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=16)
    p.add_argument("--d-ff", type=int, default=1344)
    p.add_argument("--rope-theta", type=float, default=10000.0)
    # 解码
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8, help="0 表示贪心")
    p.add_argument("--top-p", type=float, default=0.9, help="传 -1 关闭 top-p")
    p.add_argument("--num-samples", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    prompt = args.prompt if args.prompt is not None else DEFAULT_PROMPT

    vocab, merges = pickle.load(open(args.tokenizer, "rb"))
    tokenizer = Tokenizer(vocab, merges, ["<|endoftext|>"])

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    model = build_model(args)
    model.load_state_dict(ckpt["model"])
    print(f"checkpoint: {args.checkpoint} (iter {ckpt.get('iteration', '?')})")

    print(f"prompt: {prompt!r} | T={args.temperature} | top_p={args.top_p}")
    for i in range(args.num_samples):
        text = generate(
            model, tokenizer, prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=None if args.top_p < 0 else args.top_p,
            context_length=args.context_length,
            device=args.device,
            seed=args.seed + i,
        )
        print(f"\n--- sample {i + 1} ---\n{prompt}{text}")


if __name__ == "__main__":
    main()