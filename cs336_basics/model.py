import math

import torch
from torch import nn



class Linear(nn.Module):
    def __init__(self, d_in: int, d_out: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty((d_out, d_in), device=device, dtype=dtype))
        std = math.sqrt(2.0 / (d_in + d_out))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class Embedding(nn.Module):
    """token id -> 向量；权重形状 (num_embeddings, embedding_dim)。"""

    def __init__(self, num_embeddings: int, embedding_dim: int, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model:int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms =torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        x = x / rms
        result = x * self.weight
        return result.to(in_dtype)

def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
    def __init__(self, d_model:int, d_ff:int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)
       
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class SiLUFFN(nn.Module):
    """无门控 FFN：W2 SiLU(W1 x)。d_ff = 4 * d_model 时参数量与 SwiGLU 对齐。"""

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)))


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0, "d_k 必须是偶数，才能两两成对"
        # 频率：1 / Θ^(2k/d)，k = 0, 1, ..., d/2-1
        k = torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k
        inv_freq = 1.0 / (theta ** k)                       # (d/2,)
        pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = pos[:, None] * inv_freq[None, :]           # (max_seq_len, d/2)
        # persistent=False：不写进 state_dict，否则会多出两个键
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos[token_positions].to(x.dtype)      # type: ignore[index]  
        sin = self.sin[token_positions].to(x.dtype)      # type: ignore[index]
        x1, x2 = x[..., 0::2], x[..., 1::2]                 # 偶数位、奇数位
        out = torch.stack([x1 * cos - x2 * sin,
                           x1 * sin + x2 * cos], dim=-1)    # (..., seq, d/2, 2)
        return out.flatten(-2)                              # 交错还原成 (..., seq, d)

def softmax(x: torch.Tensor, dim:int) -> torch.Tensor:
    """数值稳定的 softmax。"""
    x_max = x.max(dim=dim, keepdim=True).values
    e = torch.exp(x - x_max)
    return e / e.sum(dim=dim, keepdim=True)

def scaled_dot_product_attention(Q,K,V,mask=None)->torch.Tensor:
    d_k = Q.shape[-1]
    scores = torch.einsum("... q d,... k d->... q k", Q, K) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = softmax(scores, dim=-1)
    return torch.einsum("... q k,... k d->... q d", attn, V)
    

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=None, device=None, dtype=None,
                 use_rope: bool = True):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.rope: RotaryPositionalEmbedding | None = None
        if use_rope and theta is not None:
            assert max_seq_len is not None, "启用 RoPE 时必须提供 max_seq_len"
            self.rope = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)

    def forward(self, x, token_positions=None):
        *batch, T, _ = x.shape
        H, dk = self.num_heads, self.d_k

        q = self.q_proj(x).reshape(*batch, T, H, dk).transpose(-3, -2)   # (..., H, T, dk)
        k = self.k_proj(x).reshape(*batch, T, H, dk).transpose(-3, -2)
        v = self.v_proj(x).reshape(*batch, T, H, dk).transpose(-3, -2)

        if self.rope is not None:                     # RoPE 只作用于 q、k，不碰 v
            pos = token_positions if token_positions is not None else torch.arange(T, device=x.device)
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        out = scaled_dot_product_attention(q, k, v, causal)

        out = out.transpose(-3, -2).reshape(*batch, T, H * dk)
        return self.output_proj(out)


class TransformerBlock(nn.Module):
    """可配置 pre-norm / post-norm / 无归一化，以及 SwiGLU / SiLU 两种 FFN。"""

    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta, device=None, dtype=None,
                 *, norm_type: str = "rmsnorm", norm_position: str = "pre",
                 ffn_type: str = "swiglu", pos_emb: str = "rope"):
        super().__init__()
        self.norm_position = norm_position

        if norm_type == "rmsnorm":
            self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
            self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        elif norm_type == "none":
            self.ln1 = nn.Identity()
            self.ln2 = nn.Identity()
        else:
            raise ValueError(f"unknown norm_type: {norm_type}")

        self.attn = MultiHeadSelfAttention(d_model, num_heads, max_seq_len, theta,
                                           device=device, dtype=dtype,
                                           use_rope=(pos_emb == "rope"))

        if ffn_type == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        elif ffn_type == "silu":
            self.ffn = SiLUFFN(d_model, d_ff, device=device, dtype=dtype)
        else:
            raise ValueError(f"unknown ffn_type: {ffn_type}")

    def forward(self, x, token_positions=None):
        if self.norm_position == "pre":
            x = x + self.attn(self.ln1(x), token_positions)
            x = x + self.ffn(self.ln2(x))
        else:  # post-norm
            x = self.ln1(x + self.attn(x, token_positions))
            x = self.ln2(x + self.ffn(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers,
                 num_heads, d_ff, rope_theta, device=None, dtype=None, *,
                 norm_type: str = "rmsnorm", norm_position: str = "pre",
                 ffn_type: str = "swiglu", pos_emb: str = "rope"):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, context_length=context_length,
                           d_model=d_model, num_layers=num_layers, num_heads=num_heads,
                           d_ff=d_ff, rope_theta=rope_theta, norm_type=norm_type,
                           norm_position=norm_position, ffn_type=ffn_type, pos_emb=pos_emb)

        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta,
                             device=device, dtype=dtype,
                             norm_type=norm_type, norm_position=norm_position,
                             ffn_type=ffn_type, pos_emb=pos_emb)
            for _ in range(num_layers)
        ])
        # 去掉 RMSNorm 的消融：最后的归一化也要一起去掉
        self.ln_final = (RMSNorm(d_model, device=device, dtype=dtype)
                         if norm_type == "rmsnorm" else nn.Identity())
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids):
        x = self.token_embeddings(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.ln_final(x))

if __name__ == "__main__":
    # 冒烟测试：随机初始化时 loss 应接近 ln(vocab_size) ≈ 9.21
    m = TransformerLM(vocab_size=10000, context_length=16, d_model=64, num_layers=3,
                      num_heads=4, d_ff=128, rope_theta=10000.0)
    logits = m(torch.randint(0, 10000, (2, 8)))
    loss = torch.nn.functional.cross_entropy(logits.view(-1, 10000), torch.zeros(16, dtype=torch.long))
    print(loss.item())