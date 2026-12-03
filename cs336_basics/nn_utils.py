

import torch


def softmax(x: torch.Tensor, dim:int) -> torch.Tensor:
    """数值稳定的 softmax。"""
    x_max = x.max(dim=dim, keepdim=True).values
    e = torch.exp(x - x_max)
    return e / e.sum(dim=dim, keepdim=True)

""""
def cross_entropy(Logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    shifted = Logits - Logits.max(dim= -1, keepdim=True).values
    Log_z = torch.log(torch.exp(shifted).sum(dim = -1))
    picked = shifted.gather(-1, targets.unsqueeze(-1).squeeze(-1))
    return (Log_z - picked).mean()
"""

def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    log_z = torch.log(torch.exp(shifted).sum(dim=-1))
    picked = shifted.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (log_z - picked).mean()

def gradient_clipping(parameters, max_l2_norm: float) -> None:
    """把所有参数的梯度按全局 L2 范数裁剪到 max_l2_norm，原地修改。"""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return

    # 全局范数：先各自平方求和，再统一开方
    total_norm = torch.linalg.vector_norm(torch.cat([g.detach().reshape(-1) for g in grads]))

    # 系数上限是 1：没超限时不动；超了才缩
    coef = torch.clamp(max_l2_norm / (total_norm + 1e-6), max=1.0)

    for g in grads:
        g.mul_(coef)