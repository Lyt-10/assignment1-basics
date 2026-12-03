from typing import Optional, Callable
import math
from typing import Callable, Optional
import torch


class SGD(torch.optim.Optimizer):
	def __init__(self, params, lr=1e-3):
		if lr < 0:
			raise ValueError(f"Invalid learning rate: {lr}")
		defaults = {"lr": lr}
		super().__init__(params, defaults)

	def step(self, closure: Callable[[], float] | None = None) -> float | None:  # pyright: ignore[reportIncompatibleMethodOverride]
		loss = None if closure is None else closure()
		for group in self.param_groups:
			lr = group["lr"]
			for p in group["params"]:
				if p.grad is None:
					continue
				state = self.state[p]
				t = state.get("t", 0)
				grad = p.grad.data
				p.data -= lr / math.sqrt(t + 1) * grad
				state["t"] = t + 1
		return loss


from collections.abc import Callable
import math
import torch


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.data
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)
                state["t"] += 1
                t = state["t"]
                m, v = state["m"], state["v"]

                p.data.mul_(1 - lr * wd)                       # 解耦权重衰减
                m.mul_(beta1).add_(g, alpha=1 - beta1)          # m ← β₁m + (1-β₁)g
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)   # v ← β₂v + (1-β₂)g²
                alpha_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                p.data.addcdiv_(m, v.sqrt().add_(eps), value=-alpha_t)


def get_lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    if it <= cosine_cycle_iters:
        progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
        return min_learning_rate + 0.5 * (1 + math.cos(math.pi * progress)) * (max_learning_rate - min_learning_rate)
    return min_learning_rate