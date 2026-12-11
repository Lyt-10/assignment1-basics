import torch


def save_checkpoint(model, optimizer, iteration: int, out) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "config": getattr(model, "config", None),
        },
        out,          # 路径或文件对象都可以，torch.save 两者都支持
    )


def load_checkpoint(src, model, optimizer) -> int:
    ckpt = torch.load(src, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["iteration"]