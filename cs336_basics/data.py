import numpy as np
import torch


def get_batch(dataset, batch_size: int, context_length: int, device: str):
    n = len(dataset)
    starts = np.random.randint(0, n - context_length, size=batch_size)  # high 不含，最大 n-m-1
    x = np.stack([dataset[s : s + context_length] for s in starts])
    y = np.stack([dataset[s + 1 : s + 1 + context_length] for s in starts])
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)