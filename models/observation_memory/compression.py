"""Parameter-free spatial compression of independent observation frames."""

import torch.nn.functional as F
from torch import Tensor


def spatial_kernel(distance: int) -> int:
    """Return the next power of two strictly above the latent-frame distance."""
    if type(distance) is not int or distance < 1:
        raise ValueError("Memory distance must be a positive integer")
    return 1 << distance.bit_length()


def compress_spatial(frames: Tensor, kernel: int) -> Tensor:
    """Pool [F,C,H,W] in disjoint cells, including only real pixels at edges."""
    if frames.ndim != 4 or not frames.is_floating_point() or not frames.numel():
        raise ValueError("Expected nonempty floating observation frames [F,C,H,W]")
    if type(kernel) is not int or kernel < 1:
        raise ValueError("Expected a positive spatial kernel")
    # Limiting each axis to its extent has the same single-cell mean for k > size.
    size = (min(kernel, frames.shape[-2]), min(kernel, frames.shape[-1]))
    pooled = F.avg_pool2d(frames.float(), size, stride=size, ceil_mode=True, count_include_pad=False)
    return pooled.to(frames.dtype)
