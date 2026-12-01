import torch


def ceildiv(a, b):
    return (a + b - 1) // b

def maybe_contiguous(x: torch.Tensor): # make sure the last dimension (usually head dim) is contiguous
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x

def roundup(val, multiplier):
    return ((val - 1) // multiplier + 1) * multiplier

def is_power_of_two(n):
    return (n != 0) and (n & (n-1) == 0)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of ``x``, the NeoX pairing ``(d, d + head_dim/2)``.

    Args:
        x (torch.Tensor): input shaped ``[..., head_dim]``. ``head_dim`` must be even.

    Returns:
        torch.Tensor: ``cat(-x[..., h:], x[..., :h])`` along the last axis, same shape
        and dtype as ``x``, where ``h = head_dim // 2``.
    """
    # NeoX rotate-half layout, matching Transformers without importing it.
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)

    