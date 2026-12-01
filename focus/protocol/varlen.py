"""What makes a varlen ``cu_seqlens`` pack well formed.

The layout is FlashAttention's: tensors are ``(total_tokens, num_heads, head_dim)`` with a
``cu_seqlens`` prefix-sum delimiting sequences. This module holds the clauses every
consumer assumes and none of them re-derives.
"""
import warnings

import torch


_DEVICE_SYNC_HINT = (
    "check_varlen_protocol was handed a device tensor, and every clause it runs is a "
    "device->host sync (~13 us each, and it serializes the stream). Keep `cu_seqlens` on "
    "the host where you can, and do not call this per step or per layer."
)

def _raise_value_error_if(condition: bool, message: str):
    if condition:
        raise ValueError(message)


def check_varlen_protocol(cu_seqlens: torch.Tensor, cu_seqlens_k=None):
    """Check that a varlen pack -- or a Q/K pair -- is well formed.

    Args:
        cu_seqlens: ``[seq_num + 1]`` cumulative lengths: ``seq_num >= 1``, non-decreasing,
            and not all-zero.
        cu_seqlens_k: the key side of the same pack. Same ``seq_num``, the same clauses, and
            **no shorter per sequence** (bottom-right causal alignment).

    Raises:
        ValueError: the pack breaks one of the clauses above, naming the offending one.

    """
    if any(t is not None and t.device.type != "cpu"
           for t in (cu_seqlens, cu_seqlens_k)):
        warnings.warn(_DEVICE_SYNC_HINT, UserWarning, stacklevel=2)


    _raise_value_error_if(
        cu_seqlens.shape[0] < 2,
        "Each pack has at least 1 sequences."
    )
    _raise_value_error_if(
        (torch.diff(cu_seqlens) < 0).any(),
        "Length of each sequences need to be non-negative."
    )
    _raise_value_error_if(
        (torch.diff(cu_seqlens) == 0).all(),
        "A pack cannot be entirely empty: at least 1 sequence must have non-zero length."
    )

    if cu_seqlens_k is not None:
        _raise_value_error_if(
            cu_seqlens.shape[0] != cu_seqlens_k.shape[0],
            "cu_seqlens and cu_seqlens_k must have the same size."
        )

        # The same three clauses for the key pack
        _raise_value_error_if(
            cu_seqlens_k.shape[0] < 2,
            "Each pack has at least 1 sequences."
        )
        _raise_value_error_if(
            (torch.diff(cu_seqlens_k) < 0).any(),
            "Length of each sequences need to be non-negative."
        )
        _raise_value_error_if(
            (torch.diff(cu_seqlens_k) == 0).all(),
            "A pack cannot be entirely empty: at least 1 sequence must have non-zero length."
        )

        seqlens = torch.diff(cu_seqlens)
        seqlens_k = torch.diff(cu_seqlens_k)
        _raise_value_error_if(
            (seqlens_k < seqlens).any(),
            "Length of each sequence in key cannot be smaller than that in query: causal "
            "alignment is bottom-right, so a query whose key is shorter has no diagonal "
            "block at slot 0."
        )
