"""``focus.protocol`` -- the data contracts the kernels, references and tests share.

Not kernels and not test scaffolding: the *shapes and sentinels* both sides agree on.

* :mod:`~focus.protocol.selection` -- the sparse-selection pair
  (:class:`~focus.protocol.selection.SelIdxVal` /
  :class:`~focus.protocol.selection.SelMaskVal`), the conversion between the ranked-slot
  and dense-mask forms, **and the ranked form's slot order**
  (:func:`~focus.protocol.selection.check_index_protocol` and the two halves it composes:
  diagonal at slot 0, active ids strictly descending). Order and forms sit together because
  a round trip through ``to_idx_val`` is what *establishes* the order the checks verify --
  dynamic PE reads that order as an absolute angle, the log-gate as a lookup index.
* :mod:`~focus.protocol.varlen` -- what makes a ``cu_seqlens`` pack well formed
  (:func:`~focus.protocol.varlen.check_varlen_protocol`), including the bottom-right
  ``seqlen_k >= seqlen_q`` clause.

⚠️ **Only ``torch`` at module scope**, same rule as :mod:`focus.testing` -- this sits
below both the kernel tree and the references, so it must not import either.
"""
from .selection import (
    SelIdxVal,
    SelMaskVal,
    check_diagonal_selected,
    check_diagonal_selected_q2k,
    check_index_protocol,
    check_q2k_descending,
)
from .varlen import check_varlen_protocol

__all__ = [
    "SelIdxVal",
    "SelMaskVal",
    "check_varlen_protocol",
    "check_diagonal_selected",
    "check_diagonal_selected_q2k",
    "check_index_protocol",
    "check_q2k_descending",
]
