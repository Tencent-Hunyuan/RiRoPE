"""The forms a sparse selection takes, the conversion between them, and its **slot order**.

A block-sparse selection is either **ranked slots** (:class:`SelIdxVal` -- the ids the
kernels actually walk, plus the score each one was selected with) or a **dense mask**
(:class:`SelMaskVal` -- one entry per KV block, which is what a PyTorch oracle indexes).
The two carry the same information; ``to_mask_val`` / ``to_idx_val`` move between them.

**The ranked form additionally has an order, and that order is load-bearing** --
:func:`check_index_protocol` and the two halves it composes are what pin it. The forms and
the order live in one module because they are the same contract seen from two angles: a
round trip through :meth:`SelMaskVal.to_idx_val` is what *establishes* the order the checks
verify (``sort_by="idx", order="desc"`` produces exactly "active ids descending, ``-1`` a
trailing suffix"), so splitting them would let one drift from the other.

**This is protocol, not test scaffolding.** The pair used to live in
:mod:`focus.testing.inputs_random` because the test builders were its first callers, but
the round-trip contract it encodes -- ``-1`` is a padding slot, ``val`` carries a sentinel
there rather than a score, and the live slots are a left-compacted prefix -- is what the
kernels and the references both agree on. Only ``torch`` at module scope, so it stays
importable from anywhere in the tree.

🔴 **The order checks live here rather than beside the kernels, because both sides of every
comparison need them.** They were ``focus.kernels.msa._check_index_protocol``, which made
:mod:`focus.reference.msa.blocksparse_attn` import *into* ``focus.kernels`` -- the second
such edge after ``block_argmax_dtype``, and unlike that one it had no reason to exist.
⚠️ The **policy** question "should the kernel wrappers pay for these on the hot path"
stayed behind as
:func:`~focus.kernels.msa._check_index_protocol.checks_enabled`: that is a kernel tuning
knob reading an env var, not a data contract.
"""
from typing import NamedTuple, Tuple

import torch


class SelIdxVal(NamedTuple):
    """Condensed output from sparse selection (e.g., by TopK operator)

    ``idx`` ``[..., slot_num]`` int32 and ``val`` the matching scores --
    the pair the kernels take. ``-1`` is a padding slot, and ``val`` holds the sentinel
    there rather than a score.
    """
    idx: torch.Tensor # [..., slot_num]
    val: torch.Tensor # [..., slot_num]

    def to_mask_val(self,
        slot_num: int,
        check_valid: bool = True,
        fill_other_with: float = float('-inf')
    ) -> "SelMaskVal":
        """Sparse ranked ``(idx, val)`` -> the dense ``(mask, val)`` of the same selection.

        Args:
            slot_num (int): number of slots (elements in the last dimension).
            check_valid (bool): whether to check the validity of the selection. For device
                tensors, this check incurs synchronization. This check does not guarantee the
                "correctness", it rejects some ``slot_num`` that could never be valid.
                Defaults to True.
            fill_other_with (float): the value to use for non-topk slots.
                Defaults to float('-inf').

        Return:
            :class:`SelMaskVal` -- ``mask`` bool and ``val`` in ``self.val``'s dtype,
            both ``[..., slot_num]``. A slot nothing selected holds ``fill_other_with``.

        Raises:
            ValueError: if ``check_valid`` and ``idx`` holds an id at or beyond
                ``slot_num``.
        """
        idx, val = self.idx, self.val
        live = idx >= 0
        # The scatter needs an in-range index, so the `-1` padding is clamped to 0 --
        # which makes several slots in a row share column 0.
        safe = idx.clamp(min=0).long()
        if check_valid:
            biggest = int(safe.max()) if safe.numel() else 0
            if biggest >= slot_num:
                raise ValueError(f"idx holds id {biggest} but slot_num={slot_num}")

        # 1. `scatter_` would be wrong here due to the clamp-to-zero operation: a row
        #   like `[0, -1, -1]` (id 0 selected, then padding) wrote `True` for slot 0
        #   and then `False` twice for the clamped padding, leaving the mask **empty**
        # 2. The mask runs on uint8 because CUDA has no bool kernel for it.
        shape = (*idx.shape[:-1], slot_num)
        mask = torch.zeros(shape, dtype=torch.uint8, device=idx.device)
        mask.scatter_reduce_(-1, safe, live.to(torch.uint8), reduce="amax")

        # The scores scatter with `amax` too, but their dead slots contribute `-inf`
        # rather than `fill_other_with`: the clamped padding shares column 0 with a real id
        # 0, and `amax` against a *finite* fill would keep the fill and lose the score.
        # `fill_other_with` is applied afterwards, to the slots the mask did not claim.
        dense_val = torch.full(shape, float("-inf"), dtype=val.dtype, device=val.device)
        dense_val.scatter_reduce_(
            -1, safe, torch.where(live, val, torch.full_like(val, float("-inf"))),
            reduce="amax")
        # A masked select is safe *here* and only here: unlike the scatters above it has no
        # duplicate-index (order) hazard. It must stay *after* the scatter, which is why the
        # scatter's dead slots use `-inf` rather than `fill_other_with`.
        #
        # 🔴 **Out-of-place, and that is load-bearing: `val` must stay differentiable.**
        # The obvious `dense_val.masked_fill_(~mask, fill_other_with)` bumps the version
        # counter of the tensor `scatter_reduce_` produced, so a later `.backward()` dies
        # with "a variable needed for gradient computation has been modified by an inplace
        # operation" -- which is exactly what the log-gate references need, since the gate
        # rides in `val` and its gradient is the whole point of the feature. Verified
        # bitwise identical to the in-place form over 200 random selections; the only cost
        # is one temporary of `dense_val`'s shape.
        mask = mask.bool()
        dense_val = torch.where(mask, dense_val,
                                torch.full_like(dense_val, fill_other_with))

        return SelMaskVal(mask=mask, val=dense_val)


class SelMaskVal(NamedTuple):
    """Dense-from output from sparse selection

    ``mask`` ``[..., slot_num]`` bool and the matching dense ``val`` of the same shape:
    the score at a selected slot, ``fill_other_with`` everywhere else.
    """
    mask: torch.Tensor
    val: torch.Tensor

    def to_idx_val(self,
        num_slots: int,
        check_valid: bool = True,
        pad_val_with: float = float('-inf'),
        sort_by: str = "idx",
        order: str = "desc"
    ) -> "SelIdxVal":
        """Dense ``(mask, val)`` -> the sparse ranked ``(idx, val)``.

        ``val`` is gathered on the very index that is built, so the pair describes one
        selection, and the ``-1`` padding is always a clean **trailing suffix**, whichever
        ``sort_by`` / ``order`` is asked for.

        Args:
            num_slots (int): slots in the result.
            check_valid (bool): whether to check the validity of the passed ``num_slots``.
                For device tensors, this check incurs synchronization. Defaults to True.
            pad_val_with (float): what a padding slot holds. Defaults to float('-inf'), the
                sentinel ``val`` carries on an unselected slot.
            sort_by (str): whether to sort by id or score. Defaults to "idx".
            order (str): whether to sort in ascending or descending order. Defaults to "desc".

        Returns:
            :class:`SelIdxVal` -- ``idx`` int32 and ``val`` in ``self.val``'s dtype.

        Raises:
            ValueError: on an unknown ``sort_by`` / ``order``, or -- with ``check_valid`` --
                a row selecting more than ``num_slots`` blocks.
        """
        if sort_by not in ("idx", "val"):
            raise ValueError(f"sort_by must be 'idx' or 'val', got {sort_by!r}")
        if order not in ("desc", "asc"):
            raise ValueError(f"order must be 'desc' or 'asc', got {order!r}")

        mask = self.mask if self.mask.dtype == torch.bool else self.mask != 0
        if check_valid:
            worst = int(mask.sum(-1).max()) if mask.numel() else 0
            if worst > num_slots:
                raise ValueError(
                    f"a row selects {worst} blocks but num_slots={num_slots}: the "
                    f"[..., :num_slots] slice would silently keep only the {num_slots} "
                    f"largest ids and drop the rest (including the sink), which surfaces "
                    f"later as a numerical disagreement")

        cols = torch.arange(mask.shape[-1], device=mask.device)
        keys = cols.expand_as(mask) if sort_by == "idx" else self.val
        # consider it as a multi-key sort, we first sort the secondary key
        # and then the primary one via stable sort. When primary key collides,
        # the secondary key is used to break the tie.
        perm, live = _sort_selected_first(keys, mask, descending=(order == "desc"))
        idx = torch.where(live, perm,
                          torch.full_like(perm, -1))[..., :num_slots]
        idx = idx.contiguous().to(torch.int32)
        # Gather needs an in-range index, so the padding position (<0) is clamped to 0 and then
        # overwritten -- a clamped sentinel would otherwise read slot 0's real score.
        live = idx >= 0
        val = torch.gather(self.val, -1, idx.clamp(min=0).long())
        val = torch.where(live, val, torch.full_like(val, pad_val_with))

        return SelIdxVal(idx=idx, val=val)


def _sort_selected_first(keys: torch.Tensor, live: torch.Tensor,
                         descending: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rank the last axis so the ``live`` entries come first, each group in ``keys`` order.

    Two stable passes, and they are **not** redundant:

    1. rank every column by ``keys``;
    2. rank by ``live``, ``True`` first.

    Args:
        keys (torch.Tensor): ``[..., n]`` sort key per column.
        live (torch.Tensor): ``[..., n]`` bool, which columns are selected.
        descending (bool): direction of the ``keys`` ranking; ``live`` always comes first.

    Returns:
        ``(primary, live_first)``, both ``[..., n]``: the permutation of column indices
        with the selected ones first, and the liveness flags permuted to match. The two
        have to travel together -- permuting only ``primary`` mislabels padding as live.
    """
    primary = keys.argsort(dim=-1, descending=descending, stable=True)
    picked = live.long().gather(-1, primary)
    live_first = picked.argsort(dim=-1, descending=True, stable=True)

    # return (perm, permuted_mask)
    return primary.gather(-1, live_first), picked.gather(-1, live_first).bool()


# RiRoPE uses the slot ordinal as its selected-block position. Therefore the
# diagonal block must occupy slot 0, active block IDs must descend, and padding
# must form a trailing suffix. LogGate needs the descending order too.
# These diagnostic checks synchronize device tensors; keep them out of hot loops.

def check_diagonal_selected(
    sel: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    block_size: int = 128,
) -> None:
    """Raise unless every query token selects its own diagonal block.

    The **dense** form of invariant 1, for a boolean selection mask. There is no slot
    order to check here — a dense mask has no slots — so this is the weaker of the two
    diagonal checks; :func:`check_diagonal_selected_q2k` is what the kernels' per-row
    counter actually depends on.

    Args:
        sel: ``[kv_head_num, total_q, kv_block_num]`` bool, sequence-local block ids.
        cu_seqlens_q, cu_seqlens_k: ``[seq_num + 1]``.
        block_size: KV block size.

    Raises:
        ValueError: naming the first offending (head, token).
    """
    cul_q, cul_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for s in range(len(cul_q) - 1):
        lo_q, hi_q = cul_q[s], cul_q[s + 1]
        Lq = hi_q - lo_q
        if Lq == 0:
            continue
        kv_off = (cul_k[s + 1] - cul_k[s]) - Lq
        diag = (torch.arange(Lq, device=sel.device) + kv_off) // block_size
        got = sel[:, lo_q:hi_q].gather(-1, diag.expand(sel.shape[0], Lq).unsqueeze(-1))
        if not got.all():
            bad = (~got.squeeze(-1)).nonzero()[0].tolist()
            raise ValueError(
                f"dynamic PE requires every token to select its own diagonal block "
                f"(MSA's force_local_blocks=1); sequence {s}, kv_head {bad[0]}, "
                f"token {bad[1]} (block {int(diag[bad[1]])}) does not. Without it the "
                f"block-ordinal position and the visible-key count disagree, which shifts "
                f"positions silently."
            )


def check_diagonal_selected_q2k(
    q2k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    block_size: int = 128,
) -> None:
    """Invariant 1 on the **sparse** ``q2k``: the diagonal block is at **slot 0**.

    Checks ``q2k[:, t, 0] == diagonal block of t``, i.e. that the diagonal is not merely
    present but sits at the head of the descending list. That is what makes the kernel's
    per-row counter start at ``m = 0`` for the diagonal. Since
    :func:`~focus.kernels.msa.sparse_index.build_q2k` emits block ids in descending order
    and the diagonal is a token's largest visible block, "selected" and "at slot 0"
    coincide -- but checking slot 0 directly is what the kernel actually depends on.

    Args:
        q2k: ``[kv_head_num, total_q, topk]`` int32, sequence-local block ids,
            **descending**, ``-1`` padded.
        cu_seqlens_q, cu_seqlens_k: ``[seq_num + 1]``.
        block_size: KV block size.

    Raises:
        ValueError: naming the first offending (kv_head, token).
    """
    cul_q, cul_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    for s in range(len(cul_q) - 1):
        lo_q, hi_q = cul_q[s], cul_q[s + 1]
        Lq = hi_q - lo_q
        if Lq == 0:
            continue
        kv_off = (cul_k[s + 1] - cul_k[s]) - Lq
        diag = ((torch.arange(Lq, device=q2k.device) + kv_off) // block_size).int()
        bad = (q2k[:, lo_q:hi_q, 0] != diag[None, :]).nonzero()
        if bad.numel():
            h, t = bad[0].tolist()
            raise ValueError(
                f"dynamic PE requires each token's own diagonal block at q2k slot 0 "
                f"(MSA's force_local_blocks=1); sequence {s}, kv_head {h}, token {t}: "
                f"slot 0 holds block {int(q2k[h, lo_q + t, 0])}, expected "
                f"{int(diag[t])}. Without it the per-row ordinal and the visible-key "
                f"count disagree, which shifts positions silently."
            )


def check_q2k_descending(q2k: torch.Tensor) -> None:
    """Invariant 2: active block ids **strictly descend**, ``-1`` padding is a suffix.

    Two failures, and they are different bugs:

    * a **gap** -- an active slot after a ``-1`` -- means the row was built by scattering
      into fixed slots rather than compacting, so the kernel's counter advances over holes
      and every block past the hole gets an ordinal one too large;
    * a **non-descending pair** means the ordinal and the distance-from-diagonal have come
      apart, so slot ``m`` is no longer the ``m``-th nearest block.

    Neither raises anywhere else: the kernel reads the row as a plain sequence and
    :func:`check_diagonal_selected_q2k` only inspects slot 0. A row like
    ``[d, d-5, d-3, -1]`` passes that check and still gives two keys the wrong position.

    Equal ids are rejected as well as ascending ones: a repeated block would be attended
    twice, at two different positions.

    Args:
        q2k: ``[kv_head_num, total_q, topk]`` int32, sequence-local block ids,
            **descending**, ``-1`` padded. ``topk == 1`` is trivially valid.

    Raises:
        ValueError: naming the first offending (kv_head, token, slot).
    """
    if q2k.shape[-1] < 2:
        return
    active = q2k >= 0
    prev, nxt = q2k[..., :-1], q2k[..., 1:]
    a_prev, a_nxt = active[..., :-1], active[..., 1:]

    gap = a_nxt & ~a_prev
    if gap.any():
        h, t, m = gap.nonzero()[0].tolist()
        raise ValueError(
            f"q2k padding must be a trailing suffix; kv_head {h}, token {t}: slot {m} is "
            f"-1 but slot {m + 1} holds block {int(q2k[h, t, m + 1])}. The kernel's "
            f"per-row dynamic-PE counter advances over the hole, so every later block "
            f"gets an ordinal one too large."
        )

    bad = (a_prev & a_nxt) & (nxt >= prev)
    if bad.any():
        h, t, m = bad.nonzero()[0].tolist()
        raise ValueError(
            f"q2k block ids must strictly descend; kv_head {h}, token {t}: slot {m} holds "
            f"block {int(q2k[h, t, m])} but slot {m + 1} holds {int(q2k[h, t, m + 1])}. "
            f"Slot m is then no longer the m-th nearest selected block, which shifts "
            f"dynamic-PE positions silently."
        )


def check_index_protocol(
    q2k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    block_size: int = 128,
) -> None:
    """Both ``q2k`` invariants at once — diagonal at slot 0, and strictly descending.

    The full precondition for dynamic PE. Kept separate from the two individual checks
    because the forward only pays for the cheaper one on its hot path (the descending
    order is guaranteed by :func:`~focus.kernels.msa.sparse_index.build_q2k`, so it is
    worth asserting where a *hand-built* ``q2k`` enters — tests, benchmarks, downstream
    callers — rather than on every layer).

    Args:
        q2k: ``[kv_head_num, total_q, topk]`` int32, sequence-local block ids.
        cu_seqlens_q, cu_seqlens_k: ``[seq_num + 1]``.
        block_size: KV block size.

    Raises:
        ValueError: from whichever check fails first.
    """
    check_diagonal_selected_q2k(q2k, cu_seqlens_q, cu_seqlens_k, block_size)
    check_q2k_descending(q2k)
