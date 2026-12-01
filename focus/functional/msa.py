import torch
from typing import Optional
from focus.kernels.msa import msa_block_indexer, bsa_attn_cute

# The names `score_transform` / `norm_type` accept. One vocabulary, shared by
# `indexer_score_transform` and `minimax_sparse_attention` -- they had drifted into three
# disagreeing sets (`identity` passed one guard and hit the other's `else: raise`), which
# is the failure a single constant prevents.
SCORE_TRANSFORMS = ("none", "logsoftmax", "logsoftmax-ps")


# TODO (future): kernelize this transform
def indexer_score_transform(
    val: torch.Tensor,  # (nhead_kv, total_q, num_sel)
    idx: torch.Tensor,  # (nhead_kv, total_q, num_sel)
    norm_type: str = "logsoftmax",
) -> torch.Tensor:
    """Turn the indexer's raw block scores into a usable log-domain gate.

    Each slot of the indexer's output is one of three kinds, and they need different
    treatment -- which is the whole reason this function exists rather than a bare
    ``log_softmax``:

    ==========  =============================  ================================
    kind        how to recognise it            what this returns
    ==========  =============================  ================================
    ranked      ``idx >= 0``, ``val > -inf``   the normalized score
    forced      ``idx >= 0``, ``val == -inf``  ``0`` (gate 1.0, i.e. no bias)
    padded      ``idx < 0``                    ``0`` (never read by the kernel)
    ==========  =============================  ================================

    ⚠️ **The two ``0``s mean different things.** On a forced slot it is the neutral
    additive bias the kernel really applies. On a **padded** slot it is arbitrary filler:
    that slot names no block, and the kernel reads the gate only under ``row_sel[r]`` --
    i.e. only for a block the row actually selected -- so the value is never loaded at all.
    Verified by poisoning the padded entries with ``1e3`` / ``-1e3`` / ``inf`` / ``NaN``:
    ``out`` and ``dQ`` come back **bitwise** unchanged and ``dK`` / ``dV`` / ``dGate``
    within their own ``atomicAdd`` jitter, in both the kernel and the reference. It is
    ``0`` rather than anything else only because that keeps the tensor finite for any
    consumer that scans it whole.

    **Forced slots must not keep their ``-inf``.** The indexer writes ``forced_value``
    (default ``-inf``) on each query's own diagonal block, which it selects
    unconditionally rather than by score. Passed to attention as a gate that is
    ``exp(-inf) = 0``, i.e. it masks the query's own block -- destroying local attention
    while returning finite, plausible numbers.

    **A row can have no ranked slot at all, and that is the NaN risk.** A query in the
    first block selects only its own (forced) block, so its whole row is ``-inf``;
    measured 256 of 2048 rows on a 1024-token bf16 probe. ``logsumexp`` over such a row
    is ``-inf``, so ``val - lse`` is ``NaN`` -- and while masking the *forward* with
    ``torch.where`` hides it, ``logsumexp``'s **backward** on an all-``-inf`` row still
    produces ``NaN`` and routes it into ``val.grad``. Measured before the fix: 0 NaN in
    the forward, **1280 NaN in ``val.grad``**. Two things here prevent it, and both are
    needed:

    1. non-ranked slots enter ``logsumexp`` as a **constant** ``-inf`` rather than as
       ``val``'s own ``-inf``, so no gradient path to ``val`` exists through them;
    2. ``lse`` is replaced by ``0`` on rows with no ranked slot, so no ``-inf - -inf``
       is ever formed.

    Args:
        val (torch.Tensor): ``[kv_head_num, total_q, slot_num]`` fp32 block scores from
            :func:`~focus.kernels.msa.block_indexer_interface.msa_block_indexer`.
        idx (torch.Tensor): ``[kv_head_num, total_q, slot_num]`` int32 selected block
            ids, ``-1`` on padded slots. Read only to classify the slots.
        norm_type (str): one of ``SCORE_TRANSFORMS``. ``"none"`` keeps the raw scores on
            ranked slots (no normalization -- but forced and padded slots are still
            zeroed, so it is *not* an identity). ``"logsoftmax"`` normalizes each row's
            ranked slots to sum to ``1`` after ``exp``. ``"logsoftmax-ps"`` is the same
            with **partition scaling**: a row's ranked gates sum to the *number* of
            ranked slots instead of to ``1``, so the mean gate is ``1`` regardless of how
            many blocks a query kept. Defaults to "logsoftmax".

    Returns:
        torch.Tensor: ``[kv_head_num, total_q, slot_num]``, same dtype as ``val``,
        finite everywhere. Differentiable w.r.t. ``val`` on ranked slots only.

    Raises:
        ValueError: if ``norm_type`` is not in ``SCORE_TRANSFORMS``.
    """
    if norm_type not in SCORE_TRANSFORMS:
        raise ValueError(
            f"Invalid norm_type: {norm_type!r}, expected one of {SCORE_TRANSFORMS}")

    ranked = (idx >= 0) & (val > float("-inf"))

    if norm_type == "none":
        return torch.where(ranked, val, 0.0)

    # Constant `-inf` on non-ranked slots, not `val`'s own: see note 1 above.
    val_ranked = torch.where(ranked, val, float("-inf"))
    lse = torch.logsumexp(val_ranked, dim=-1, keepdim=True)
    # `0` on rows with nothing ranked, so `-inf - -inf` is never formed: note 2 above.
    lse = torch.where(ranked.any(dim=-1, keepdim=True), lse, 0.0)

    val_new = val_ranked - lse
    if norm_type == "logsoftmax-ps":
        val_new = val_new + torch.log(ranked.sum(-1, keepdim=True).clamp_min(1.0))
    return torch.where(ranked, val_new, 0.0)


# TODO (future): dyrel, i.e., use a [head_num, num_sel] shape learnable bias as the 
# additive position encoding
def minimax_sparse_attention(
    q: torch.Tensor,            # (total_q, nhead_q, head_dim)
    k: torch.Tensor,            # (total_kv, nhead_kv, head_dim)
    v: torch.Tensor,            # (total_kv, nhead_kv, head_dim)
    q_idx: torch.Tensor,        # (total_q, nhead_kv, head_dim_idx)
    k_idx: torch.Tensor,        # (total_k, 1, head_dim_idx)
    cu_seqlens_q: torch.Tensor, # (batch_size + 1)
    cu_seqlens_k: torch.Tensor, # (batch_size + 1)
    max_seqlen_q: int,
    max_seqlen_k: int,
    topk: int = 16,
    block_size: int = 128,
    force_local_blocks: int = 0,
    rirope_inv_freqs: Optional[torch.Tensor] = None, # RiRoPE
    sm_scale: Optional[float] = None,
    sm_scale_idx: Optional[float] = None,
    softmax1:bool=True,      # enable softmax off by 1
    indexer_learning:str="log-gate", # {"distillation", "log-gate"}
    score_transform:str="logsoftmax", # {"none", "logsoftmax", "logsoftmax-ps"}
) -> torch.Tensor:
    """MiniMax Sparse Attention end to end: indexer -> score transform -> attention.

    Composes the two entry points -- :func:`~focus.kernels.msa.msa_block_indexer` for the
    selection and :func:`~focus.kernels.msa.bsa_attn_cute` for the attention -- into the
    call a model layer makes. The interesting part is ``indexer_learning``, which decides
    **how the indexer gets a training signal**, since the top-k between the two stages is
    discrete and carries no gradient:

    ``"log-gate"``
        The transformed block scores are handed to attention as an additive log-domain
        logit bias, so ``d loss / d q_idx`` exists and the indexer's own projections train
        from the attention loss directly. The top-k stays discrete.

    ``"distillation"``
        No gate reaches attention; the indexer is expected to be trained by a separate
        auxiliary loss (e.g. distilling the true attention distribution). ⚠️ **This
        function returns only ``out``, so it hands the caller no access to the scores such
        a loss would need** -- in this mode the indexer's graph is built and then dropped.
        Usable for inference and for a frozen indexer; a distillation *loss* has to score
        the blocks itself for now.

    The indexer's ``q_idx`` / ``k_idx`` are **not** attention's ``q`` / ``k``: MSA's
    design has the indexer as a cheap proxy with its own projections, and this signature
    keeps them separate.

    Args:
        q (torch.Tensor): ``[total_q, q_head_num, head_dim]`` fp16/bf16 queries, varlen
            packed.
        k (torch.Tensor): ``[total_k, kv_head_num, head_dim]`` keys, same dtype as ``q``.
        v (torch.Tensor): ``[total_k, kv_head_num, head_dim]`` values, same dtype as ``q``.
        q_idx (torch.Tensor): ``[total_q, kv_head_num, head_dim_idx]`` the **indexer's**
            queries. One per KV head, because retrieval is shared across the GQA group.
        k_idx (torch.Tensor): ``[total_k, 1, head_dim_idx]`` the indexer's keys.
        cu_seqlens_q (torch.Tensor): ``[seq_num + 1]`` int32 cumulative query lengths.
        cu_seqlens_k (torch.Tensor): ``[seq_num + 1]`` int32 cumulative key lengths.
        max_seqlen_q (int): the largest ``seqlen_q`` in the batch; sizes the indexer grid.
        max_seqlen_k (int): the largest ``seqlen_k`` in the batch. Tightens the indexer's
            block-id capacity guard, which otherwise falls back to ``k_idx.shape[0]``; it
            reaches no kernel and changes no result.
        topk (int): blocks selected by score, on top of the forced ones. Defaults to 16.
        block_size (int): KV block size. 128 on SM90. Defaults to 128.
        force_local_blocks (int): blocks forced *in addition* to each query's own, which
            is always forced. Defaults to 0.
        rirope_inv_freqs (Optional[torch.Tensor]): ``[head_dim // 2]`` fp32 RoPE inverse
            frequencies. Passing it enables **RiRoPE** (reindexed RoPE), where a key's
            effective position is its selected-block ordinal rather than its absolute
            index. Pass un-rotated ``q`` / ``k``. Defaults to None, i.e. PE off.
        sm_scale (Optional[float]): attention softmax scale. Defaults to None, i.e.
            ``head_dim ** -0.5``.
        sm_scale_idx (Optional[float]): scale applied inside the indexer before the block
            ``max``. Defaults to None, i.e. ``head_dim_idx ** -0.5``.
        softmax1 (bool): **softmax off by one** -- one extra virtual logit of ``0``
            carrying no ``V``, letting a row attend to nothing rather than spending its
            full mass on its best available key. Defaults to True.
        indexer_learning (str): ``"log-gate"`` or ``"distillation"``; see above.
            Defaults to "log-gate".
        score_transform (str): one of ``SCORE_TRANSFORMS``, applied to the indexer's
            scores before they become the gate. Ignored when
            ``indexer_learning="distillation"``. Defaults to "logsoftmax".

    Returns:
        torch.Tensor: ``out`` ``[total_q, q_head_num, head_dim]``, same dtype as ``q``.

    Raises:
        ValueError: if ``indexer_learning`` or ``score_transform`` is not a recognised
            value.
    """
    if indexer_learning not in {"distillation", "log-gate"}:
        raise ValueError(f"Invalid indexer_learning: {indexer_learning}")

    if score_transform not in SCORE_TRANSFORMS:
        raise ValueError(
            f"Invalid score_transform: {score_transform!r}, expected one of "
            f"{SCORE_TRANSFORMS}")

    sel = msa_block_indexer(
        q_idx, k_idx, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q,
        topk, block_size, force_local_blocks,
        sm_scale_idx, val_dtype=torch.float32,
        max_seqlen_k=max_seqlen_k,
    )
    # both (nhead_kv, total_q, num_sel) -- head-major, unlike q/k/v. num_sel =
    # 1 + force_local_blocks + topk. Retrieval is per query token, shared across
    # the GQA group, which is why axis 0 is nhead_kv rather than nhead_q.
    q2k_inds, q2k_scores = sel.idx, sel.val

    # log-gate allows the indexer get gradient from attention, it is enabled when
    # a tensor is passed to the `q2k_val` parameter in `bsa_attn_cute()`.
    # Otherwise, if None is passed to `q2k_val`, the backward through attention is disabled
    if indexer_learning == "log-gate":
        q2k_scores = indexer_score_transform(q2k_scores, q2k_inds, score_transform)
    else:
        q2k_scores = None # pass `q2k_val = None` means disable log-gate bsa

    o = bsa_attn_cute(q, k, v,
        cu_seqlens_q, cu_seqlens_k,
        q2k_idx=q2k_inds,
        q2k_val=q2k_scores,
        block_size=block_size,
        sm_scale=sm_scale,
        rope_inv_freqs=rirope_inv_freqs,
        softmax1=softmax1)

    return o
