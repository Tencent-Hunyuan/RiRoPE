"""OLMo3 attention layer backed by the composed MSA LogGate functional."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional, Tuple

import torch
from torch import nn

from focus.functional.msa import SCORE_TRANSFORMS, indexer_score_transform
from focus.kernels.msa import bsa_attn_cute, msa_block_indexer
from transformers.models.olmo3.modeling_olmo3 import (
    Olmo3Attention,
    Olmo3RMSNorm,
    Olmo3RotaryEmbedding,
    apply_rotary_pos_emb,
)



def _grouped_minimax_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    topk: int = 16,
    block_size: int = 128,
    force_local_blocks: int = 0,
    rirope_inv_freqs: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    sm_scale_idx: Optional[float] = None,
    softmax1: bool = True,
    score_transform: str = "logsoftmax",
) -> torch.Tensor:
    """Compose compact grouped indexing with the KV-head MSA attention API.

    The Focus kernels remain KV-head based.  The model saves scoring work by using
    fewer index heads, transforms the compact LogGate scores, then widens only the
    ``[head, token, selected_slot]`` tensors before block-sparse attention.
    """
    if score_transform not in SCORE_TRANSFORMS:
        raise ValueError(
            f"Invalid score_transform: {score_transform!r}, expected one of "
            f"{SCORE_TRANSFORMS}"
        )

    index_head_num = q_idx.shape[1]
    kv_head_num = k.shape[1]
    if index_head_num > kv_head_num or kv_head_num % index_head_num != 0:
        raise ValueError(
            f"index_head_num ({index_head_num}) must divide kv_head_num "
            f"({kv_head_num}) for grouped MSA retrieval"
        )
    index_group_size = kv_head_num // index_head_num

    selection = msa_block_indexer(
        q_idx,
        k_idx,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        topk,
        block_size,
        force_local_blocks,
        sm_scale_idx,
        val_dtype=torch.float32,
        max_seqlen_k=max_seqlen_k,
    )
    q2k_idx, q2k_scores = selection.idx, selection.val

    q2k_scores = indexer_score_transform(q2k_scores, q2k_idx, score_transform)

    if index_group_size > 1:
        q2k_idx = q2k_idx.repeat_interleave(index_group_size, dim=0)
        if q2k_scores is not None:
            q2k_scores = q2k_scores.repeat_interleave(index_group_size, dim=0)

    return bsa_attn_cute(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        q2k_idx=q2k_idx,
        q2k_val=q2k_scores,
        block_size=block_size,
        sm_scale=sm_scale,
        rope_inv_freqs=rirope_inv_freqs,
        softmax1=softmax1,
    )


class MSAIndexerProjection(nn.Module):
    """Learned g8-compatible index Q/K projections; intentionally no detach."""

    def __init__(self, config):
        super().__init__()
        self.d_idx = config.index_head_dim or config.head_dim
        self.n_heads = config.index_n_heads or config.num_key_value_heads
        self.q_proj = nn.Linear(
            config.hidden_size, self.n_heads * self.d_idx, bias=False
        )
        self.k_proj = nn.Linear(config.hidden_size, self.d_idx, bias=False)
        self.q_norm = Olmo3RMSNorm(self.d_idx)
        self.k_norm = Olmo3RMSNorm(self.d_idx)
        self.apply_rope = bool(config.msa_index_rope)

    def forward(self, hidden_states, cos, sin):
        batch, seq_len, _ = hidden_states.shape
        q_idx = self.q_norm(
            self.q_proj(hidden_states).view(
                batch, seq_len, self.n_heads, self.d_idx
            )
        )
        k_idx = self.k_norm(
            self.k_proj(hidden_states).view(batch, seq_len, 1, self.d_idx)
        )
        if self.apply_rope:
            q_idx, k_idx = apply_rotary_pos_emb(
                q_idx, k_idx, cos, sin, unsqueeze_dim=2
            )
        return q_idx, k_idx


class MSALogGateAttention(Olmo3Attention):
    """One-branch sparse attention: MSA indexer + PS LogGate + MSA attention."""

    def __init__(self, config, layer_idx):
        super().__init__(config=config, layer_idx=layer_idx)
        self.h_q = config.num_attention_heads
        self.h_kv = config.num_key_value_heads

        self.layerwise_qk_norm = bool(config.layerwise_qk_norm)
        if not self.layerwise_qk_norm:
            # The production 7B config uses OLMo3's native full-projection QK
            # norm. Keep the per-head variant only for existing ablation configs.
            self.q_norm = Olmo3RMSNorm(self.head_dim)
            self.k_norm = Olmo3RMSNorm(self.head_dim)

        self.indexer = MSAIndexerProjection(config)
        self.block_size = int(config.msa_block_size)
        self.topk = int(config.msa_topk)
        self.force_local_blocks = int(config.msa_force_local_blocks)
        self.score_transform = str(config.msa_score_transform)
        self.softmax1 = bool(config.msa_softmax1)
        self.rope_mode = str(config.msa_rope_mode)

        # Non-owning reference to the model-level RotaryEmbedding. Keeping the
        # module in a tuple avoids registering it again below every MSA layer,
        # which would duplicate state-dict/FSDP traversal. Dynamic PE rebuilds
        # frequencies from config in FP32 at forward time, without widening
        # a rounded half-precision buffer.
        self._rotary_emb_ref: Tuple[nn.Module, ...] = ()

        # Marker used by model construction/tests; the callable is also the complete
        # production path this layer invokes.
        self.msa_func = _grouped_minimax_sparse_attention

    def _bind_rotary_emb(self, rotary_emb: nn.Module) -> None:
        """Bind the shared model-level RoPE module without registering a child."""
        self._rotary_emb_ref = (rotary_emb,)

    def _get_rirope_inv_freqs(self, q: torch.Tensor) -> torch.Tensor:
        """Build fp32 RiRoPE inverse frequencies from the shared default RoPE config."""
        if not self._rotary_emb_ref:
            raise RuntimeError(
                "MSALogGateAttention has no shared RotaryEmbedding binding; "
                "RiRoPE cannot silently fall back to NoPE"
            )
        rotary_emb = self._rotary_emb_ref[0]
        rope_type = rotary_emb.rope_type
        if isinstance(rope_type, dict):
            rope_type = rope_type["full_attention"]
        if rope_type != "default":
            raise ValueError("MSA RiRoPE currently requires default OLMo3 RoPE")
        # Module.to(dtype=...) casts non-persistent buffers too. Reconstruct the
        # tiny frequency vector in fp32 instead of widening rounded bf16 values.
        if isinstance(rotary_emb.rope_type, dict):
            inv_freq, _ = rotary_emb.compute_default_rope_parameters(
                self.config, device=q.device, layer_type="full_attention"
            )
        else:
            inv_freq, _ = Olmo3RotaryEmbedding.compute_default_rope_parameters(
                self.config, device=q.device
            )
        if inv_freq.shape != (self.head_dim // 2,):
            raise RuntimeError(
                f"RiRoPE inv_freq must have shape ({self.head_dim // 2},), got "
                f"{tuple(inv_freq.shape)}"
            )
        return inv_freq

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        output_attentions=None,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch, seq_len, _ = hidden_states.shape
        if batch != 1:
            raise ValueError(
                f"MSA LogGate expects one packed row (batch=1), got batch={batch}"
            )
        if position_embeddings is None:
            raise ValueError("MSA LogGate requires precomputed position embeddings")
        cos, sin = position_embeddings

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        if self.layerwise_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q = q.view(batch, seq_len, self.h_q, self.head_dim)
        k = k.view(batch, seq_len, self.h_kv, self.head_dim)
        v = v.view(batch, seq_len, self.h_kv, self.head_dim)
        if not self.layerwise_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        rirope_inv_freqs = None
        if self.rope_mode in ("vanilla_rope", "yarn", "hope"):
            q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=2)
        elif self.rope_mode == "rirope":
            # RiRoPE owns both the intra-block and selected-block-ordinal
            # rotations.  Passing vanilla-rotated Q/K here would double-rotate them.
            rirope_inv_freqs = self._get_rirope_inv_freqs(q)
        elif self.rope_mode == "nope":
            # Deliberately leave main Q/K unrotated and keep rope_inv_freqs=None.
            # Together with msa_index_rope=False this is the position-free control
            # for the otherwise identical RiRoPE experiment.
            pass
        else:  # The config validates this; retain a local guard for direct construction.
            raise ValueError(f"Unsupported MSA RoPE mode: {self.rope_mode!r}")

        # No detach: LogGate gradients train both these projections and the backbone
        # hidden states that produced them.
        q_idx, k_idx = self.indexer(hidden_states, cos, sin)

        if past_key_values is not None:
            # Cache tensors follow HF's [B,H,L,D] convention. MSA itself is
            # seq-major, so transpose only at the cache boundary. Main K is
            # already pre-rotated in vanilla/YaRN/HoPE modes. RiRoPE and
            # NoPE cache raw K; RiRoPE rotates inside the MSA API.
            cache_kwargs = {"cache_position": cache_position}
            cached_k, cached_v = past_key_values.update(
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                self.layer_idx,
                cache_kwargs,
            )
            k = cached_k.transpose(1, 2).contiguous()
            v = cached_v.transpose(1, 2).contiguous()

            # The indexer has an independent projection, so main-attention K
            # cannot stand in for k_idx. Cache only historical index K; q_idx,
            # selections, and LogGate values are query-dependent and recomputed.
            index_cache_idx = self.config.num_hidden_layers + self.layer_idx
            index_k_cache = k_idx.transpose(1, 2).contiguous()
            empty_v = index_k_cache.new_empty(
                index_k_cache.shape[0],
                index_k_cache.shape[1],
                index_k_cache.shape[2],
                0,
            )
            cached_index_k, _ = past_key_values.update(
                index_k_cache,
                empty_v,
                index_cache_idx,
                cache_kwargs,
            )
            k_idx = cached_index_k.transpose(1, 2).contiguous()

        cu_q = kwargs.get("cu_seq_lens_q")
        cu_k = kwargs.get("cu_seq_lens_k")
        if past_key_values is not None:
            # Cached prefill/decode is a single rectangular sequence:
            # current queries against the complete key/index-key prefix.
            full_k_len = k.shape[1]
            cu_q = torch.tensor([0, seq_len], device=q.device, dtype=torch.int32)
            cu_k = torch.tensor([0, full_k_len], device=q.device, dtype=torch.int32)
            max_q, max_k = seq_len, full_k_len
        elif cu_q is None or cu_k is None:
            cu_q = torch.tensor([0, seq_len], device=q.device, dtype=torch.int32)
            cu_k = cu_q
            max_q = max_k = seq_len
        else:
            cu_q = cu_q.to(device=q.device, dtype=torch.int32)
            cu_k = cu_k.to(device=q.device, dtype=torch.int32)
            max_q = int(kwargs.get("max_length_q", seq_len))
            max_k = int(kwargs.get("max_length_k", seq_len))

        # Accelerate moves this layer's inputs but does not select the ambient
        # CUDA device. Triton/CuTe launches must use the device owning Q/K/V,
        # including when consecutive layers belong to different GPUs.
        with torch.cuda.device(q.device) if q.is_cuda else nullcontext():
            out = self.msa_func(
                q[0].contiguous(),
                k[0].contiguous(),
                v[0].contiguous(),
                q_idx[0].contiguous(),
                k_idx[0].contiguous(),
                cu_q,
                cu_k,
                max_q,
                max_k,
                topk=self.topk,
                block_size=self.block_size,
                force_local_blocks=self.force_local_blocks,
                rirope_inv_freqs=rirope_inv_freqs,
                sm_scale=self.scaling,
                softmax1=self.softmax1,
                score_transform=self.score_transform,
            )
        out = self.o_proj(out.reshape(1, seq_len, -1))
        return out, None


__all__ = [
    "MSAIndexerProjection",
    "MSALogGateAttention",
    "_grouped_minimax_sparse_attention",
]
