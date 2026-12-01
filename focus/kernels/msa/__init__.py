"""Production block-sparse attention and trainable indexer kernels for SM90.

Exports the CuTe forward/backward attention, Triton block indexer, sparse
index construction, and intra-block rotary transform used by the paper.
"""
from .blocksparse_attn_interface import BSACuteAttentionFunction, bsa_attn_cute
from .blocksparse_attn_bwd import bsa_bwd_fused_ws
from .blocksparse_attn_bwd_preprocess import bsa_bwd_preprocess
from .blocksparse_attn_fwd import bsa_fwd_cute_ws
from .block_indexer_fwd import (
    BlockIndexerOutput,
    block_argmax_dtype,
    msa_block_scores_topk_varlen,
)
from .block_indexer_bwd import msa_block_indexer_bwd
from .block_indexer_interface import MSABlockIndexerFunction, msa_block_indexer
from .intra_block_rope import rotate_intra_block_fused
from .sparse_index import (
    SparseIndex,
    build_block_doc_map,
    build_k2q_csr,
    build_q2k,
    build_sparse_index,
    build_token_block_base,
)

__all__ = [
    "bsa_attn_cute",
    "BSACuteAttentionFunction",
    "bsa_bwd_fused_ws",
    "bsa_fwd_cute_ws",
    "bsa_bwd_preprocess",
    "msa_block_scores_topk_varlen",
    "msa_block_indexer",
    "BlockIndexerOutput",
    "msa_block_indexer_bwd",
    "MSABlockIndexerFunction",
    "block_argmax_dtype",
    "SparseIndex",
    "build_sparse_index",
    "build_q2k",
    "build_k2q_csr",
    "build_block_doc_map",
    "build_token_block_base",
    "rotate_intra_block_fused",
]
