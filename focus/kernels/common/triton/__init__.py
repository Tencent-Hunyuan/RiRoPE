"""``focus.kernels.common.triton`` -- Triton device functions shared across families.

⚠️ **Nothing is re-exported here.** These modules import ``triton`` at module scope, and
an empty ``__init__`` keeps that cost on whoever actually calls in -- import from
:mod:`~focus.kernels.common.triton.triton_online_topk` directly.
"""
