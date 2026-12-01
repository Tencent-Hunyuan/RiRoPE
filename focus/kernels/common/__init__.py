"""``focus.kernels.common`` -- helpers shared across kernel families.

Nothing here belongs to one family; everything here is imported by several. The split is
by **what a helper needs to run**, not by topic, because that is what decides who can
import it:

* :mod:`~focus.kernels.common.py_utils` -- pure Python / torch arithmetic (``ceildiv``,
  ``maybe_contiguous``, ...). No Triton, no CuTe, no GPU.
* :mod:`~focus.kernels.common._cute_rt` -- the CuTe-DSL compile/launch plumbing and the
  SM90 WGMMA idioms. Imports ``cutlass`` / ``quack`` **at module scope**, so importing it
  requires a working CuTe-DSL install.
* :mod:`~focus.kernels.common.triton` -- Triton device functions shared by several
  families (the online top-k).

⚠️ **Nothing is re-exported here.** A bare ``focus.kernels.common`` import would otherwise
drag the CuTe-DSL stack in for a caller that only wanted ``ceildiv`` -- import from the
submodule that owns the helper.
"""
