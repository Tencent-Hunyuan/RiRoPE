"""Whether the kernel wrappers should run the ``q2k`` index-protocol checks.

🔴 **The checks themselves moved to** :mod:`focus.protocol.selection`; what stayed
here is the *policy* -- one env-var switch. The split is by layer, not by topic: the
invariants are a data contract both the kernels and the references depend on, so they
belong below both; "does the hot path pay for verifying them" is a kernel tuning decision
and belongs with the kernels.

⚠️ That move also removed the tree's second ``focus.reference -> focus.kernels`` import
edge (:mod:`focus.reference.msa.blocksparse_attn` needed ``check_index_protocol``), which
is why the reference's import of it no longer has to be function-local.

**The checks are opt-in and OFF by default in production.** They are contract checks, the
contract holds by construction, and running them per call is pure overhead. Measured
against the forward they guard:

=========  =========  ==========  ===========  =========
``S``      seq_num    check       forward      share
=========  =========  ==========  ===========  =========
8192       1          1.72 ms     7.02 ms      **24.5%**
16384      1          1.84 ms     16.10 ms     **11.5%**
16384      8          0.57 ms     3.03 ms      **18.9%**
=========  =========  ==========  ===========  =========

⚠️ The cost is inherent to what they are: a Python loop over sequences plus a ``.tolist()``
on ``cu_seqlens`` (a device sync). ⚠️ They fire **only when ``rope_inv_freqs`` is set**, so
the PE-off path was never affected -- which is why this never showed up in the FA4
comparison numbers.
"""
import os

_ENV = "FOCUS_CHECK_INDEX_PROTOCOL"


def checks_enabled() -> bool:
    """Whether the kernel wrappers should run the protocol checks. **Default: no.**

    Enabled by setting ``FOCUS_CHECK_INDEX_PROTOCOL=1``. The test suite turns it on for
    every test (``tests/kernels/msa/conftest.py``), which is where the invariants are
    actually at risk -- new selection builders, new index transforms -- and where the
    11.5-24.5% does not matter.

    ⚠️ **Read at call time, not import time**, so a test (or a debugging session) can flip
    it with ``monkeypatch.setenv`` without reimporting the package.

    🔴 **Do not read "off by default" as "these do not matter".** A violation is
    **silent**: every position simply shifts, which reads as a numerical problem rather
    than a contract violation. Measured: drop the diagonal and **198 of 200** random
    selections disagree with a cumulative-count formulation. The checks are off
    because the contract holds *by construction* (MSA forces the diagonal,
    :func:`~.sparse_index.build_q2k` sorts), not because a violation would be benign.
    """
    return os.environ.get(_ENV, "") not in ("", "0", "false", "False")
