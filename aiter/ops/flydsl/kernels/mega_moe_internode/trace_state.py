# SPDX-License-Identifier: MIT
"""Optional per-CTA timestamps for the fused MegaMoEInternode kernel (debug only).

MEGAMOE_TRACE=1: the operator allocates an int64 [grid, SLOTS] device buffer and sets
ADDR before the single kernel is traced; thread 0 of each CTA then writes the 100 MHz
s_memrealtime counter at fixed points (slot: 0 kernel entry, 1 GEMM1 consumer start
(compute CTAs), 2 stage1 end, 3 after the stage1->stage2 hand-off, 4 after GEMM2 (k1),
5 after combine (k2, combine CTAs; others = slot 4)). ADDR is baked in at trace time
and the single kernel's name carries it, so a cached binary is never reused for
another buffer.
"""

import flydsl.expr as fx
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import gpu

ADDR = 0
SLOTS = 8
BUF = None  # process-wide device buffer (see MegaMoEInternode._init_launchers)


def stamp(slot):
    import os as _o

    only = _o.environ.get("MEGAMOE_TRACE_ONLY", "")
    if ADDR and (not only or str(slot) in only.split(",")):
        if _o.environ.get("MEGAMOE_TRACE_NOIF", "0") == "1":
            _stamp_all(ADDR, slot)
        else:
            _stamp(ADDR, slot)


def _stamp_all(addr, slot):
    # No branch: every thread stores (same address, values a few cycles apart).
    from .. import communication_ops_utils as _cu
    from . import communication as _c2

    t = _cu.memrealtime()
    a = fx.Int64(addr) + (fx.Int64(fx.Int32(fx.block_idx.x)) * fx.Int64(SLOTS)
                          + fx.Int64(slot)) * fx.Int64(8)
    _c2.store_i64_global_system_relaxed(a, t)


@ASTRewriter.transform
def _stamp(addr, slot):
    from .. import communication_ops_utils as _cu
    from . import communication as _c2

    if fx.Int32(gpu.thread_id("x")) == fx.Int32(0):
        t = _cu.memrealtime()
        a = fx.Int64(addr) + (fx.Int64(fx.Int32(fx.block_idx.x)) * fx.Int64(SLOTS)
                              + fx.Int64(slot)) * fx.Int64(8)
        _c2.store_i64_global_system_relaxed(a, t)


def config_tag():
    """Kernel-name tag of the stamp configuration (keeps cached binaries apart)."""
    import os as _o

    only = _o.environ.get("MEGAMOE_TRACE_ONLY", "all").replace(",", "")
    s1 = _o.environ.get("MEGAMOE_TRACE_STAGE1", "0")
    ni = _o.environ.get("MEGAMOE_TRACE_NOIF", "0")
    return f"s{only}g{s1}n{ni}"
