# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors
"""E8M0 helpers MegaMoEInternode does not share with ``mxfp4_gemm_common``.

Everything else GMM1 / GMM2 need comes from ``aiter.ops.flydsl.kernels.mxfp4_gemm_common``
directly; ``_e8m0_*`` here compare against an unsigned constant.
"""

import flydsl.expr as fx


def _e8m0_roundup(amax_f32, max_norm=6.0):
    wi = (amax_f32 * fx.Float32(1.0 / float(max_norm))).bitcast(fx.Int32)
    bexp = (wi + fx.Int32(0x7FFFFF)).shrui(fx.Int32(23)) & fx.Int32(0xFF)
    lt = fx.Uint32(bexp) < fx.Uint32(254)
    return lt.select(bexp, fx.Int32(254))


def _e8m0_from_amax(amax_f32, max_norm=6.0):
    e8m0 = _e8m0_roundup(amax_f32, max_norm=max_norm)
    qscale = (e8m0 << fx.Int32(23)).bitcast(fx.Float32)
    return e8m0, qscale


# ---------------------------------------------------------------------------
# FP8 block quantization on CDNA3 (gfx942)
#
# CDNA4 (gfx95x) packs with v_cvt_scalef32_pk_fp8_f32 into OCP E4M3 (max 448).
# gfx942 has neither the scaled convert nor OCP E4M3: its FP8 is E4M3FNUZ (max
# 240, and 0x80 is NaN rather than -0), reached through v_cvt_pk_fp8_f32.
# Checked by an offline compile per target (FlyDSL 0.5.5): on gfx942
# v_cvt_pk_fp8_f32 / v_cvt_pk_f32_fp8 select, v_cvt_scalef32_pk_{fp8,fp4}_f32 and
# v_mfma_scale_f32_16x16x128_f8f6f4 do not.
#
# The block exponent below is aiter's gfx942 MXFP8 rule
# (aiter.utility.fp4_utils.gfx942_mxfp8_block_exponent, the in-kernel quant of
# moe_2stage_a16wmix/gemm1_a8w4_gfx942.py), computed on the float bits.
# ---------------------------------------------------------------------------

# Half the smallest E4M3FNUZ subnormal: anything at or below it rounds to zero.
_FNUZ_HALF_SUBNORMAL = 2.0**-11


def target_has_scaled_cvt() -> bool:
    """Whether the FlyDSL compile target has the CDNA4 scaled FP conversions."""
    from flydsl.runtime.device import get_rocm_arch

    return str(get_rocm_arch() or "").startswith("gfx95")


def target_has_scaled_mfma() -> bool:
    """Whether the target has mfma_scale_f32_16x16x128_f8f6f4 (CDNA4, with the converts)."""
    return target_has_scaled_cvt()


def target_lds_limit_bytes() -> int:
    """LDS bytes one CTA may allocate: 160 KiB on CDNA4, 64 KiB on CDNA3."""
    return (160 if target_has_scaled_mfma() else 64) * 1024


def fnuz_e8m0_from_amax(amax_f32):
    """E4M3FNUZ 1x32 block scale of a non-negative f32 block maximum.

    Returns ``(e8m0, inv)``: the biased E8M0 byte as Int32, the smallest
    exponent with ``amax / 2**e <= 240``, and ``2**-e`` as Float32. A zero
    block gives ``e8m0 == 0``.
    """
    bits = amax_f32.bitcast(fx.Int32)
    ex = ((bits >> fx.Int32(23)) & fx.Int32(0xFF)) - fx.Int32(134)
    ex = ex + ((bits & fx.Int32(0x7FFFFF)) > fx.Int32(0x700000)).select(
        fx.Int32(1), fx.Int32(0)
    )
    ex = fx.min(fx.max(ex, fx.Int32(-127)), fx.Int32(127))
    return ex + fx.Int32(127), fnuz_inv_scale(ex + fx.Int32(127))


def fnuz_inv_scale(e8m0):
    """``2**(127 - e8m0)`` as Float32: the multiplier that undoes an E8M0 scale."""
    return ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)


def fnuz_pack4(vals, inv):
    """Four f32 values times ``inv`` as one i32 of E4M3FNUZ bytes, value 0 in byte 0."""
    from flydsl.expr import math as fmath
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T

    zero = fx.Float32(0.0)
    half_sub = fx.Float32(_FNUZ_HALF_SUBNORMAL)
    q = []
    for v in vals:
        sv = fx.Float32(v) * inv
        # A negative value that rounds to zero would encode as 0x80, NaN in FNUZ.
        q.append(((fmath.absf(sv) <= half_sub).select(zero, sv)).ir_value())
    # v_cvt_pk_fp8_f32: no stable FlyDSL API (not in rocdl.__all__).
    packed = rocdl.cvt_pk_fp8_f32(T.i32, q[0], q[1], fx.Int32(0).ir_value(), 0)
    return fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, q[2], q[3], packed, 1))
