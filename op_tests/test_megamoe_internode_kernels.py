# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEInternode kernels that run on one GPU: rail-record quant (A8), GEMM1 and
GEMM2 (A8W4).

``op_tests/multigpu_tests/test_megamoe_internode.py`` needs two nodes; these
kernels do not communicate, so each is launched alone.

* Record quant: one launch quantizes BF16 x to 1x32 MXFP8 and packs it with the
  routing into ``[q H | scale H/32 | topk_ids | weights | pad]`` records.
* GEMM1: gate/up GEMM of MXFP8 rows against MXFP4 expert weights, SiLU, and the
  MXFP8 requant of h1, in the buffer layouts stage 1 gives the fused kernel.
* GEMM2: down GEMM of MXFP8 h1 against MXFP4 expert weights, as the 8-wave
  n_block-pair CTAs of stage 2 run it; the f32 accumulators are written out in
  place of stage 2's weighting, cast and push.

The FP8 format follows the card: OCP E4M3 (max 448) on gfx950, E4M3FNUZ (max
240, no negative zero) on gfx942, which has neither the scaled FP8 converts nor
the scaled MFMA (both GEMMs run fp8 MFMA 16x16x32 per MX block there). The
torch references reproduce each rule on the float bits. The record is compared
byte for byte; h1 is compared in units of its block scale, within one FP8 step;
the GEMM2 accumulators are compared with the fp64 product.
"""

import argparse
import importlib
import itertools
import sys
import types

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import e8m0_shuffle, gfx942_mxfp8_block_exponent

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]
_INV_448_BITS = 0x3B124925  # mega_moe.quant._FP8_E4M3_INV_MAX_POS_BITS


def _import_all(name):
    pkg = importlib.import_module(name)
    for sub in ("quant", "gemm", "gemm2_pipe", "mega_moe_internode"):
        importlib.import_module(f"{name}.{sub}")
    return pkg


def _load_package():
    """Import the operator package, stubbing ``mori`` when it is absent.

    The package imports its communication kernels, which need ``amd-mori``; the
    kernels tested here do not.
    """
    name = "aiter.ops.flydsl.kernels.mega_moe_internode"
    parts = ("mori", "mori.cco", "mori.cco.device", "mori.cco.device.flydsl")
    try:
        cco = importlib.import_module(parts[-1])
        if hasattr(cco, "CoopScope") and hasattr(cco, "Team"):
            return _import_all(name)
    except ImportError:
        pass
    stubs = {}
    for part in parts:
        mod = types.ModuleType(part)
        mod.__path__ = []
        stubs[part] = mod
    stubs[parts[-1]].CoopScope = types.SimpleNamespace(WARP=0)
    stubs[parts[-1]].Team = types.SimpleNamespace(GDA=0)
    saved = {part: sys.modules.get(part) for part in parts}
    sys.modules.update(stubs)
    try:
        return _import_all(name)
    finally:
        for part, prev in saved.items():
            if prev is None:
                sys.modules.pop(part, None)
            else:
                sys.modules[part] = prev


_pkg = _load_package()
_quant = importlib.import_module(_pkg.__name__ + ".quant")
_gemm = importlib.import_module(_pkg.__name__ + ".gemm")
_gemm2 = importlib.import_module(_pkg.__name__ + ".gemm2_pipe")

_FP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def run_torch(x, gfx, amax_floor=0.0):
    """MXFP8 1x32 reference: (codes uint8 [T, H], E8M0 uint8 [T, H/32], dequant fp32)."""
    tokens, hidden = x.shape
    blocks = x.float().view(tokens, hidden // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=amax_floor)
    if gfx == "gfx942":
        e8m0 = gfx942_mxfp8_block_exponent(amax) + 127
        fp8 = torch.float8_e4m3fnuz
    else:
        # ceil(log2(amax / 448)) on the bits of amax * fl(1 / 448), clamped to a byte.
        inv = torch.tensor(_INV_448_BITS, dtype=torch.int32).view(torch.float32)
        bits = (amax * inv).view(torch.int32)
        e8m0 = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        e8m0 = e8m0.clamp(max=255)
        fp8 = torch.float8_e4m3fn
    scaled = blocks * torch.exp2(127.0 - e8m0.float())
    codes = scaled.to(fp8)
    dequant = codes.float() * torch.exp2(e8m0.float() - 127.0)
    return (
        codes.view(torch.uint8).view(tokens, hidden),
        e8m0.to(torch.uint8).view(tokens, hidden // 32),
        dequant.view(tokens, hidden),
    )


@benchmark()
def test_record_quant(tokens, capacity, hidden, topk):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    gfx = get_gfx_runtime()
    fp8 = torch.float8_e4m3fnuz if gfx == "gfx942" else torch.float8_e4m3fn
    padded = tokens < capacity
    launch = _quant.get_rail_record_quant(
        hidden, topk, "fp8", pad_tokens=capacity if padded else 0
    )
    rec, off_q, off_s, off_i, off_w = launch.layout

    x = (torch.randn(tokens, hidden) * 3.0).to(dtypes.bf16)
    if tokens:
        # An all-zero block, a block whose small negative values round to zero
        # next to a large one, a huge block, and values up to the format maximum.
        x[0, :32] = 0
        x[0, 32:64] = -1e-6
        x[0, 32] = 100.0
        x[0, 64:96] = 1e30
        x[0, 96:128] = torch.linspace(-240.0, 448.0, 32).to(dtypes.bf16)
    ids = torch.randint(-1, 896, (tokens, topk), dtype=torch.int32)
    wts = torch.rand(tokens, topk, dtype=torch.float32)
    # Stale bytes: the kernel must overwrite every live and pad record field.
    out = torch.full((capacity, rec), 0xA5, dtype=torch.uint8)

    block = _quant.BLOCK
    grid = (capacity * (hidden // 32) + block - 1) // block
    args = (
        x.data_ptr(),
        ids.data_ptr(),
        wts.data_ptr(),
        out.data_ptr(),
        tokens,
        grid,
        fx.Stream(torch.cuda.current_stream()),
    )
    compiled = flyc.compile(launch, *args)

    def run():
        compiled(*args)
        return out

    # The record quant kernel starts its block maximum at 1e-10, so an all-zero
    # block gets the scale of 1e-10, not E8M0 0. Its codes are zero either way.
    ref_q, ref_s, ref_x = run_torch(x, gfx, amax_floor=1e-10)
    _, us = run_perftest(run)

    got_q = out[:tokens, off_q : off_q + hidden]
    got_s = out[:tokens, off_s : off_s + hidden // 32]
    got_ids = out[:, off_i : off_i + topk * 4].contiguous().view(torch.int32)
    got_wts = out[:, off_w : off_w + topk * 4].contiguous().view(torch.float32)
    assert torch.equal(got_s, ref_s), "E8M0 scales differ from the reference"
    if gfx == "gfx942":
        assert not (got_q == 0x80).any(), "0x80 is NaN in E4M3FNUZ"
    else:
        # OCP E4M3 has a negative zero; compare both zeros as one code.
        got_q = got_q.masked_fill(got_q == 0x80, 0)
        ref_q = ref_q.masked_fill(ref_q == 0x80, 0)
    assert torch.equal(got_q, ref_q), "FP8 codes differ from the reference"
    assert torch.equal(got_ids[:tokens], ids), "record topk_ids differ"
    assert torch.equal(got_wts[:tokens], wts), "record weights differ"
    if padded:
        assert (out[tokens:, off_q : off_q + hidden] == 0).all(), "pad q not zero"
        assert (out[tokens:, off_s : off_s + hidden // 32] == 127).all(), "pad scale"
        assert (got_ids[tokens:] == -1).all(), "pad ids must be -1"
        assert (got_wts[tokens:] == 0).all(), "pad weights must be zero"

    scale = torch.exp2(got_s.float() - 127.0).repeat_interleave(32, 1)
    got_x = got_q.contiguous().view(fp8).float() * scale
    err = checkAllclose(
        ref_x, got_x, rtol=0, atol=0, msg=f"record quant fp8 [{tokens}, {hidden}]"
    )
    assert err == 0, f"{err:.2%} of dequantized values differ"

    nbytes = tokens * hidden * x.element_size() + capacity * rec
    return {
        "gfx": gfx,
        "flydsl us": us,
        # Two multiplies per element: the block scale and the conversion.
        "flydsl TFLOPS": 2 * tokens * hidden / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
    }


def fp4_dequant(w, scale):
    """Packed E2M1 [..., K / 2] with E8M0 [..., K / 32] -> fp64 [..., K]."""
    w = w.view(torch.uint8)
    nib = torch.stack([w & 15, w >> 4], dim=-1).flatten(-2).long()
    mag = torch.tensor(_FP4_E2M1, dtype=torch.float64)[nib & 7]
    val = torch.where((nib & 8) != 0, -mag, mag)
    return val * torch.exp2(scale.view(torch.uint8).double() - 127.0).repeat_interleave(
        32, dim=-1
    )


@benchmark()
def test_gemm1(tokens, m_blocks, hidden, inter, experts=8):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    gfx = get_gfx_runtime()
    fp8 = torch.float8_e4m3fnuz if gfx == "gfx942" else torch.float8_e4m3fn
    launch = _gemm.get_gemm1_alone(hidden, inter, experts)
    bm = launch.block_m
    rows = m_blocks * bm
    blocks = inter // 32
    scale_chunk = (blocks + 7) // 8 * 256  # h1 scale bytes per 32 rows (8-block groups)

    x = (torch.randn(tokens, hidden) * 2.0).to(dtypes.bf16)
    aq, ascale, x_deq = run_torch(x, gfx)
    # One spare scale row: a pad row indexes one past the last token.
    ascale = torch.cat([ascale, torch.full((1, hidden // 32), 127, dtype=torch.uint8)])
    w1 = torch.randint(0, 256, (experts, 2 * inter, hidden // 2), dtype=torch.uint8)
    w1_scale = torch.randint(
        117, 123, (experts, 2 * inter, hidden // 32), dtype=torch.uint8
    )
    # GEMM1 only reads w1; w2 is a placeholder for the operator's own layout call.
    w2 = torch.zeros(experts, 32, inter // 2, dtype=torch.uint8)
    w2_scale = torch.zeros(experts, 32, blocks, dtype=torch.uint8)
    w1_dev, w1_scale_dev, _, _ = _pkg.MegaMoEInternode.prepare_weights(
        w1, w1_scale, w2, w2_scale
    )
    tile_expert = torch.randint(0, experts, (m_blocks,), dtype=torch.int32)
    tile_row = torch.randint(0, tokens, (rows,), dtype=torch.int32)
    # The last tile is ragged: stage 1 pads it with out-of-range rows.
    tile_row[rows - bm // 4 :] = tokens
    # Stale bytes: the kernel must overwrite every h1 byte and scale.
    h1 = torch.full((rows, inter), 0xA5, dtype=torch.uint8)
    h1_scale = torch.full((m_blocks * bm // 32, scale_chunk), 0xA5, dtype=torch.uint8)

    args = (
        aq.contiguous().data_ptr(),
        ascale.data_ptr(),
        w1_dev.data_ptr(),
        w1_scale_dev.data_ptr(),
        tile_expert.data_ptr(),
        tile_row.data_ptr(),
        h1.data_ptr(),
        h1_scale.data_ptr(),
        tokens,
        m_blocks,
        fx.Stream(torch.cuda.current_stream()),
    )
    compiled = flyc.compile(launch, *args)

    def run():
        compiled(*args)
        return h1

    live = tile_row < tokens
    x_rows = x_deq.double()[tile_row.clamp(max=tokens - 1).long()] * live[:, None]
    ref = torch.empty(rows, inter, dtype=torch.float32)
    for block in range(m_blocks):
        e = int(tile_expert[block])
        y = x_rows[block * bm : (block + 1) * bm] @ fp4_dequant(w1[e], w1_scale[e]).T
        act = F.silu(y[:, :inter]) * y[:, inter:]
        # The kernel materializes h1 in BF16 before the MXFP8 requant.
        ref[block * bm : (block + 1) * bm] = act.float().to(dtypes.bf16).float()
    ref_q, ref_s, ref_h1 = run_torch(ref, gfx)

    _, us = run_perftest(run)

    # h1 scales are stored like e8m0_shuffle: [32 rows][8 blocks][blk % 4][row % 16]
    # dwords holding bytes [blk // 4 % 2 * 2 + row // 16].
    got_s = (
        h1_scale.view(rows // 32, scale_chunk // 256, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .reshape(rows, scale_chunk // 32)[:, :blocks]
    )
    unit = torch.exp2(ref_s.float() - 127.0).repeat_interleave(32, 1)
    got_h1 = h1.view(fp8).float() * torch.exp2(got_s.float() - 127.0).repeat_interleave(
        32, 1
    )
    # One FP8 mantissa step is 1/8; rounding ties and the last float bit of the
    # accumulation can move a value, or a whole block's exponent, by one step.
    err = checkAllclose(
        ref_h1 / unit,
        got_h1 / unit,
        rtol=0.126,
        atol=2.0**-8,
        msg=f"gemm1 a8w4 [{rows}, {inter}] x [{hidden}]",
    )
    assert err == 0, f"{err:.2%} of h1 is more than one FP8 step off"
    same = ((h1 == ref_q) & (got_s == ref_s).repeat_interleave(32, 1)).float().mean()
    assert same > 0.98, f"only {same:.2%} of the h1 codes match the reference"
    assert not got_h1[~live].any(), "pad rows must produce zero h1"

    flops = 2 * rows * 2 * inter * hidden
    nbytes = rows * hidden + m_blocks * 2 * inter * hidden // 2 + rows * inter
    return {
        "gfx": gfx,
        "flydsl us": us,
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
        "codes equal": float(same),
    }


@benchmark()
def test_gemm2(m_blocks, inter, hidden, experts=8, block_n=128):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    gfx = get_gfx_runtime()
    launch = _gemm2.get_gemm2_alone(inter, hidden, experts, block_n=block_n)
    rows = m_blocks * 32
    blocks = inter // 32

    # h1 as GEMM1 leaves it: FP8 rows in K order, scales in the e8m0_shuffle layout.
    h1 = (torch.randn(rows, inter) * 2.0).to(dtypes.bf16)
    h1[0, :32] = 0  # an all-zero block
    aq, ascale, h1_deq = run_torch(h1, gfx)
    ascale_dev = e8m0_shuffle(ascale).contiguous()
    w2 = torch.randint(0, 256, (experts, hidden, inter // 2), dtype=torch.uint8)
    w2_scale = torch.randint(117, 123, (experts, hidden, blocks), dtype=torch.uint8)
    # GEMM2 only reads w2; w1 is a placeholder for the operator's own layout call.
    w1 = torch.zeros(experts, 32, 128, dtype=torch.uint8)
    w1_scale = torch.zeros(experts, 32, 8, dtype=torch.uint8)
    _, _, w2_dev, w2_scale_dev = _pkg.MegaMoEInternode.prepare_weights(
        w1, w1_scale, w2, w2_scale
    )
    tile_expert = torch.randint(0, experts, (m_blocks,), dtype=torch.int32)
    # NaN: the kernel must write every accumulator.
    out = torch.full((rows, hidden), float("nan"), dtype=torch.float32)

    args = (
        aq.contiguous().data_ptr(),
        ascale_dev.data_ptr(),
        w2_dev.contiguous().data_ptr(),
        w2_scale_dev.contiguous().data_ptr(),
        tile_expert.data_ptr(),
        out.data_ptr(),
        m_blocks,
        fx.Stream(torch.cuda.current_stream()),
    )
    compiled = flyc.compile(launch, *args)

    def run():
        compiled(*args)
        return out

    ref = torch.empty(rows, hidden, dtype=torch.float64)
    for block in range(m_blocks):
        e = int(tile_expert[block])
        ref[block * 32 : (block + 1) * 32] = (
            h1_deq.double()[block * 32 : (block + 1) * 32]
            @ fp4_dequant(w2[e], w2_scale[e]).T
        )

    _, us = run_perftest(run)

    # f32 accumulation over K against fp64: far inside 1e-4 of the output spread,
    # while a misplaced weight, scale or row moves values by the spread itself.
    err = checkAllclose(
        ref.float(),
        out,
        rtol=1e-4,
        atol=1e-4 * float(ref.std()),
        msg=f"gemm2 a8w4 [{rows}, {hidden}] x [{inter}]",
    )
    assert err == 0, f"{err:.2%} of the GEMM2 accumulators differ"

    flops = 2 * rows * inter * hidden
    nbytes = rows * inter + m_blocks * hidden * inter // 2 + rows * hidden * 4
    return {
        "gfx": gfx,
        "flydsl us": us,
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": err,
    }


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "MegaMoEInternode single-GPU kernels unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(32, 32), (30, 32), (0, 32), (256, 256), (240, 256), (1024, 1024)],
        help="(tokens, max_tok_per_rank) pairs; tokens < capacity runs the padded kernel",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(3584, 16), (5120, 6)],
        help="(model_dim, topk): Kimi-K3 and DeepSeek-V4.1-Flash",
    )
    parser.add_argument(
        "-g",
        "--gemm1",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(64, 2, 3584, 3072), (1024, 64, 3584, 3072), (256, 16, 5120, 2304)],
        help="(tokens, m_blocks, model_dim, inter_dim) for GEMM1; an m-block is 32 rows",
    )
    parser.add_argument(
        "-g2",
        "--gemm2",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(2, 3072, 3584), (64, 3072, 3584), (16, 2304, 5120)],
        help="(m_blocks, inter_dim, model_dim) for GEMM2; an m-block is 32 rows",
    )
    parser.add_argument(
        "-t",
        "--test",
        choices=["all", "quant", "gemm1", "gemm2"],
        default="all",
        help="which kernel to run",
    )
    args = parser.parse_args()

    if args.test in ("all", "quant"):
        df = []
        for (tokens, capacity), (hidden, topk) in itertools.product(
            args.batch, args.shape
        ):
            df.append(test_record_quant(tokens, capacity, hidden, topk))
        aiter.logger.info(
            "MegaMoEInternode record quant summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
    if args.test in ("all", "gemm1"):
        df = [test_gemm1(*shape) for shape in args.gemm1]
        aiter.logger.info(
            "MegaMoEInternode GEMM1 summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )
    if args.test in ("all", "gemm2"):
        df = [test_gemm2(*shape) for shape in args.gemm2]
        aiter.logger.info(
            "MegaMoEInternode GEMM2 summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
