# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MegaMoEInternode rail-record quant (A8), one GPU.

``op_tests/multigpu_tests/test_megamoe_internode.py`` needs two nodes; this runs
the record kernel alone. One launch quantizes BF16 x to 1x32 MXFP8 and packs it
with the routing into ``[q H | scale H/32 | topk_ids | weights | pad]`` records.

The FP8 format follows the card: OCP E4M3 (max 448) on gfx950, E4M3FNUZ (max
240, no negative zero) on gfx942, where the record is built from
v_cvt_pk_fp8_f32 because the scaled converts are CDNA4-only. The torch
reference reproduces each rule on the float bits, so q and scale are compared
byte for byte; ``err`` is the fraction of dequantized values outside tolerance.
"""

import argparse
import importlib
import itertools
import sys
import types

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import gfx942_mxfp8_block_exponent

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950"]
_INV_448_BITS = 0x3B124925  # mega_moe.quant._FP8_E4M3_INV_MAX_POS_BITS


def _load_record_quant():
    """Import the record-quant builder, stubbing ``mori`` when it is absent.

    The package imports its communication kernels, which need ``amd-mori``; the
    record quant itself does not.
    """
    name = "aiter.ops.flydsl.kernels.mega_moe_internode.quant"
    parts = ("mori", "mori.cco", "mori.cco.device", "mori.cco.device.flydsl")
    try:
        cco = importlib.import_module(parts[-1])
        if hasattr(cco, "CoopScope") and hasattr(cco, "Team"):
            return importlib.import_module(name)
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
        return importlib.import_module(name)
    finally:
        for part, prev in saved.items():
            if prev is None:
                sys.modules.pop(part, None)
            else:
                sys.modules[part] = prev


_quant = _load_record_quant()


def run_torch(x, gfx):
    """MXFP8 1x32 reference: (codes uint8 [T, H], E8M0 uint8 [T, H/32], dequant fp32)."""
    tokens, hidden = x.shape
    blocks = x.float().view(tokens, hidden // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True)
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

    ref_q, ref_s, ref_x = run_torch(x, gfx)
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


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "MegaMoEInternode record quant unsupported on %s; skipping",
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
    args = parser.parse_args()

    df = []
    for (tokens, capacity), (hidden, topk) in itertools.product(args.batch, args.shape):
        df.append(test_record_quant(tokens, capacity, hidden, topk))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "MegaMoEInternode record quant summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
