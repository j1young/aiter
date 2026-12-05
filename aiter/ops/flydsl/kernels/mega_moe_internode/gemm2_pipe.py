# SPDX-License-Identifier: MIT
"""GEMM2 core with a compile-time unrolled K loop (fp8 or fp4 A, fp4 B)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, T
from flydsl.expr.typing import Vector as Vec

from ..moe_2stage_a16wmix.gemm1_a8w4_gfx942 import _fp4x8_to_fp8x8, _to_k8_order
from ..mxfp4_gemm_common import (
    _buffer_rsrc,
    _e8m0_byte_to_f32,
    _lds_ptr3,
    _lds_swizzle_mask,
    global_typed_ptr,
    kBS_stride_k0_dw,
    lds_swizzle_mask_f8,
)
from aiter.ops.flydsl.kernels import buffer_ops

from ..tensor_shim import buf_copy_load, ptr_buf_tensor
from .gemm import mma_one_j, scale_mma_atoms, scale_view


@flyc.jit
def gemm2_compute_pipe(
    lds_base_i32,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_aq,
    i32_max_m_blocks,
    bx_i32,
    lane,
    wave,
    i32_inter,
    i32_hidden,
    *,
    BM,
    BN=256,
    BK=256,
    INTER_MAX,
    aStages,
    explicit_a_row=None,
    eids_stride=1,
    NW=4,
    a_dtype="fp8",
    b_stages=3,
):
    """gemm2_compute_v2 with the K loop unrolled at compile time (K = INTER_MAX).

    B and its scales rotate through ``b_stages`` register stages without
    loop-carried copies, so a K step waits only for its own stage instead of
    vmcnt(0). A keeps an LDS DMA ring of aStages slots (aStages-1 steps ahead) but issues the
    DMA and the ds_reads with per-slot alias scopes and a bare s_barrier, so LLVM
    does not wait for every outstanding LDS DMA before reading one slot. The
    caller must not issue A loads itself.
    """
    assert a_dtype in ("fp8", "fp4") and BK == 256 and BM >= 32 and NW in (4, 8)
    assert aStages >= 2 and b_stages >= 2
    is_f8_a = a_dtype == "fp8"
    a_pack = 1 if is_f8_a else 2
    A_AHEAD = aStages - 1  # A DMA runs this many K steps ahead
    wave_c = wave % fx.Int32(4) if NW == 8 else wave
    KH_TILE_A = BK // a_pack  # A bytes per row and K tile: 256 (fp8) / 128 (fp4)
    lanes_per_row = KH_TILE_A // 16  # one LDS DMA moves 64 lanes x 16 B
    rows_per_call = 64 // lanes_per_row  # 4 (fp8) / 8 (fp4) rows per DMA
    # With more waves than row groups (fp4 BM32: 4 groups, 8 waves) wave w and
    # w + A_NW load the same rows into the same LDS bytes: the duplicate DMA carries
    # identical data, and every wave waits for its own DMA before the step barrier.
    # (Guarding the DMA with a runtime "if wave < A_NW" here gave wrong results.)
    A_NW = min(NW, BM // rows_per_call)
    wave_a = (
        wave % fx.Int32(A_NW) if A_NW < NW else wave
    )  # this wave's A row group owner
    rows_per_wave = BM // A_NW
    assert rows_per_wave % rows_per_call == 0
    n_row_groups = rows_per_wave // rows_per_call
    kMChunks = BM // 16
    kHalves = BK // 128
    numAccN = (BN // 4) // 16
    nPairs = max(1, numAccN // 2)
    kScaleSubBlocks = kMChunks // 2
    slot_bytes = BM * KH_TILE_A
    K_TILES = INTER_MAX // BK
    K_rt = fx.Int32(i32_inter)
    K_BYTES = K_rt // fx.Int32(a_pack)  # A row stride bytes
    kc_rt = K_rt // 256
    kAS_per_chunk_dw = kc_rt * 64
    kBS_stride_n0_dw = kc_rt * 64
    N_OUT_rt = fx.Int32(i32_hidden)
    kbs_per_expert_dw = (N_OUT_rt // 32) * kBS_stride_n0_dw
    num_n_blocks = N_OUT_rt // fx.Int32(BN)
    KH4 = K_rt // 8
    K_SCALE_CHUNKS_MAX = INTER_MAX // 256

    m_block_idx = bx_i32 // num_n_blocks
    n_block_idx = bx_i32 - m_block_idx * num_n_blocks
    eids_ptr = global_typed_ptr(arg_eids, T.i32)
    e_idx = m_block_idx if eids_stride == 1 else m_block_idx * fx.Int32(eids_stride)
    e = rocdl.readfirstlane(T.i32, eids_ptr[e_idx])
    m_row = m_block_idx * BM
    a_row = m_row if explicit_a_row is None else fx.Int32(explicit_a_row)
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    mma_atoms = scale_mma_atoms(a_dtype)

    _dom = '#llvm.alias_scope_domain<id = distinct[0]<>, description = "gmm2_lds">'
    _sc = _ir.ArrayAttr(
        _ir.Attribute.parse(
            "["
            + ", ".join(
                f"#llvm.alias_scope<id = distinct[{i + 1}]<>, domain = {_dom}>"
                for i in range(aStages)
            )
            + "]"
        )
    )
    _scopes = [_sc[i] for i in range(aStages)]

    def _scope_attrs(idx):
        return {
            "alias_scopes": _ir.ArrayAttr.get([_scopes[idx]]),
            "noalias_scopes": _ir.ArrayAttr.get(
                [_scopes[j] for j in range(aStages) if j != idx]
            ),
        }

    def _swz(row):
        return (
            lds_swizzle_mask_f8(row, KH_TILE_A) if is_f8_a else _lds_swizzle_mask(row)
        )

    # A: one buffer descriptor per unit; one LDS DMA moves 64 lanes x 16 B.
    a_rsrc = _buffer_rsrc(
        fx.Int64(arg_aq) + fx.Int64(a_row) * fx.Int64(K_BYTES),
        fx.Int64(BM) * fx.Int64(K_BYTES),
    )
    a_lane_row = lane // fx.Int32(lanes_per_row)
    a_lane_col = (lane % fx.Int32(lanes_per_row)) * fx.Int32(16)
    a_voff = []
    for g in range_constexpr(n_row_groups):
        tile_row = (
            wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call) + a_lane_row
        )
        a_voff.append((a_lane_col ^ _swz(tile_row)) + tile_row * K_BYTES)

    def issue_a(kt):
        slot = kt % aStages
        for g in range_constexpr(n_row_groups):
            lds_off = fx.Int32(slot * slot_bytes) + (
                wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call)
            ) * fx.Int32(KH_TILE_A)
            rocdl.raw_ptr_buffer_load_lds(
                a_rsrc,
                _lds_ptr3(lds_base_i32, lds_off),
                fx.Int32(16),
                a_voff[g],
                fx.Int32(kt * KH_TILE_A),
                fx.Int32(0),
                fx.Int32(0),
                **_scope_attrs(slot),
            )

    a_mask = _swz(lane_mod_16)
    A_NDW = 8 if is_f8_a else 4  # dwords of one 16x128-K A fragment per lane
    a_frags = [
        [fx.make_rmem_tensor(A_NDW, Int32) for _ in range_constexpr(kHalves)]
        for _ in range_constexpr(kMChunks)
    ]

    def read_a(kt):
        slot = kt % aStages
        for k in range_constexpr(kHalves):
            col0 = lane_div_16 * fx.Int32(16) + fx.Int32(k * (128 if is_f8_a else 64))
            for i in range_constexpr(kMChunks):
                row_off = fx.Int32(slot * slot_bytes) + (
                    lane_mod_16 + fx.Int32(i * 16)
                ) * fx.Int32(KH_TILE_A)
                lo = Vec(
                    llvm.LoadOp(
                        Vec.make_type(4, fx.Int32),
                        _lds_ptr3(lds_base_i32, row_off + (col0 ^ a_mask)),
                        alignment=16,
                        **_scope_attrs(slot),
                    ).result
                )
                if const_expr(not is_f8_a):
                    a_frags[i][k].store(lo)
                else:
                    hi = Vec(
                        llvm.LoadOp(
                            Vec.make_type(4, fx.Int32),
                            _lds_ptr3(
                                lds_base_i32, row_off + ((col0 + fx.Int32(64)) ^ a_mask)
                            ),
                            alignment=16,
                            **_scope_attrs(slot),
                        ).result
                    )
                    a_frags[i][k].store(
                        Vec.from_elements(
                            [lo[j] for j in range_constexpr(4)]
                            + [hi[j] for j in range_constexpr(4)],
                            fx.Int32,
                        )
                    )

    sc_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
    asc_per_mb = fx.Int32(kScaleSubBlocks) * kAS_per_chunk_dw * 4
    asc_num = fx.Int64(i32_max_m_blocks) * fx.Int64(asc_per_mb)
    scale_chunk0 = a_row // 32
    ascale_views = []
    for sub in range_constexpr(kScaleSubBlocks):
        base_dw = (scale_chunk0 + fx.Int32(sub)) * kAS_per_chunk_dw
        ascale_views.append(
            scale_view(
                arg_ascale,
                base_dw,
                K_SCALE_CHUNKS_MAX,
                k0_stride_dw=64,
                num_records_bytes=asc_num - fx.Int64(base_dw) * 4,
            )
        )
    sc_frag_tmpl = ascale_views[0][0, 0, 0, None]

    # B: the per-lane offset in 16-byte units is base + lane (lane_div_16*16 + lane_mod_16).
    bq_buffer = ptr_buf_tensor(arg_bq, fx.Int32, unit_elems=4)
    bq_base16 = [
        rocdl.readfirstlane(
            T.i32,
            ((e * N_OUT_rt + n_block_idx * BN + wave_c * (BN // 4) + j * 16) * KH4)
            // fx.Int32(4),
        )
        for j in range_constexpr(numAccN)
    ]
    mni_base = n_block_idx * (BN // 16 // 2) + wave_c * (BN // 64 // 2)
    bscale_views = [
        scale_view(
            arg_bscale,
            e * kbs_per_expert_dw + (mni_base + mw) * kBS_stride_n0_dw,
            K_SCALE_CHUNKS_MAX,
            k0_stride_dw=kBS_stride_k0_dw,
        )
        for mw in range_constexpr(nPairs)
    ]
    frag_tmpl = fx.make_rmem_tensor(4, Int32)
    st_bq = [
        [
            [fx.make_fragment_like(frag_tmpl) for _ in range_constexpr(kHalves)]
            for _ in range_constexpr(numAccN)
        ]
        for _ in range_constexpr(b_stages)
    ]
    st_bs = [
        [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(nPairs)]
        for _ in range_constexpr(b_stages)
    ]
    st_sa = [
        [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(kScaleSubBlocks)]
        for _ in range_constexpr(b_stages)
    ]

    def issue_b(kt):
        s = kt % b_stages
        for j in range_constexpr(numAccN):
            for half in range_constexpr(kHalves):
                st_bq[s][j][half].store(
                    Vec(
                        buf_copy_load(
                            bq_buffer,
                            bq_base16[j]
                            + lane
                            + fx.Int32(kt * kHalves * 64 + half * 64),
                            fx.Int32,
                            unit_elems=4,
                            cache_modifier=0,
                        )
                    )
                )
        for mw in range_constexpr(nPairs):
            fx.copy(
                sc_copy_atom,
                bscale_views[mw][lane_div_16, lane_mod_16, kt, None],
                st_bs[s][mw],
            )
        for sub in range_constexpr(kScaleSubBlocks):
            fx.copy(
                sc_copy_atom,
                ascale_views[sub][lane_div_16, lane_mod_16, kt, None],
                st_sa[s][sub],
            )

    zero4 = fx.full(4, 0.0, Float32)
    c_frags = [
        [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(numAccN)]
        for _ in range_constexpr(kMChunks)
    ]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            c_frags[i][J].store(zero4)

    def emit_a(kt):
        if const_expr(kt < K_TILES):
            issue_a(kt)

    def emit_b(kt):
        if const_expr(kt < K_TILES):
            issue_b(kt)

    for kt in range_constexpr(A_AHEAD):
        emit_a(kt)
    for kt in range_constexpr(b_stages - 1):
        emit_b(kt)
    for kt in range_constexpr(K_TILES):
        # A scoped volatile probe of slot kt makes LLVM wait exactly for this
        # wave's DMA into that slot (the compiler reorders the B loads, so a
        # hand-counted vmcnt is not reliable). lgkmcnt(0) also retires every
        # read of the slot refilled below; the barrier publishes A(kt).
        llvm.LoadOp(
            T.i32,
            _lds_ptr3(lds_base_i32, fx.Int32((kt % aStages) * slot_bytes)),
            alignment=4,
            volatile_=True,
            **_scope_attrs(kt % aStages),
        )
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)
        emit_a(kt + A_AHEAD)
        emit_b(kt + b_stages - 1)
        rocdl.sched_barrier(0)
        read_a(kt)
        s = kt % b_stages
        sa = [Vec(st_sa[s][sub].load())[0] for sub in range_constexpr(kScaleSubBlocks)]
        sbw = [Vec(st_bs[s][mni].load())[0] for mni in range_constexpr(nPairs)]
        rocdl.s_setprio(1)
        order = [(J, sub) for J in range(numAccN) for sub in range(kScaleSubBlocks)]
        for oi in range_constexpr(len(order)):
            J, sub = order[oi]
            mma_one_j(
                J,
                J % 2,
                sa[sub],
                sbw[J // 2],
                st_bq[s],
                a_frags,
                c_frags,
                mma_atoms,
                i0=2 * sub,
                k_halves=kHalves,
            )
        rocdl.s_setprio(0)
        rocdl.sched_barrier(0)
    # The epilogue reuses the A ring as its accumulator slab.
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    rocdl.s_barrier()
    accm_vecs = [
        [c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)
    ]
    return accm_vecs, m_row, n_block_idx, N_OUT_rt


@flyc.jit
def gemm2_compute_pipe_fp8_mfma(
    lds_base_i32,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_aq,
    i32_max_m_blocks,
    bx_i32,
    lane,
    wave,
    i32_inter,
    i32_hidden,
    *,
    BM,
    BN=256,
    BK=256,
    INTER_MAX,
    aStages,
    explicit_a_row=None,
    eids_stride=1,
    NW=4,
    a_dtype="fp8",
    b_stages=3,
):
    """``gemm2_compute_pipe`` for CDNA3 (gfx942): same arguments, buffers and result.

    gfx942 has neither the scaled MFMA nor a 16-byte LDS DMA. Each 1x32 MX block
    runs one fp8 MFMA 16x16x32 (W nibbles decoded to E4M3FNUZ bytes) and the
    E8M0 scales of A and W multiply that block's result. A tiles go through
    VGPRs into the LDS ring: loaded ``aStages - 1`` K steps ahead and written at
    the end of the step, into the slot every wave finished reading at the last
    barrier. W and all scales keep the CDNA4 layouts; a lane reads its 8 K values
    of block t from the bytes the scaled MFMA gives to lane group t.
    """
    assert a_dtype == "fp8" and BK == 256 and BM >= 32 and NW in (4, 8)
    assert aStages >= 2 and b_stages >= 2
    A_AHEAD = aStages - 1
    NBLK = BK // 32  # MX blocks (= MFMA K steps) per K tile
    wave_c = wave % fx.Int32(4) if NW == 8 else wave
    rows_per_call = 4  # 64 lanes x 16 B over 256-byte rows
    A_NW = min(NW, BM // rows_per_call)
    wave_a = wave % fx.Int32(A_NW) if A_NW < NW else wave
    rows_per_wave = BM // A_NW
    assert rows_per_wave % rows_per_call == 0
    n_row_groups = rows_per_wave // rows_per_call
    kMChunks = BM // 16
    numAccN = (BN // 4) // 16
    nPairs = max(1, numAccN // 2)
    kScaleSubBlocks = kMChunks // 2
    slot_bytes = BM * BK
    K_TILES = INTER_MAX // BK
    K_rt = fx.Int32(i32_inter)
    kc_rt = K_rt // 256
    kAS_per_chunk_dw = kc_rt * 64
    kBS_stride_n0_dw = kc_rt * 64
    N_OUT_rt = fx.Int32(i32_hidden)
    kbs_per_expert_dw = (N_OUT_rt // 32) * kBS_stride_n0_dw
    num_n_blocks = N_OUT_rt // fx.Int32(BN)
    KH4 = K_rt // 8
    K_SCALE_CHUNKS_MAX = INTER_MAX // 256

    m_block_idx = bx_i32 // num_n_blocks
    n_block_idx = bx_i32 - m_block_idx * num_n_blocks
    eids_ptr = global_typed_ptr(arg_eids, T.i32)
    e_idx = m_block_idx if eids_stride == 1 else m_block_idx * fx.Int32(eids_stride)
    e = rocdl.readfirstlane(T.i32, eids_ptr[e_idx])
    m_row = m_block_idx * BM
    a_row = m_row if explicit_a_row is None else fx.Int32(explicit_a_row)
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16

    _dom = '#llvm.alias_scope_domain<id = distinct[0]<>, description = "gmm2_lds">'
    _sc = _ir.ArrayAttr(
        _ir.Attribute.parse(
            "["
            + ", ".join(
                f"#llvm.alias_scope<id = distinct[{i + 1}]<>, domain = {_dom}>"
                for i in range(aStages)
            )
            + "]"
        )
    )
    _scopes = [_sc[i] for i in range(aStages)]

    def _scope_attrs(idx):
        return {
            "alias_scopes": _ir.ArrayAttr.get([_scopes[idx]]),
            "noalias_scopes": _ir.ArrayAttr.get(
                [_scopes[j] for j in range(aStages) if j != idx]
            ),
        }

    # A: lane (row = lane // 16, 16-byte column = lane % 16) of each 4-row group.
    a_tile_base = fx.Int64(arg_aq) + fx.Int64(a_row) * fx.Int64(K_rt)
    a_ptr_ty = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16)
    a_voff = []
    for g in range_constexpr(n_row_groups):
        tile_row = (
            wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call) + lane_div_16
        )
        a_voff.append(
            ((lane_mod_16 * fx.Int32(16)) ^ lds_swizzle_mask_f8(tile_row, BK))
            + tile_row * K_rt
        )

    def a_load(kt):
        return [
            fx.Vector(
                fx.ptr_load(
                    fx.inttoptr(
                        a_ptr_ty, a_tile_base + fx.Int64(a_voff[g] + fx.Int32(kt * BK))
                    ),
                    result_type=fx.Vector.make_type(4, fx.Int32),
                )
            )
            for g in range_constexpr(n_row_groups)
        ]

    def a_store(kt, staged):
        slot = kt % aStages
        for g in range_constexpr(n_row_groups):
            lds_off = fx.Int32(slot * slot_bytes) + (
                wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call)
            ) * fx.Int32(BK)
            # Raw llvm store (and load in read_a): fx LDS accesses carry no alias
            # scopes, which keep the A ring slots independent as in
            # gemm2_compute_pipe.
            llvm.StoreOp(
                staged[g].ir_value(),
                _lds_ptr3(lds_base_i32, lds_off + lane * fx.Int32(16)),
                alignment=16,
                **_scope_attrs(slot),
            )

    a_mask = lds_swizzle_mask_f8(lane_mod_16, BK)

    def read_a(kt):
        # a[i][t]: K block t of M16 chunk i; lane (row, g) takes bytes g*8..g*8+7.
        slot = kt % aStages
        a = [[None] * NBLK for _ in range(kMChunks)]
        for t in range_constexpr(NBLK):
            col = (lane_div_16 * fx.Int32(8) + fx.Int32(t * 32)) ^ a_mask
            for i in range_constexpr(1 if _exp_m16() else kMChunks):
                row_off = fx.Int32(slot * slot_bytes) + (
                    lane_mod_16 + fx.Int32(i * 16)
                ) * fx.Int32(BK)
                raw = llvm.LoadOp(
                    T.i64,
                    _lds_ptr3(lds_base_i32, row_off + col),
                    alignment=8,
                    **_scope_attrs(slot),
                ).result
                # The FP4 decode yields even then odd K; give A the same order.
                a[i][t] = _to_k8_order(fx.Int64(raw))
        return a

    sc_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
    asc_per_mb = fx.Int32(kScaleSubBlocks) * kAS_per_chunk_dw * 4
    asc_num = fx.Int64(i32_max_m_blocks) * fx.Int64(asc_per_mb)
    scale_chunk0 = a_row // 32
    ascale_views = []
    for sub in range_constexpr(kScaleSubBlocks):
        base_dw = (scale_chunk0 + fx.Int32(sub)) * kAS_per_chunk_dw
        ascale_views.append(
            scale_view(
                arg_ascale,
                base_dw,
                K_SCALE_CHUNKS_MAX,
                k0_stride_dw=64,
                num_records_bytes=asc_num - fx.Int64(base_dw) * 4,
            )
        )
    sc_frag_tmpl = ascale_views[0][0, 0, 0, None]

    bq_words = ptr_buf_tensor(arg_bq, fx.Int32)
    bq_base16 = [
        rocdl.readfirstlane(
            T.i32,
            ((e * N_OUT_rt + n_block_idx * BN + wave_c * (BN // 4) + j * 16) * KH4)
            // fx.Int32(4),
        )
        for j in range_constexpr(numAccN)
    ]
    mni_base = n_block_idx * (BN // 16 // 2) + wave_c * (BN // 64 // 2)
    bscale_views = [
        scale_view(
            arg_bscale,
            e * kbs_per_expert_dw + (mni_base + mw) * kBS_stride_n0_dw,
            K_SCALE_CHUNKS_MAX,
            k0_stride_dw=kBS_stride_k0_dw,
        )
        for mw in range_constexpr(nPairs)
    ]

    def scale_word(view, k_lane, n_lane, kt):
        frag = fx.make_fragment_like(sc_frag_tmpl)
        fx.copy(sc_copy_atom, view[k_lane, n_lane, kt, None], frag)
        return fx.Int32(Vec(frag.load())[0])

    from .gemm import W16_G2 as _W16
    if const_expr(_W16):
        bq_rsrc = buffer_ops.create_buffer_resource_from_addr(arg_bq)

    def issue_b(kt):
        # bq[J][t]: 8 nibbles of block t (one MX block per lane-group slot, 16 B
        # per column). Scale words are indexed (block % 4, row or column % 16)
        # and hold bytes [block // 4 * 2 + (row or column) // 16 % 2].
        if const_expr(_W16):
            # gemm.W16 layout: a lane's words of four consecutive blocks are adjacent.
            bq = [[None] * NBLK for _ in range(numAccN)]
            for J in range_constexpr(numAccN):
                for qg in range_constexpr(NBLK // 4):
                    w4 = buffer_ops.buffer_load(
                        bq_rsrc,
                        bq_base16[J] * fx.Int32(4)
                        + fx.Int32((kt * (NBLK // 4) + qg) * 256)
                        + lane_mod_16 * fx.Int32(16)
                        + lane_div_16 * fx.Int32(4),
                        vec_width=4,
                        dtype=T.i32,
                    )
                    for i4 in range_constexpr(4):
                        bq[J][qg * 4 + i4] = fx.Int32(Vec(w4)[i4])
        else:
            bq = [
                [
                    bq_words[
                        (bq_base16[J] + fx.Int32((kt * NBLK + t) * 16) + lane_mod_16)
                        * fx.Int32(4)
                        + lane_div_16
                    ]
                    for t in range_constexpr(NBLK)
                ]
                for J in range_constexpr(numAccN)
            ]
        bsc = [
            [
                scale_word(bscale_views[mw], q, lane_mod_16, kt)
                for q in range_constexpr(4)
            ]
            for mw in range_constexpr(nPairs)
        ]
        # asc[sub][q][r]: row g*4 + r of both M16 chunks of the 32-row group.
        asc = [
            [
                [
                    scale_word(
                        ascale_views[sub],
                        q,
                        lane_div_16 * fx.Int32(4) + fx.Int32(r),
                        kt,
                    )
                    for r in range_constexpr(4)
                ]
                for q in range_constexpr(4)
            ]
            for sub in range_constexpr(kScaleSubBlocks)
        ]
        return bq, bsc, asc

    fp8_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))
    zero4 = fx.full(4, 0.0, Float32)

    def fp8_frag(v_i64):
        frag = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.Float8E4M3FNUZ)
        frag.store(Vec.from_elements([v_i64], fx.Int64).bitcast(fx.Float8E4M3FNUZ))
        return frag

    def mfma(a_i64, b_i64):
        out = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
        out.store(zero4)
        fx.gemm(fp8_atom, out, fp8_frag(a_i64), fp8_frag(b_i64), out)
        return fx.memref_load_vec(out)

    acc = [[Vec(zero4) for _ in range(numAccN)] for _ in range(kMChunks)]

    def compute(a, stage):
        bq, bsc, asc = stage
        # One 128-wide K group at a time: issue its MFMAs, then scale and
        # accumulate, so no result is consumed right after it is produced.
        for half in range_constexpr(NBLK // 4):
            prod = {}
            for q in range_constexpr(4):
                for J in range_constexpr(numAccN):
                    w8 = _fp4x8_to_fp8x8(bq[J][half * 4 + q])
                    for i in range_constexpr(1 if _exp_m16() else kMChunks):
                        prod[(q, J, i)] = mfma(a[i][half * 4 + q], w8)
            for q in range_constexpr(4):
                sa = [
                    Vec.from_elements(
                        [
                            _e8m0_byte_to_f32(
                                asc[i // 2][q][r], fx.Int32(half * 2 + i % 2)
                            )
                            for r in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                    for i in range_constexpr(kMChunks)
                ]
                for J in range_constexpr(numAccN):
                    sw = _e8m0_byte_to_f32(bsc[J // 2][q], fx.Int32(half * 2 + J % 2))
                    sw4 = Vec.from_elements([sw] * 4, fx.Float32)
                    for i in range_constexpr(1 if _exp_m16() else kMChunks):
                        acc[i][J] = fx.math.fma(
                            Vec(prod[(q, J, i)]), sa[i] * sw4, Vec(acc[i][J])
                        )

    for kt in range_constexpr(min(A_AHEAD, K_TILES)):
        a_store(kt, a_load(kt))
    stages = {}
    for kt in range_constexpr(min(b_stages - 1, K_TILES)):
        stages[kt] = issue_b(kt)
    for kt in range_constexpr(K_TILES):
        # lgkmcnt(0) retires this wave's LDS writes and its reads of the slot
        # refilled below; the bare s_barrier publishes A(kt) to every wave.
        fx.rocdl.s_waitcnt(lgkmcnt=0)
        rocdl.s_barrier()
        ahead = kt + A_AHEAD
        if const_expr(ahead < K_TILES):
            staged = a_load(ahead)
        if const_expr(kt + b_stages - 1 < K_TILES):
            stages[kt + b_stages - 1] = issue_b(kt + b_stages - 1)
        compute(read_a(kt), stages.pop(kt))
        if const_expr(ahead < K_TILES):
            a_store(ahead, staged)
    # The epilogue reuses the A ring as its accumulator slab.
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    rocdl.s_barrier()
    accm_vecs = [
        [acc[i][J].ir_value() for J in range(numAccN)] for i in range(kMChunks)
    ]
    return accm_vecs, m_row, n_block_idx, N_OUT_rt


_GEMM2_ALONE = {}


def get_gemm2_alone(
    inter: int, hidden: int, experts: int, *, block_n: int = 128, waves: int = 8
):
    """The GEMM2 core outside stage 2, one GPU, for tests and benchmarks.

    ``launch(h1, h1_scale, w2, w2_scale, tile_expert, out, m_blocks, stream)``
    takes ``h1`` [rows, inter] FP8 with its E8M0 scales in the layout GEMM1
    writes, weights from ``MegaMoEInternode.prepare_weights`` and one expert id
    per 32-row m-block, and writes the f32 accumulators to ``out``
    [m_blocks * 32, hidden]. Stage 2 instead weights, casts and pushes them.
    """
    from .common import target_has_scaled_mfma

    key = (int(inter), int(hidden), int(experts), int(block_n), int(waves))
    if key in _GEMM2_ALONE:
        return _GEMM2_ALONE[key]
    BM, BN, a_stages, b_stages = 32, int(block_n), 3, 4
    core = (
        gemm2_compute_pipe if target_has_scaled_mfma() else gemm2_compute_pipe_fp8_mfma
    )
    NW = int(waves)
    if NW not in (4, 8):
        raise ValueError("waves must be 4 or 8")
    n_blocks = hidden // BN
    # As in stage2, an 8-wave CTA runs an n_block pair over one shared A tile.
    units = n_blocks // (NW // 4)
    if n_blocks % (NW // 4):
        raise ValueError("8-wave CTAs need an even hidden / block_n")

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, a_stages * BM * 256, 16]

    @flyc.kernel(
        name=f"megamoe_gemm2_alone_k{inter}_n{hidden}_e{experts}_bn{BN}_w{NW}" + ("_w16" if _w16() else "") + ("_xm16" if _exp_m16() else ""),
        known_block_size=[64 * NW, 1, 1],
    )
    def gemm2_kernel(
        h1: fx.Int64,
        h1_scale: fx.Int64,
        w2: fx.Int64,
        w2_scale: fx.Int64,
        tile_expert: fx.Int64,
        out: fx.Int64,
        m_blocks: fx.Int32,
    ):
        lds_raw = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx = fx.Int32(fx.thread_idx.x)
        lane = tx & fx.Int32(63)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tx // fx.Int32(64)))
        bx = fx.Int32(fx.block_idx.x)
        unit_bx = bx
        if const_expr(NW == 8):
            unit_bx = (
                (bx // fx.Int32(units)) * fx.Int32(n_blocks)
                + (bx % fx.Int32(units)) * fx.Int32(2)
                + wave // fx.Int32(4)
            )
        accm, m_row, n_block_idx, _ = core(
            fx.Int32(fx.ptrtoint(lds_raw)),
            h1_scale,
            w2,
            w2_scale,
            tile_expert,
            h1,
            m_blocks,
            unit_bx,
            lane,
            wave,
            fx.Int32(inter),
            fx.Int32(hidden),
            BM=BM,
            BN=BN,
            INTER_MAX=inter,
            aStages=a_stages,
            NW=NW,
            a_dtype="fp8",
            b_stages=b_stages,
        )
        out_f32 = ptr_buf_tensor(out, fx.Float32)
        col0 = (
            n_block_idx * fx.Int32(BN)
            + (wave % fx.Int32(4)) * fx.Int32(BN // 4)
            + lane % 16
        )
        for i in range_constexpr(BM // 16):
            for J in range_constexpr(BN // 64):
                vec = Vec(accm[i][J])
                for r in range_constexpr(4):
                    row = m_row + fx.Int32(i * 16 + r) + (lane // 16) * fx.Int32(4)
                    out_f32[row * fx.Int32(hidden) + col0 + fx.Int32(J * 16)] = vec[r]

    @flyc.jit
    def launch(
        h1: fx.Int64,
        h1_scale: fx.Int64,
        w2: fx.Int64,
        w2_scale: fx.Int64,
        tile_expert: fx.Int64,
        out: fx.Int64,
        m_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gemm2_kernel(h1, h1_scale, w2, w2_scale, tile_expert, out, m_blocks).launch(
            grid=(fx.Int64(m_blocks) * fx.Int64(units), 1, 1),
            block=(64 * NW, 1, 1),
            stream=stream,
        )

    _GEMM2_ALONE[key] = launch
    return launch


def _w16():
    from .gemm import W16_G2

    return W16_G2


def _exp_m16():
    from .gemm import EXP_M16

    return EXP_M16
