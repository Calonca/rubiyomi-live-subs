// ============================================================================
// Portable WebGPU WGSL 1.0 Common Compute Shaders (Optimized)
// - Strictly core WGSL 1.0 (NO subgroups, NO shader-f16 required!)
// - Every workgroup <= 256 threads, shared memory <= 16 KiB, <= 8 storage bufs
// - Supports BOTH Q4F (144 B / 256 weights, linear WGSL nibble order) and
//   Q8F (272 B / 256 weights, exact q3af_block_q8f layout)
// - Outer-product FMA tiled GEMM (BM=64xBN=64xBK=16, 8 KiB LDS, 0 bank conflicts)
//   + compact BM=32xBN=64xBK=16 (6 KiB LDS) for short windows & spec verify
// - Hardware unpack4x8unorm / unpack4x8snorm (core WGSL 1.0)
// - GPU-resident multi-step AR argmax chaining (eliminates per-token mapAsync IPC!)
// - The Q4F and Q8F formats and matrix products come from the Qwen engine (MIT):
//   https://github.com/Calonca/local-llms-rdna-3.5/tree/main/qwen-35b-a3b/kernels
// ============================================================================

struct CommonUniforms {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    f0: f32,
    f1: f32,
};

@group(0) @binding(0) var<uniform> u: CommonUniforms;

// Matmul bindings (1..4)
@group(0) @binding(1) var<storage, read>       mm_W: array<u32>;
@group(0) @binding(2) var<storage, read>       mm_X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> mm_Y: array<f32>;
@group(0) @binding(4) var<storage, read>       mm_bias: array<f32>;

// General FP32 elementwise / norm / argmax bindings (5..11)
@group(0) @binding(5)  var<storage, read>       buf_in0: array<f32>;
@group(0) @binding(6)  var<storage, read>       buf_in1: array<f32>;
@group(0) @binding(8)  var<storage, read_write> buf_out: array<f32>;
@group(0) @binding(9)  var<storage, read_write> buf_out_u32: array<u32>;
@group(0) @binding(10) var<storage, read_write> buf_tok_ids: array<u32>;
@group(0) @binding(11) var<storage, read_write> buf_tok_pos: array<u32>;
@group(0) @binding(12) var<storage, read>       buf_in0_v4: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read_write> buf_out_v4: array<vec4<f32>>;

// Reduction scratch (reused per entry point, max 3 KiB)
var<workgroup> smem_red: array<f32, 256>;
var<workgroup> smem_red2: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

// Outer-product GEMM shared memory: sX (4 KiB) + sW (4 KiB) = 8 KiB <= 16 KiB!
var<workgroup> sX: array<f32, 1024>;   // [BK=16][BM=64] (or [16][32] for m32)
var<workgroup> sW: array<f32, 1024>;   // [BK=16][BN=64]

// ---------------- Core Helpers ----------------

fn emit_mm_y(off: u32, v: f32, mode: u32) {
    if (mode == 0u) {
        mm_Y[off] = v;
    } else if (mode == 1u) {
        mm_Y[off] += v;
    } else if (mode == 4u) {
        mm_Y[off] += 0.5 * v;
    }
}

// ============================================================================
// 1. MATMUL Q8F GEMV (M == 1): 8 rows/WG x 32 lanes/row, WG = 256
//    Uniforms: p0=N, p1=K, p2=M(1), p3=mode, p4=y_stride, p5=has_bias
//    Grid: (ceil(N / 8), 1, 1)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn matmul_q8f_gemv(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let r_loc = lid >> 5u;
    let lane = lid & 31u;
    let row = wg_id.x * 8u + r_loc;
    let N = u.p0;
    let nb = u.p1 >> 8u;

    var acc: f32 = 0.0;
    if (row < N) {
        let row_base = row * nb * 68u;
        let sb0 = lane >> 3u;
        let sb1 = sb0 + 4u;
        let d0_w = sb0 >> 1u;
        let d0_hi = (sb0 & 1u) != 0u;
        let d1_w = sb1 >> 1u;
        let d1_hi = (sb1 & 1u) != 0u;

        for (var bi: u32 = 0u; bi < nb; bi++) {
            let blk = row_base + bi * 68u;
            let dp0 = unpack2x16float(mm_W[blk + d0_w]);
            let d0 = select(dp0.x, dp0.y, d0_hi) * 127.0;
            let dp1 = unpack2x16float(mm_W[blk + d1_w]);
            let d1 = select(dp1.x, dp1.y, d1_hi) * 127.0;
            let q_lo = mm_W[blk + 4u + lane];
            let q_hi = mm_W[blk + 36u + lane];
            let xb = bi * 64u;
            acc += d0 * dot(unpack4x8snorm(q_lo), mm_X[xb + lane])
                 + d1 * dot(unpack4x8snorm(q_hi), mm_X[xb + 32u + lane]);
        }
    }

    smem_red[lid] = acc;
    workgroupBarrier();
    if (lane < 16u) { smem_red[lid] += smem_red[lid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { smem_red[lid] += smem_red[lid + 8u];  }
    workgroupBarrier();
    if (lane < 4u)  { smem_red[lid] += smem_red[lid + 4u];  }
    workgroupBarrier();
    if (lane < 2u)  { smem_red[lid] += smem_red[lid + 2u];  }
    workgroupBarrier();

    if (lane == 0u && row < N) {
        var v = smem_red[lid] + smem_red[lid + 1u];
        if (u.p5 != 0u) { v += mm_bias[row]; }
        emit_mm_y(row, v, u.p3);
    }
}

// ============================================================================
// 2. MATMUL Q4F GEMV (M == 1): 8 rows/WG x 32 lanes/row, WG = 256
//    Linear WGSL nibble order + hardware unpack4x8unorm (core WGSL 1.0!)
//    Uniforms: p0=N, p1=K, p2=M(1), p3=mode, p4=y_stride, p5=has_bias
//    Grid: (ceil(N / 8), 1, 1)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn matmul_q4f_gemv(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let r_loc = lid >> 5u;
    let lane = lid & 31u;
    let row = wg_id.x * 8u + r_loc;
    let N = u.p0;
    let nb = u.p1 >> 8u;

    var acc: f32 = 0.0;
    if (row < N) {
        let row_base = row * nb * 36u;
        let sb = lane >> 3u;
        let dw_idx = sb >> 1u;
        let is_hi = (sb & 1u) != 0u;

        for (var bi: u32 = 0u; bi < nb; bi++) {
            let blk = row_base + bi * 36u;
            let dp = unpack2x16float(mm_W[blk + dw_idx]);
            let d255 = select(dp.x, dp.y, is_hi) * 255.0;
            let mp = unpack2x16float(mm_W[blk + 2u + dw_idx]);
            let mv = select(mp.x, mp.y, is_hi);
            let uw = mm_W[blk + 4u + lane];

            let ev = unpack4x8unorm(uw & 0x0F0F0F0Fu);
            let od = unpack4x8unorm((uw >> 4u) & 0x0F0F0F0Fu);

            let xb = bi * 64u + lane * 2u;
            let x_lo = mm_X[xb];
            let x_hi = mm_X[xb + 1u];
            let x_ev = vec4<f32>(x_lo.x, x_lo.z, x_hi.x, x_hi.z);
            let x_od = vec4<f32>(x_lo.y, x_lo.w, x_hi.y, x_hi.w);
            let sx = x_lo + x_hi;
            acc += d255 * (dot(ev, x_ev) + dot(od, x_od))
                 + mv * (sx.x + sx.y + sx.z + sx.w);
        }
    }

    smem_red[lid] = acc;
    workgroupBarrier();
    if (lane < 16u) { smem_red[lid] += smem_red[lid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { smem_red[lid] += smem_red[lid + 8u];  }
    workgroupBarrier();
    if (lane < 4u)  { smem_red[lid] += smem_red[lid + 4u];  }
    workgroupBarrier();
    if (lane < 2u)  { smem_red[lid] += smem_red[lid + 2u];  }
    workgroupBarrier();

    if (lane == 0u && row < N) {
        var v = smem_red[lid] + smem_red[lid + 1u];
        if (u.p5 != 0u) { v += mm_bias[row]; }
        emit_mm_y(row, v, u.p3);
    }
}

// ============================================================================
// 3. MATMUL Q8F OUTER-PRODUCT GEMM (BM=64, BN=64, BK=16, WG=128, 8 KiB LDS)
//    8 M-threads x 16 N-threads, 8x4 = 32 FMA accs/thread, ZERO bank conflicts!
//    Grid: (ceil(N / 64), ceil(M / 64), 1)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn matmul_q8f_gemm(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let N = u.p0;
    let K = u.p1;
    let M = u.p2;
    let mode = u.p3;
    let y_stride = u.p4;
    let has_bias = u.p5;

    let n0 = wg_id.x * 64u;
    let m0 = wg_id.y * 64u;
    if (n0 >= N || m0 >= M) { return; }

    let nb = K >> 8u;
    let K4 = K >> 2u;

    let tm = lid >> 4u;    // 0..7 -> 8 M-rows: tm + {0,8,16,24,32,40,48,56}
    let tn = lid & 15u;    // 0..15 -> 4 N-cols: tn + {0,16,32,48}

    let r32 = lid >> 2u;   // 0..31
    let c4  = lid & 3u;    // 0..3 (4 vec4 = 16 floats)

    var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
    var a4 = vec4<f32>(0.0); var a5 = vec4<f32>(0.0);
    var a6 = vec4<f32>(0.0); var a7 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < K; k0 += 16u) {
        let k4_base = k0 >> 2u;
        let k_s = c4 * 4u;

        // Coalesced load X[64 x 16] -> transposed sX[k * 64 + m] (0 bank conflicts)
        let mg0 = m0 + r32;
        var xv0 = vec4<f32>(0.0);
        if (mg0 < M) { xv0 = mm_X[mg0 * K4 + k4_base + c4]; }
        sX[(k_s + 0u) * 64u + r32] = xv0.x;
        sX[(k_s + 1u) * 64u + r32] = xv0.y;
        sX[(k_s + 2u) * 64u + r32] = xv0.z;
        sX[(k_s + 3u) * 64u + r32] = xv0.w;

        let mg1 = m0 + r32 + 32u;
        var xv1 = vec4<f32>(0.0);
        if (mg1 < M) { xv1 = mm_X[mg1 * K4 + k4_base + c4]; }
        sX[(k_s + 0u) * 64u + r32 + 32u] = xv1.x;
        sX[(k_s + 1u) * 64u + r32 + 32u] = xv1.y;
        sX[(k_s + 2u) * 64u + r32 + 32u] = xv1.z;
        sX[(k_s + 3u) * 64u + r32 + 32u] = xv1.w;

        // Coalesced load & dequant W[64 x 16] -> transposed sW[k * 64 + n]
        let bi = k0 >> 8u;
        let sb = (k0 >> 5u) & 7u;
        let half_sb = (k0 >> 4u) & 1u;
        let dw_idx = sb >> 1u;
        let is_hi = (sb & 1u) != 0u;
        let q_off = 4u + sb * 8u + half_sb * 4u + c4;

        let ng0 = n0 + r32;
        var wv0 = vec4<f32>(0.0);
        if (ng0 < N) {
            let blk = (ng0 * nb + bi) * 68u;
            let dp = unpack2x16float(mm_W[blk + dw_idx]);
            let d127 = select(dp.x, dp.y, is_hi) * 127.0;
            wv0 = unpack4x8snorm(mm_W[blk + q_off]) * d127;
        }
        sW[(k_s + 0u) * 64u + r32] = wv0.x;
        sW[(k_s + 1u) * 64u + r32] = wv0.y;
        sW[(k_s + 2u) * 64u + r32] = wv0.z;
        sW[(k_s + 3u) * 64u + r32] = wv0.w;

        let ng1 = n0 + r32 + 32u;
        var wv1 = vec4<f32>(0.0);
        if (ng1 < N) {
            let blk = (ng1 * nb + bi) * 68u;
            let dp = unpack2x16float(mm_W[blk + dw_idx]);
            let d127 = select(dp.x, dp.y, is_hi) * 127.0;
            wv1 = unpack4x8snorm(mm_W[blk + q_off]) * d127;
        }
        sW[(k_s + 0u) * 64u + r32 + 32u] = wv1.x;
        sW[(k_s + 1u) * 64u + r32 + 32u] = wv1.y;
        sW[(k_s + 2u) * 64u + r32 + 32u] = wv1.z;
        sW[(k_s + 3u) * 64u + r32 + 32u] = wv1.w;

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k++) {
            let kb = k * 64u;
            let wv = vec4<f32>(
                sW[kb + tn],
                sW[kb + tn + 16u],
                sW[kb + tn + 32u],
                sW[kb + tn + 48u]
            );
            a0 = fma(vec4<f32>(sX[kb + tm +  0u]), wv, a0);
            a1 = fma(vec4<f32>(sX[kb + tm +  8u]), wv, a1);
            a2 = fma(vec4<f32>(sX[kb + tm + 16u]), wv, a2);
            a3 = fma(vec4<f32>(sX[kb + tm + 24u]), wv, a3);
            a4 = fma(vec4<f32>(sX[kb + tm + 32u]), wv, a4);
            a5 = fma(vec4<f32>(sX[kb + tm + 40u]), wv, a5);
            a6 = fma(vec4<f32>(sX[kb + tm + 48u]), wv, a6);
            a7 = fma(vec4<f32>(sX[kb + tm + 56u]), wv, a7);
        }

        workgroupBarrier();
    }

    let c0 = n0 + tn;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
    if (has_bias != 0u) {
        if (c0 < N) { b0 = mm_bias[c0]; }
        if (c1 < N) { b1 = mm_bias[c1]; }
        if (c2 < N) { b2 = mm_bias[c2]; }
        if (c3 < N) { b3 = mm_bias[c3]; }
    }
    let bv = vec4<f32>(b0, b1, b2, b3);
    let accs = array<vec4<f32>, 8>(
        a0 + bv, a1 + bv, a2 + bv, a3 + bv,
        a4 + bv, a5 + bv, a6 + bv, a7 + bv
    );
    for (var i: u32 = 0u; i < 8u; i++) {
        let mr = m0 + tm + i * 8u;
        if (mr < M) {
            let base = mr * y_stride;
            let v = accs[i];
            if (c0 < N) { emit_mm_y(base + c0, v.x, mode); }
            if (c1 < N) { emit_mm_y(base + c1, v.y, mode); }
            if (c2 < N) { emit_mm_y(base + c2, v.z, mode); }
            if (c3 < N) { emit_mm_y(base + c3, v.w, mode); }
        }
    }
}

// ============================================================================
// 4. MATMUL Q4F OUTER-PRODUCT GEMM (BM=64, BN=64, BK=16, WG=128, 8 KiB LDS)
//    1 u32 Q4F word load/thread via unpack4x8unorm + 8x4 = 32 independent FMAs!
//    Grid: (ceil(N / 64), ceil(M / 64), 1)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn matmul_q4f_gemm(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let N = u.p0;
    let K = u.p1;
    let M = u.p2;
    let mode = u.p3;
    let y_stride = u.p4;
    let has_bias = u.p5;

    let n0 = wg_id.x * 64u;
    let m0 = wg_id.y * 64u;
    if (n0 >= N || m0 >= M) { return; }

    let nb = K >> 8u;
    let K4 = K >> 2u;

    let tm = lid >> 4u;    // 0..7
    let tn = lid & 15u;    // 0..15

    let r32 = lid >> 2u;   // 0..31
    let c4  = lid & 3u;    // 0..3
    let wr  = lid >> 1u;   // 0..63 (1 u32 word per thread for 64 rows x 2 words!)
    let wc  = lid & 1u;    // 0..1

    var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
    var a4 = vec4<f32>(0.0); var a5 = vec4<f32>(0.0);
    var a6 = vec4<f32>(0.0); var a7 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < K; k0 += 16u) {
        let k4_base = k0 >> 2u;
        let k_s = c4 * 4u;

        let mg0 = m0 + r32;
        var xv0 = vec4<f32>(0.0);
        if (mg0 < M) { xv0 = mm_X[mg0 * K4 + k4_base + c4]; }
        sX[(k_s + 0u) * 64u + r32] = xv0.x;
        sX[(k_s + 1u) * 64u + r32] = xv0.y;
        sX[(k_s + 2u) * 64u + r32] = xv0.z;
        sX[(k_s + 3u) * 64u + r32] = xv0.w;

        let mg1 = m0 + r32 + 32u;
        var xv1 = vec4<f32>(0.0);
        if (mg1 < M) { xv1 = mm_X[mg1 * K4 + k4_base + c4]; }
        sX[(k_s + 0u) * 64u + r32 + 32u] = xv1.x;
        sX[(k_s + 1u) * 64u + r32 + 32u] = xv1.y;
        sX[(k_s + 2u) * 64u + r32 + 32u] = xv1.z;
        sX[(k_s + 3u) * 64u + r32 + 32u] = xv1.w;

        // 1 u32 Q4F word per thread -> 8 linear weights via unpack4x8unorm!
        let bi = k0 >> 8u;
        let sb = (k0 >> 6u) & 3u;
        let q16 = (k0 >> 4u) & 3u;
        let dw_idx = sb >> 1u;
        let is_hi = (sb & 1u) != 0u;
        let ng = n0 + wr;

        var ev = vec4<f32>(0.0);
        var od = vec4<f32>(0.0);
        if (ng < N) {
            let blk = (ng * nb + bi) * 36u;
            let dp = unpack2x16float(mm_W[blk + dw_idx]);
            let d255 = select(dp.x, dp.y, is_hi) * 255.0;
            let mp = unpack2x16float(mm_W[blk + 2u + dw_idx]);
            let mv = select(mp.x, mp.y, is_hi);
            let uw = mm_W[blk + 4u + sb * 8u + q16 * 2u + wc];
            ev = unpack4x8unorm(uw & 0x0F0F0F0Fu) * d255 + vec4<f32>(mv);
            od = unpack4x8unorm((uw >> 4u) & 0x0F0F0F0Fu) * d255 + vec4<f32>(mv);
        }
        let kw = wc * 8u;
        sW[(kw + 0u) * 64u + wr] = ev.x;
        sW[(kw + 1u) * 64u + wr] = od.x;
        sW[(kw + 2u) * 64u + wr] = ev.y;
        sW[(kw + 3u) * 64u + wr] = od.y;
        sW[(kw + 4u) * 64u + wr] = ev.z;
        sW[(kw + 5u) * 64u + wr] = od.z;
        sW[(kw + 6u) * 64u + wr] = ev.w;
        sW[(kw + 7u) * 64u + wr] = od.w;

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k++) {
            let kb = k * 64u;
            let wv = vec4<f32>(
                sW[kb + tn],
                sW[kb + tn + 16u],
                sW[kb + tn + 32u],
                sW[kb + tn + 48u]
            );
            a0 = fma(vec4<f32>(sX[kb + tm +  0u]), wv, a0);
            a1 = fma(vec4<f32>(sX[kb + tm +  8u]), wv, a1);
            a2 = fma(vec4<f32>(sX[kb + tm + 16u]), wv, a2);
            a3 = fma(vec4<f32>(sX[kb + tm + 24u]), wv, a3);
            a4 = fma(vec4<f32>(sX[kb + tm + 32u]), wv, a4);
            a5 = fma(vec4<f32>(sX[kb + tm + 40u]), wv, a5);
            a6 = fma(vec4<f32>(sX[kb + tm + 48u]), wv, a6);
            a7 = fma(vec4<f32>(sX[kb + tm + 56u]), wv, a7);
        }

        workgroupBarrier();
    }

    let c0 = n0 + tn;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
    if (has_bias != 0u) {
        if (c0 < N) { b0 = mm_bias[c0]; }
        if (c1 < N) { b1 = mm_bias[c1]; }
        if (c2 < N) { b2 = mm_bias[c2]; }
        if (c3 < N) { b3 = mm_bias[c3]; }
    }
    let bv = vec4<f32>(b0, b1, b2, b3);
    let accs = array<vec4<f32>, 8>(
        a0 + bv, a1 + bv, a2 + bv, a3 + bv,
        a4 + bv, a5 + bv, a6 + bv, a7 + bv
    );
    for (var i: u32 = 0u; i < 8u; i++) {
        let mr = m0 + tm + i * 8u;
        if (mr < M) {
            let base = mr * y_stride;
            let v = accs[i];
            if (c0 < N) { emit_mm_y(base + c0, v.x, mode); }
            if (c1 < N) { emit_mm_y(base + c1, v.y, mode); }
            if (c2 < N) { emit_mm_y(base + c2, v.z, mode); }
            if (c3 < N) { emit_mm_y(base + c3, v.w, mode); }
        }
    }
}

// ============================================================================
// 5. COMPACT GEMM (BM=32, BN=64, BK=16, WG=128, 6 KiB LDS, 16 accs/thread)
//    4 M x 4 N register tile, 100% thread utilization on X & W loads!
//    Wins on all M <= 128 (2s/4s/8s windows & spec verify) AND N <= 1024!
//    Grid: (ceil(N / 64), ceil(M / 32), 1)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn matmul_q8f_gemm_m32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let N = u.p0;
    let K = u.p1;
    let M = u.p2;
    let mode = u.p3;
    let y_stride = u.p4;
    let has_bias = u.p5;

    let n0 = wg_id.x * 64u;
    let m0 = wg_id.y * 32u;
    if (n0 >= N || m0 >= M) { return; }

    let nb = K >> 8u;
    let K4 = K >> 2u;

    let tm = lid >> 4u;    // 0..7 -> 4 M-rows: tm + {0,8,16,24}
    let tn = lid & 15u;    // 0..15 -> 4 N-cols: tn + {0,16,32,48}
    let r32 = lid >> 2u;   // 0..31
    let c4  = lid & 3u;    // 0..3

    var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < K; k0 += 16u) {
        let k4_base = k0 >> 2u;
        let k_s = c4 * 4u;

        // X[32 x 16] -> sX[k * 32 + m] (1 vec4/thread, 100% active)
        let mg = m0 + r32;
        var xv = vec4<f32>(0.0);
        if (mg < M) { xv = mm_X[mg * K4 + k4_base + c4]; }
        sX[(k_s + 0u) * 32u + r32] = xv.x;
        sX[(k_s + 1u) * 32u + r32] = xv.y;
        sX[(k_s + 2u) * 32u + r32] = xv.z;
        sX[(k_s + 3u) * 32u + r32] = xv.w;

        // W[64 x 16] -> sW[k * 64 + n] (2 u32/thread, 100% active)
        let bi = k0 >> 8u;
        let sb = (k0 >> 5u) & 7u;
        let half_sb = (k0 >> 4u) & 1u;
        let dw_idx = sb >> 1u;
        let is_hi = (sb & 1u) != 0u;
        let q_off = 4u + sb * 8u + half_sb * 4u + c4;

        let ng0 = n0 + r32;
        var wv0 = vec4<f32>(0.0);
        if (ng0 < N) {
            let blk = (ng0 * nb + bi) * 68u;
            let dp = unpack2x16float(mm_W[blk + dw_idx]);
            let d127 = select(dp.x, dp.y, is_hi) * 127.0;
            wv0 = unpack4x8snorm(mm_W[blk + q_off]) * d127;
        }
        sW[(k_s + 0u) * 64u + r32] = wv0.x;
        sW[(k_s + 1u) * 64u + r32] = wv0.y;
        sW[(k_s + 2u) * 64u + r32] = wv0.z;
        sW[(k_s + 3u) * 64u + r32] = wv0.w;

        let ng1 = n0 + r32 + 32u;
        var wv1 = vec4<f32>(0.0);
        if (ng1 < N) {
            let blk = (ng1 * nb + bi) * 68u;
            let dp = unpack2x16float(mm_W[blk + dw_idx]);
            let d127 = select(dp.x, dp.y, is_hi) * 127.0;
            wv1 = unpack4x8snorm(mm_W[blk + q_off]) * d127;
        }
        sW[(k_s + 0u) * 64u + r32 + 32u] = wv1.x;
        sW[(k_s + 1u) * 64u + r32 + 32u] = wv1.y;
        sW[(k_s + 2u) * 64u + r32 + 32u] = wv1.z;
        sW[(k_s + 3u) * 64u + r32 + 32u] = wv1.w;

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k++) {
            let kb_x = k * 32u + tm;
            let kb_w = k * 64u + tn;
            let wv = vec4<f32>(
                sW[kb_w],
                sW[kb_w + 16u],
                sW[kb_w + 32u],
                sW[kb_w + 48u]
            );
            a0 = fma(vec4<f32>(sX[kb_x +  0u]), wv, a0);
            a1 = fma(vec4<f32>(sX[kb_x +  8u]), wv, a1);
            a2 = fma(vec4<f32>(sX[kb_x + 16u]), wv, a2);
            a3 = fma(vec4<f32>(sX[kb_x + 24u]), wv, a3);
        }

        workgroupBarrier();
    }

    let c0 = n0 + tn;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
    if (has_bias != 0u) {
        if (c0 < N) { b0 = mm_bias[c0]; }
        if (c1 < N) { b1 = mm_bias[c1]; }
        if (c2 < N) { b2 = mm_bias[c2]; }
        if (c3 < N) { b3 = mm_bias[c3]; }
    }
    let bv = vec4<f32>(b0, b1, b2, b3);
    let accs = array<vec4<f32>, 4>(a0 + bv, a1 + bv, a2 + bv, a3 + bv);
    for (var i: u32 = 0u; i < 4u; i++) {
        let mr = m0 + tm + i * 8u;
        if (mr < M) {
            let base = mr * y_stride;
            let v = accs[i];
            if (c0 < N) { emit_mm_y(base + c0, v.x, mode); }
            if (c1 < N) { emit_mm_y(base + c1, v.y, mode); }
            if (c2 < N) { emit_mm_y(base + c2, v.z, mode); }
            if (c3 < N) { emit_mm_y(base + c3, v.w, mode); }
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn matmul_q4f_gemm_m32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let N = u.p0;
    let K = u.p1;
    let M = u.p2;
    let mode = u.p3;
    let y_stride = u.p4;
    let has_bias = u.p5;

    let n0 = wg_id.x * 64u;
    let m0 = wg_id.y * 32u;
    if (n0 >= N || m0 >= M) { return; }

    let nb = K >> 8u;
    let K4 = K >> 2u;

    let tm = lid >> 4u;    // 0..7 -> 4 M-rows: tm + {0,8,16,24}
    let tn = lid & 15u;    // 0..15 -> 4 N-cols: tn + {0,16,32,48}
    let r32 = lid >> 2u;   // 0..31
    let c4  = lid & 3u;    // 0..3
    let wr  = lid >> 1u;   // 0..63 (1 u32/thread!)
    let wc  = lid & 1u;    // 0..1

    var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < K; k0 += 16u) {
        let k4_base = k0 >> 2u;
        let k_s = c4 * 4u;

        // X[32 x 16] -> sX[k * 32 + m] (1 vec4/thread)
        let mg = m0 + r32;
        var xv = vec4<f32>(0.0);
        if (mg < M) { xv = mm_X[mg * K4 + k4_base + c4]; }
        sX[(k_s + 0u) * 32u + r32] = xv.x;
        sX[(k_s + 1u) * 32u + r32] = xv.y;
        sX[(k_s + 2u) * 32u + r32] = xv.z;
        sX[(k_s + 3u) * 32u + r32] = xv.w;

        // W[64 x 16] -> sW[k * 64 + n] (1 u32/thread)
        let bi = k0 >> 8u;
        let sb = (k0 >> 6u) & 3u;
        let q16 = (k0 >> 4u) & 3u;
        let dw_idx = sb >> 1u;
        let is_hi = (sb & 1u) != 0u;
        let ng = n0 + wr;
        var ev = vec4<f32>(0.0);
        var od = vec4<f32>(0.0);
        if (ng < N) {
            let blk = (ng * nb + bi) * 36u;
            let dp = unpack2x16float(mm_W[blk + dw_idx]);
            let d255 = select(dp.x, dp.y, is_hi) * 255.0;
            let mp = unpack2x16float(mm_W[blk + 2u + dw_idx]);
            let mv = select(mp.x, mp.y, is_hi);
            let uw = mm_W[blk + 4u + sb * 8u + q16 * 2u + wc];
            ev = unpack4x8unorm(uw & 0x0F0F0F0Fu) * d255 + vec4<f32>(mv);
            od = unpack4x8unorm((uw >> 4u) & 0x0F0F0F0Fu) * d255 + vec4<f32>(mv);
        }
        let kw = wc * 8u;
        sW[(kw + 0u) * 64u + wr] = ev.x;
        sW[(kw + 1u) * 64u + wr] = od.x;
        sW[(kw + 2u) * 64u + wr] = ev.y;
        sW[(kw + 3u) * 64u + wr] = od.y;
        sW[(kw + 4u) * 64u + wr] = ev.z;
        sW[(kw + 5u) * 64u + wr] = od.z;
        sW[(kw + 6u) * 64u + wr] = ev.w;
        sW[(kw + 7u) * 64u + wr] = od.w;

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k++) {
            let kb_x = k * 32u + tm;
            let kb_w = k * 64u + tn;
            let wv = vec4<f32>(
                sW[kb_w],
                sW[kb_w + 16u],
                sW[kb_w + 32u],
                sW[kb_w + 48u]
            );
            a0 = fma(vec4<f32>(sX[kb_x +  0u]), wv, a0);
            a1 = fma(vec4<f32>(sX[kb_x +  8u]), wv, a1);
            a2 = fma(vec4<f32>(sX[kb_x + 16u]), wv, a2);
            a3 = fma(vec4<f32>(sX[kb_x + 24u]), wv, a3);
        }

        workgroupBarrier();
    }

    let c0 = n0 + tn;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
    if (has_bias != 0u) {
        if (c0 < N) { b0 = mm_bias[c0]; }
        if (c1 < N) { b1 = mm_bias[c1]; }
        if (c2 < N) { b2 = mm_bias[c2]; }
        if (c3 < N) { b3 = mm_bias[c3]; }
    }
    let bv = vec4<f32>(b0, b1, b2, b3);
    let accs = array<vec4<f32>, 4>(a0 + bv, a1 + bv, a2 + bv, a3 + bv);
    for (var i: u32 = 0u; i < 4u; i++) {
        let mr = m0 + tm + i * 8u;
        if (mr < M) {
            let base = mr * y_stride;
            let v = accs[i];
            if (c0 < N) { emit_mm_y(base + c0, v.x, mode); }
            if (c1 < N) { emit_mm_y(base + c1, v.y, mode); }
            if (c2 < N) { emit_mm_y(base + c2, v.z, mode); }
            if (c3 < N) { emit_mm_y(base + c3, v.w, mode); }
        }
    }
}

// ============================================================================
// 6. RMSNORM: out[b, k] = x[b, k] * inverseSqrt(mean(x^2) + eps) * w[k]
//    Bindings: 0=u, 5=x, 6=w, 8=out
//    Uniforms: p0=K, p1=B, f0=eps
//    Grid: (B, 1, 1), WG: (256, 1, 1)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn rmsnorm(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let out_row = wg_id.x;
    let lid = local_id.x;
    let K = u.p0;
    let B = u.p1;
    let row_off = u.p2;
    let eps = u.f0;
    if (out_row >= B) { return; }

    let in_base = (out_row + row_off) * K;
    let out_base = out_row * K;
    var ss: f32 = 0.0;
    for (var i: u32 = lid; i < K; i += 256u) {
        let v = buf_in0[in_base + i];
        ss += v * v;
    }

    smem_red[lid] = ss;
    workgroupBarrier();
    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (lid < s) { smem_red[lid] += smem_red[lid + s]; }
        workgroupBarrier();
    }

    let inv = inverseSqrt(smem_red[0] / f32(K) + eps);
    for (var i: u32 = lid; i < K; i += 256u) {
        buf_out[out_base + i] = buf_in0[in_base + i] * inv * buf_in1[i];
    }
}

// ============================================================================
// 7. SWIGLU (silu_mul): vec4<f32> vectorized out[b, i] = silu(gate) * up
//    Bindings: 0=u, 12=gu_v4, 13=out_v4
//    Uniforms: p0=H (multiple of 4), p1=B
//    Grid: (ceil((H / 4) / 256), B, 1), WG: (256, 1, 1)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn silu_mul(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let i4 = wg_id.x * 256u + local_id.x;
    let b = wg_id.y;
    let H4 = u.p0 >> 2u;
    let B = u.p1;
    if (i4 >= H4 || b >= B) { return; }

    let g_base = b * (H4 * 2u);
    let gate = buf_in0_v4[g_base + i4];
    let up = buf_in0_v4[g_base + H4 + i4];
    buf_out_v4[b * H4 + i4] = (gate / (vec4<f32>(1.0) + exp(-gate))) * up;
}

// ============================================================================
// 8a. GPU ARGMAX + STEP-0 SOFTMAX PROB & SHANNON ENTROPY (16 bytes/row output!)
//      Bindings: 0=u, 5=logits[B, V], 9=out_u32[B * 4]
//      Uniforms: p0=V, p1=B
//      Grid: (B, 1, 1), WG: (256, 1, 1)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn argmax_and_tok0_stats(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let b = wg_id.x;
    let lid = local_id.x;
    let V = u.p0;
    let B = u.p1;
    if (b >= B) { return; }

    let base = b * V;
    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var i: u32 = lid; i < V; i += 256u) {
        let v = buf_in0[base + i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    smem_red[lid] = best_v;
    smem_idx[lid] = best_i;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            let ov = smem_red[lid + s];
            let oi = smem_idx[lid + s];
            if (ov > smem_red[lid] || (ov == smem_red[lid] && oi < smem_idx[lid])) {
                smem_red[lid] = ov;
                smem_idx[lid] = oi;
            }
        }
        workgroupBarrier();
    }

    let max_v = smem_red[0];
    let win_i = smem_idx[0];

    let stats_row = u.p2;
    var prob: f32 = 1.0;
    var ent: f32 = 0.0;
    if (b == stats_row || b == stats_row + 1u) {
        var lsum: f32 = 0.0;
        var lwlog: f32 = 0.0;
        for (var i: u32 = lid; i < V; i += 256u) {
            let d = buf_in0[base + i] - max_v;
            if (d > -25.0) {
                let ev = exp(d);
                lsum += ev;
                lwlog += ev * d;
            }
        }

        smem_red[lid] = lsum;
        smem_red2[lid] = lwlog;
        workgroupBarrier();

        for (var s: u32 = 128u; s > 0u; s >>= 1u) {
            if (lid < s) {
                smem_red[lid] += smem_red[lid + s];
                smem_red2[lid] += smem_red2[lid + s];
            }
            workgroupBarrier();
        }

        if (lid == 0u) {
            let sum_all = smem_red[0];
            let wlog_all = smem_red2[0];
            prob = 0.0;
            ent = 10.0;
            if (sum_all > 0.0) {
                prob = 1.0 / sum_all;
                ent = max(0.0, log(sum_all) - wlog_all / sum_all);
            }
        }
    }

    if (lid == 0u) {
        let o = b * 4u;
        buf_out_u32[o + 0u] = win_i;
        buf_out_u32[o + 1u] = bitcast<u32>(prob);
        buf_out_u32[o + 2u] = bitcast<u32>(ent);
        buf_out_u32[o + 3u] = bitcast<u32>(max_v);
        if (u.p3 != 0u && b == B - 1u) {
            buf_tok_ids[0] = win_i;
            buf_tok_pos[0] = u.p3;
        }
    }
}

// ============================================================================
// 8b. GPU-CHAINED AR STEP ARGMAX + STATS + NEXT-TOKEN/POS WRITEBACK
//      Allows chaining K autoregressive steps inside ONE GPUCommandEncoder &
//      ONE queue.submit() (eliminates K-1 Chrome GPU-process mapAsync roundtrips!)
//      Bindings: 0=u, 5=logits[1, V], 9=out_u32[K*4], 10=tok_ids[1], 11=tok_pos[1]
//      Uniforms: p0=V, p1=out_slot, p2=next_pos, p3=want_stats (0 or 1)
//      Grid: (1, 1, 1), WG: (256, 1, 1)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn argmax_step_chain(
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let V = u.p0;
    let out_slot = u.p1;
    let next_pos = u.p2;
    let want_stats = u.p3;

    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var i: u32 = lid; i < V; i += 256u) {
        let v = buf_in0[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    smem_red[lid] = best_v;
    smem_idx[lid] = best_i;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            let ov = smem_red[lid + s];
            let oi = smem_idx[lid + s];
            if (ov > smem_red[lid] || (ov == smem_red[lid] && oi < smem_idx[lid])) {
                smem_red[lid] = ov;
                smem_idx[lid] = oi;
            }
        }
        workgroupBarrier();
    }

    let max_v = smem_red[0];
    let win_i = smem_idx[0];

    var prob: f32 = 0.0;
    var ent: f32 = 10.0;
    if (want_stats != 0u) {
        var lsum: f32 = 0.0;
        var lwlog: f32 = 0.0;
        for (var i: u32 = lid; i < V; i += 256u) {
            let d = buf_in0[i] - max_v;
            if (d > -25.0) {
                let ev = exp(d);
                lsum += ev;
                lwlog += ev * d;
            }
        }
        smem_red[lid] = lsum;
        smem_red2[lid] = lwlog;
        workgroupBarrier();
        for (var s: u32 = 128u; s > 0u; s >>= 1u) {
            if (lid < s) {
                smem_red[lid] += smem_red[lid + s];
                smem_red2[lid] += smem_red2[lid + s];
            }
            workgroupBarrier();
        }
        if (lid == 0u) {
            let sum_all = smem_red[0];
            let wlog_all = smem_red2[0];
            if (sum_all > 0.0) {
                prob = 1.0 / sum_all;
                ent = max(0.0, log(sum_all) - wlog_all / sum_all);
            }
        }
    }

    if (lid == 0u) {
        let o = out_slot * 4u;
        buf_out_u32[o + 0u] = win_i;
        buf_out_u32[o + 1u] = bitcast<u32>(prob);
        buf_out_u32[o + 2u] = bitcast<u32>(ent);
        buf_out_u32[o + 3u] = bitcast<u32>(max_v);
        buf_tok_ids[0] = win_i;
        buf_tok_pos[0] = next_pos;
    }
}
