// ============================================================================
// Tier 1 Optional Fast Shaders (Standard W3C subgroups)
// - Auto-enabled whenever adapter supports ['subgroups']
//   (AMD RDNA3+, Apple Silicon, NVIDIA RTX, Intel Arc); falls back to Core WGSL 1.0
// - Zero-barrier subgroup reductions for Q8F/Q4F GEMV, RMSNorm, and Argmax!
// - Wave32 AND Wave64 agnostic via subgroupShuffleXor / subgroupAdd / num_subgroups!
// ============================================================================

enable subgroups;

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

@group(0) @binding(1) var<storage, read>       mm_W: array<u32>;
@group(0) @binding(2) var<storage, read>       mm_X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> mm_Y: array<f32>;
@group(0) @binding(4) var<storage, read>       mm_bias: array<f32>;

@group(0) @binding(5)  var<storage, read>       buf_in0: array<f32>;
@group(0) @binding(6)  var<storage, read>       buf_in1: array<f32>;
@group(0) @binding(8)  var<storage, read_write> buf_out: array<f32>;
@group(0) @binding(9)  var<storage, read_write> buf_out_u32: array<u32>;
@group(0) @binding(10) var<storage, read_write> buf_tok_ids: array<u32>;
@group(0) @binding(11) var<storage, read_write> buf_tok_pos: array<u32>;

var<workgroup> sg_red: array<f32, 32>;
var<workgroup> sg_red2: array<f32, 32>;
var<workgroup> sg_idx: array<u32, 32>;

fn emit_mm_y(off: u32, v: f32, mode: u32) {
    if (mode == 0u) {
        mm_Y[off] = v;
    } else if (mode == 1u) {
        mm_Y[off] += v;
    } else if (mode == 4u) {
        mm_Y[off] += 0.5 * v;
    }
}

// Reduce 32-lane row sum with ZERO shared memory and ZERO barriers (Wave32 & Wave64 safe!)
fn row32_sum(v_in: f32) -> f32 {
    var v = v_in;
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

// ============================================================================
// 1. ZERO-BARRIER SUBGROUP Q8F GEMV (M == 1): 8 rows/WG x 32 lanes/row
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn matmul_q8f_gemv_sg(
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

    let total = row32_sum(acc);
    if (lane == 0u && row < N) {
        var v = total;
        if (u.p5 != 0u) { v += mm_bias[row]; }
        emit_mm_y(row, v, u.p3);
    }
}

// ============================================================================
// 2. ZERO-BARRIER SUBGROUP Q4F GEMV (M == 1): 8 rows/WG x 32 lanes/row
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn matmul_q4f_gemv_sg(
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

    let total = row32_sum(acc);
    if (lane == 0u && row < N) {
        var v = total;
        if (u.p5 != 0u) { v += mm_bias[row]; }
        emit_mm_y(row, v, u.p3);
    }
}

// ============================================================================
// 3. SUBGROUP RMSNORM (1 barrier instead of 8! Supports row_offset u.p2!)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn rmsnorm_sg(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) nsg: u32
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

    let sg_sum = subgroupAdd(ss);
    if (sg_lane == 0u) { sg_red[sg_id] = sg_sum; }
    workgroupBarrier();

    var tot: f32 = 0.0;
    for (var s: u32 = 0u; s < nsg; s++) { tot += sg_red[s]; }
    let inv = inverseSqrt(tot / f32(K) + eps);
    for (var i: u32 = lid; i < K; i += 256u) {
        buf_out[out_base + i] = buf_in0[in_base + i] * inv * buf_in1[i];
    }
}

// ============================================================================
// 5. SUBGROUP ARGMAX + STEP-0 STATS (2 barriers total instead of 24!)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn argmax_and_tok0_stats_sg(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) nsg: u32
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
        if (v > best_v) { best_v = v; best_i = i; }
    }

    let sg_m = subgroupMax(best_v);
    let win_idx = subgroupMin(select(0xFFFFFFFFu, best_i, best_v == sg_m));
    if (sg_lane == 0u) {
        sg_red[sg_id] = sg_m;
        sg_idx[sg_id] = win_idx;
    }
    workgroupBarrier();

    var g_max: f32 = -1e30;
    var g_idx: u32 = 0u;
    for (var s: u32 = 0u; s < nsg; s++) {
        let vm = sg_red[s];
        let vi = sg_idx[s];
        if (vm > g_max || (vm == g_max && vi < g_idx)) { g_max = vm; g_idx = vi; }
    }

    // Softmax denominator + Shannon entropy only needed for rows [stats_row, stats_row + 1]
    let stats_row = u.p2;
    var s_exp: f32 = 0.0;
    var s_xe: f32 = 0.0;
    if (b == stats_row || b == stats_row + 1u) {
        for (var i: u32 = lid; i < V; i += 256u) {
            let d = buf_in0[base + i] - g_max;
            if (d > -30.0) {
                let e = exp(d);
                s_exp += e;
                s_xe += d * e;
            }
        }
        let sg_e = subgroupAdd(s_exp);
        let sg_x = subgroupAdd(s_xe);
        if (sg_lane == 0u) {
            sg_red[sg_id] = sg_e;
            sg_red2[sg_id] = sg_x;
        }
        workgroupBarrier();
        if (lid == 0u) {
            var sum_e: f32 = 0.0;
            var sum_xe: f32 = 0.0;
            for (var s: u32 = 0u; s < nsg; s++) {
                sum_e += sg_red[s];
                sum_xe += sg_red2[s];
            }
            let inv_e = select(0.0, 1.0 / sum_e, sum_e > 0.0);
            let ent = max(0.0, log(max(sum_e, 1e-30)) - sum_xe * inv_e);
            let o = b * 4u;
            buf_out_u32[o + 0u] = g_idx;
            buf_out_u32[o + 1u] = bitcast<u32>(inv_e);
            buf_out_u32[o + 2u] = bitcast<u32>(ent);
            buf_out_u32[o + 3u] = 0u;
            if (u.p3 != 0u && b == B - 1u) {
                buf_tok_ids[0] = g_idx;
                buf_tok_pos[0] = u.p3;
            }
        }
    } else if (lid == 0u) {
        let o = b * 4u;
        buf_out_u32[o + 0u] = g_idx;
        buf_out_u32[o + 1u] = bitcast<u32>(1.0);
        buf_out_u32[o + 2u] = bitcast<u32>(0.0);
        buf_out_u32[o + 3u] = 0u;
        if (u.p3 != 0u && b == B - 1u) {
            buf_tok_ids[0] = g_idx;
            buf_tok_pos[0] = u.p3;
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn argmax_step_chain_sg(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(num_subgroups) nsg: u32
) {
    let lid = local_id.x;
    let V = u.p0;
    let slot = u.p1;
    let next_pos = u.p2;
    let calc_stats = u.p3;

    var best_v: f32 = -1e30;
    var best_i: u32 = 0u;
    for (var i: u32 = lid; i < V; i += 256u) {
        let v = buf_in0[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    let sg_m = subgroupMax(best_v);
    let win_idx = subgroupMin(select(0xFFFFFFFFu, best_i, best_v == sg_m));
    if (sg_lane == 0u) {
        sg_red[sg_id] = sg_m;
        sg_idx[sg_id] = win_idx;
    }
    workgroupBarrier();

    var g_max: f32 = -1e30;
    var g_idx: u32 = 0u;
    for (var s: u32 = 0u; s < nsg; s++) {
        let vm = sg_red[s];
        let vi = sg_idx[s];
        if (vm > g_max || (vm == g_max && vi < g_idx)) { g_max = vm; g_idx = vi; }
    }

    if (calc_stats != 0u) {
        var s_exp: f32 = 0.0;
        var s_xe: f32 = 0.0;
        for (var i: u32 = lid; i < V; i += 256u) {
            let d = buf_in0[i] - g_max;
            if (d > -30.0) {
                let e = exp(d);
                s_exp += e;
                s_xe += d * e;
            }
        }
        let sg_e = subgroupAdd(s_exp);
        let sg_x = subgroupAdd(s_xe);
        if (sg_lane == 0u) {
            sg_red[sg_id] = sg_e;
            sg_red2[sg_id] = sg_x;
        }
        workgroupBarrier();
        if (lid == 0u) {
            var sum_e: f32 = 0.0;
            var sum_xe: f32 = 0.0;
            for (var s: u32 = 0u; s < nsg; s++) {
                sum_e += sg_red[s];
                sum_xe += sg_red2[s];
            }
            let inv_e = select(0.0, 1.0 / sum_e, sum_e > 0.0);
            let ent = max(0.0, log(max(sum_e, 1e-30)) - sum_xe * inv_e);
            let o = slot * 4u;
            buf_out_u32[o + 0u] = g_idx;
            buf_out_u32[o + 1u] = bitcast<u32>(inv_e);
            buf_out_u32[o + 2u] = bitcast<u32>(ent);
            buf_out_u32[o + 3u] = 0u;
            buf_tok_ids[0] = g_idx;
            buf_tok_pos[0] = next_pos;
        }
    } else if (lid == 0u) {
        let o = slot * 4u;
        buf_out_u32[o + 0u] = g_idx;
        buf_out_u32[o + 1u] = bitcast<u32>(1.0);
        buf_out_u32[o + 2u] = bitcast<u32>(0.0);
        buf_out_u32[o + 3u] = 0u;
        buf_tok_ids[0] = g_idx;
        buf_tok_pos[0] = next_pos;
    }
}
