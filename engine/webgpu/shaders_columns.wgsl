// ============================================================================
// Matrix products for cards that run 64 lanes as one subgroup (AMD). Y[row, col] = sum over k of X[row, k] * W[col, k], in 32-bit floats.
//
// Every lane owns one column of the result and reads its own weights straight into
// registers. The rows of X are the same for all lanes of a subgroup, so the card can
// hold them in scalar registers and needs neither shared memory nor barriers for the
// product itself.
//
// With PARTS > 1 the subgroups of a workgroup share the K columns of X among them and
// their sums are added at the end: more, shorter threads for products with few columns.
//
// webgpu_cohere.js puts these lines in front, one set for every pipeline:
//   const ROWS    rows of X in one workgroup
//   const PARTS   subgroups in one workgroup; divides K / 256
//   const Q8      weights: true = Q8F, false = Q4F (engine/pack/web_format.md)
//   const FUSED   W holds gate and up, N columns each, and Y = silu(gate) * up
// and writes out two loops, as Mesa does not unroll loops of this size, which makes the product
// half as fast: a line that ends in "per row" once for each row, with its number for `_r`, and
// the lines between "eight times" and "end" with 0..7 for `_q`.
// Dispatch: (ceil(M / ROWS), N / 64). Rows first: row blocks that run side by side then
// share their weights in the cache.
// ============================================================================

struct Uniforms {
    N: u32,       // columns, a multiple of 64
    K: u32,       // a multiple of 256
    M: u32,       // rows
    mode: u32,    // 0: Y = v, 1: Y += v, 4: Y += v / 2
    stride: u32,  // of a row in Y
    has_bias: u32,
    f0: f32,
    f1: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> bias: array<f32>;

const PAIR = select(1u, 2u, FUSED);
const BLOCK = select(9u, 17u, Q8);  // vec4s of 256 weights: a header with the scales, then the weights

var<workgroup> sums: array<f32, 64u * ROWS * PAIR * PARTS>;

// Weights 4q .. 4q+3 of the 32 in this half of a quarter of the block at `at`.
fn weights(at: u32, head: vec4<u32>, quarter: u32, half: u32, q: u32) -> vec4<f32> {
    if (Q8) {
        let scale = unpack2x16float(head[quarter])[half];
        let word = W[at + 1u + quarter * 4u + half * 2u + (q >> 2u)][q & 3u] ^ 0x80808080u;  // -127..127 as 1..255
        return fma(vec4<f32>(unpack4xU8(word)), vec4<f32>(scale), vec4<f32>(-128.0 * scale));
    }
    let scale = unpack2x16float(head[quarter >> 1u])[quarter & 1u];
    let low = unpack2x16float(head[2u + (quarter >> 1u)])[quarter & 1u];
    let word = W[at + 1u + quarter * 2u + half][q >> 1u];
    let even = unpack4xU8(word & 0x0F0F0F0Fu);
    let odd = unpack4xU8((word >> 4u) & 0x0F0F0F0Fu);
    let four = select(vec4<u32>(even.x, odd.x, even.y, odd.y), vec4<u32>(even.z, odd.z, even.w, odd.w), (q & 1u) == 1u);
    return fma(vec4<f32>(four), vec4<f32>(scale), vec4<f32>(low));
}

@subgroup_size(64) @compute @workgroup_size(64u * PARTS)
fn matmul_columns(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) part: u32,
    @builtin(subgroup_invocation_id) lane: u32
) {
    let row0 = wg.x * ROWS;
    let col = wg.y * 64u + lane;
    if (row0 >= u.M || wg.y * 64u >= u.N) { return; }

    let blocks = u.K >> 8u;
    let share = blocks / PARTS;
    let k4 = u.K >> 2u;

    var a_r = 0.0;  // gate, or the product itself; per row
    var b_r = 0.0;  // up; per row
    for (var block = part * share; block < (part + 1u) * share; block++) {
        let at_a = (col * blocks + block) * BLOCK;
        let at_b = ((col + u.N) * blocks + block) * BLOCK;
        let head_a = W[at_a];
        var head_b = vec4<u32>(0u);
        if (FUSED) { head_b = W[at_b]; }
        for (var quarter = 0u; quarter < 4u; quarter++) {
            for (var half = 0u; half < 2u; half++) {
                let k = block * 64u + quarter * 16u + half * 8u;
                // eight times
                {
                    let wa = weights(at_a, head_a, quarter, half, _q);
                    var wb = vec4<f32>(0.0);
                    if (FUSED) { wb = weights(at_b, head_b, quarter, half, _q); }
                    let x_r = X[(row0 + _r) * k4 + k + _q];  // per row
                    a_r = fma(wa.x, x_r.x, a_r); if (FUSED) { b_r = fma(wb.x, x_r.x, b_r); }  // per row
                    a_r = fma(wa.y, x_r.y, a_r); if (FUSED) { b_r = fma(wb.y, x_r.y, b_r); }  // per row
                    a_r = fma(wa.z, x_r.z, a_r); if (FUSED) { b_r = fma(wb.z, x_r.z, b_r); }  // per row
                    a_r = fma(wa.w, x_r.w, a_r); if (FUSED) { b_r = fma(wb.w, x_r.w, b_r); }  // per row
                }
                // end
            }
        }
    }

    var a: array<f32, ROWS>;
    var b: array<f32, ROWS>;
    a[_r] = a_r; b[_r] = b_r;  // per row

    var bias_a = 0.0;
    var bias_b = 0.0;
    if (u.has_bias != 0u) {
        bias_a = bias[col];
        if (FUSED) { bias_b = bias[col + u.N]; }
    }

    if (PARTS > 1u) {
        for (var r = 0u; r < ROWS; r++) {
            sums[((part * PAIR) * ROWS + r) * 64u + lane] = a[r];
            if (FUSED) { sums[((part * PAIR + 1u) * ROWS + r) * 64u + lane] = b[r]; }
        }
        workgroupBarrier();
    }
    // Each subgroup finishes every PARTS-th row.
    for (var r = part; r < ROWS; r += PARTS) {
        if (row0 + r >= u.M) { break; }
        var v = bias_a;
        var up = bias_b;
        if (PARTS > 1u) {
            for (var p = 0u; p < PARTS; p++) {
                v += sums[((p * PAIR) * ROWS + r) * 64u + lane];
                if (FUSED) { up += sums[((p * PAIR + 1u) * ROWS + r) * 64u + lane]; }
            }
        } else {
            v += a[r];
            if (FUSED) { up += b[r]; }
        }
        if (FUSED) { v = v / (1.0 + exp(-v)) * up; }
        let y = (row0 + r) * u.stride + col;
        if (u.mode == 0u) {
            Y[y] = v;
        } else if (u.mode == 1u) {
            Y[y] += v;
        } else {
            Y[y] += 0.5 * v;
        }
    }
}

// ============================================================================
// The scores of all words: thousands of columns, few rows. Nearly all of the time goes into
// reading the weights, so here a subgroup holds one column and its lanes split the weights in
// the order they lie in memory. Q8F, no bias, Y = v.
// Dispatch: (N / 4, ceil(M / 8))
// ============================================================================
@subgroup_size(64) @compute @workgroup_size(256)
fn matmul_scores(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) group: u32,
    @builtin(subgroup_invocation_id) lane: u32
) {
    let row0 = wg.y * 8u;
    let col = wg.x * 4u + group;
    let blocks = u.K >> 8u;
    let k4 = u.K >> 2u;
    var a: array<f32, 8>;
    for (var block = 0u; block < blocks; block++) {
        let at = (col * blocks + block) * 17u;
        let scale = unpack2x16float(W[at][lane >> 4u])[(lane >> 3u) & 1u];
        let word = W[at + 1u + (lane >> 2u)][lane & 3u] ^ 0x80808080u;
        let w = (vec4<f32>(unpack4xU8(word)) - 128.0) * scale;
        for (var r = 0u; r < 8u; r++) { a[r] += dot(w, X[(row0 + r) * k4 + block * 64u + lane]); }
    }
    let low = subgroupAdd(vec4<f32>(a[0], a[1], a[2], a[3]));
    let high = subgroupAdd(vec4<f32>(a[4], a[5], a[6], a[7]));
    if (lane < 8u && row0 + lane < u.M) {
        Y[(row0 + lane) * u.stride + col] = select(low[lane & 3u], high[lane & 3u], lane > 3u);
    }
}
