// ============================================================================
// Portable WebGPU WGSL 1.0 Cohere Transcribe 2 Nano Shaders
// - FastConformer 3-stage Conv2D subsampler
// - Encoder QK-Norm + NEOX RoPE (Hd=96) + Tiled Online-Softmax Attention
// - Conformer Fused GLU + Depthwise Conv1D (k=9, BN-folded) + SiLU
// - Decoder Tied Q8F/Q4F Embedding Lookup (K=1024)
// - Decoder Cross-KV RMSNorm + FP16-Packed Cache (pack2x16float)
// - Decoder Causal Self-Attn GQA-2 (8Q/4KV, Hd=128) + Cross-Attn (8Q/8KV)
// - Strictly core WGSL 1.0 (NO subgroups, NO shader-f16, WG <= 256, LDS <= 16 KiB)
// - The calculations follow Cohere's model code in Hugging Face Transformers (Apache 2.0):
//   https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py
//   "From" below names the class there.
// ============================================================================

struct CohereUniforms {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    f0: f32,
    f1: f32,
};

@group(0) @binding(0)  var<uniform> u: CohereUniforms;
@group(0) @binding(1)  var<storage, read>       c_in0: array<f32>;
@group(0) @binding(2)  var<storage, read>       c_in1: array<f32>;
@group(0) @binding(3)  var<storage, read>       c_in2: array<f32>;
@group(0) @binding(4)  var<storage, read_write> c_out0: array<f32>;
@group(0) @binding(5)  var<storage, read>       c_u_in0: array<u32>;
@group(0) @binding(6)  var<storage, read>       c_u_in1: array<u32>;
@group(0) @binding(7)  var<storage, read>       c_u_in2: array<u32>;
@group(0) @binding(8)  var<storage, read_write> c_u_out0: array<u32>;
@group(0) @binding(9)  var<storage, read_write> c_u_out1: array<u32>;
@group(0) @binding(10) var<storage, read>       c_in0_v4: array<vec4<f32>>;

// Exact FP32 inv_freq[ic] = pow(10000.0, -2.0 * ic / 96.0) (encoder Hd=96)
const ENC_ROPE_INV_FREQ = array<f32, 48>(
    1.000000000e+00, 8.254041672e-01, 6.812920570e-01, 5.623413324e-01,
    4.641588926e-01, 3.831186891e-01, 3.162277639e-01, 2.610157132e-01,
    2.154434621e-01, 1.778279394e-01, 1.467799246e-01, 1.211527660e-01,
    1.000000015e-01, 8.254041523e-02, 6.812920421e-02, 5.623413250e-02,
    4.641588777e-02, 3.831186891e-02, 3.162277490e-02, 2.610157244e-02,
    2.154434659e-02, 1.778279431e-02, 1.467799302e-02, 1.211527642e-02,
    9.999999776e-03, 8.254042827e-03, 6.812920794e-03, 5.623413250e-03,
    4.641588777e-03, 3.831186797e-03, 3.162277639e-03, 2.610157244e-03,
    2.154434798e-03, 1.778279431e-03, 1.467799302e-03, 1.211527619e-03,
    9.999999311e-04, 8.254041895e-04, 6.812920328e-04, 5.623413250e-04,
    4.641588894e-04, 3.831186914e-04, 3.162277639e-04, 2.610157244e-04,
    2.154434769e-04, 1.778279394e-04, 1.467799302e-04, 1.211527633e-04
);

// Exact FP32 inv_freq[ic] = pow(10000.0, -2.0 * ic / 128.0) (decoder Hd=128)
const DEC_ROPE_INV_FREQ = array<f32, 64>(
    1.000000000e+00, 8.659642935e-01, 7.498942018e-01, 6.493816376e-01,
    5.623413324e-01, 4.869675338e-01, 4.216965139e-01, 3.651741147e-01,
    3.162277639e-01, 2.738419771e-01, 2.371373773e-01, 2.053525001e-01,
    1.778279394e-01, 1.539926529e-01, 1.333521456e-01, 1.154781953e-01,
    1.000000015e-01, 8.659642935e-02, 7.498942316e-02, 6.493816525e-02,
    5.623413250e-02, 4.869675264e-02, 4.216964915e-02, 3.651741147e-02,
    3.162277490e-02, 2.738419734e-02, 2.371373773e-02, 2.053525113e-02,
    1.778279431e-02, 1.539926510e-02, 1.333521400e-02, 1.154781971e-02,
    9.999999776e-03, 8.659643121e-03, 7.498942316e-03, 6.493816152e-03,
    5.623413250e-03, 4.869675264e-03, 4.216965288e-03, 3.651741194e-03,
    3.162277639e-03, 2.738419734e-03, 2.371373819e-03, 2.053525066e-03,
    1.778279431e-03, 1.539926510e-03, 1.333521446e-03, 1.154781971e-03,
    9.999999311e-04, 8.659643354e-04, 7.498942432e-04, 6.493816269e-04,
    5.623413250e-04, 4.869675148e-04, 4.216965172e-04, 3.651741135e-04,
    3.162277639e-04, 2.738419792e-04, 2.371373703e-04, 2.053525095e-04,
    1.778279394e-04, 1.539926510e-04, 1.333521413e-04, 1.154781971e-04
);

// Per-entry-point workgroup memory (each entry point statically uses <= 10.5 KiB)
var<workgroup> l_patch: array<f32, 9>;
var<workgroup> pw_x: array<f32, 1024>;     // [BK=16][BM=64] (4 KiB)
var<workgroup> pw_w: array<f32, 1024>;     // [BK=16][BN=64] (4 KiB)

var<workgroup> fa_k: array<vec4<f32>, 192>; // 8 x 24 vec4 (3 KiB)
var<workgroup> fa_v: array<vec4<f32>, 192>; // 8 x 24 vec4 (3 KiB)
var<workgroup> fa_p: array<f32, 1024>;      // 16 x 8 x 8 (4 KiB)
var<workgroup> fa_s: array<f32, 128>;       // 16 x 8 (0.5 KiB)

var<workgroup> l_glu: array<f32, 2560>;     // 40 x 64 (10 KiB)

var<workgroup> l_dot: array<f32, 256>;      // 1 KiB
var<workgroup> l_tmp: array<f32, 128>;      // 0.5 KiB
var<workgroup> l_tmp2: array<f32, 128>;     // 0.5 KiB
var<workgroup> l_m: array<f32, 16>;         // 64 B
var<workgroup> l_l: array<f32, 16>;         // 64 B
var<workgroup> l_o: array<f32, 2048>;       // 16 x 128 (8 KiB)

fn c2a_silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

fn c2a_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn c2a_unpack_i8x4(w: u32) -> vec4<f32> {
    return unpack4x8snorm(w) * 127.0;
}

// ============================================================================
// 1. SUBSAMPLER CONV0: Conv2d(1 -> 256, k=3x3, s=2, p=1) + bias + SiLU
//     From CohereAsrV2EncoderSubsamplingConv2D
//    Bindings: 0=u, 1=mel[T0,128], 2=w[256,9], 3=b[256], 4=out[T1,64,256]
//    Uniforms: p0=T0, p1=T1
//    Grid: (T1, 64, 1), WG: (256, 1, 1)  [2D grid stays <= 65535 for any T1!]
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn c2a_sub_c0_s2_silu(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let ot = wg_id.x;
    let of_bin = wg_id.y;
    let pix = ot * 64u + of_bin;
    let oc = local_id.x;
    let T0 = i32(u.p0);
    let T1 = u.p1;
    if (ot >= T1 || of_bin >= 64u) { return; }

    if (oc < 9u) {
        let kt = i32(oc / 3u);
        let kf = i32(oc - u32(kt) * 3u);
        let it = i32(ot * 2u) - 1 + kt;
        let fi = i32(of_bin * 2u) - 1 + kf;
        var v: f32 = 0.0;
        if (it >= 0 && it < T0 && fi >= 0 && fi < 128) {
            v = c_in0[u32(it) * 128u + u32(fi)];
        }
        l_patch[oc] = v;
    }
    workgroupBarrier();

    let wb = oc * 9u;
    var acc: f32 = c_in2[oc];
    for (var k: u32 = 0u; k < 9u; k++) {
        acc += l_patch[k] * c_in1[wb + k];
    }
    c_out0[pix * 256u + oc] = c2a_silu(acc);
}

// ============================================================================
// 2. SUBSAMPLER DEPTHWISE CONV2D (256 -> 256, k=3x3, s=2, p=1) + bias
//     From CohereAsrV2EncoderSubsamplingConv2D
//    Bindings: 0=u, 1=in[Tin,Fin,256], 2=w[256,9], 3=b[256], 4=out[Tout,Fout,256]
//    Uniforms: p0=Tin, p1=Fin, p2=Tout, p3=Fout
//    Grid: (Tout, Fout, 1), WG: (256, 1, 1)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn c2a_sub_dw3_s2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let ot = wg_id.x;
    let of_bin = wg_id.y;
    let c = local_id.x;
    let Tin = i32(u.p0);
    let Fin = i32(u.p1);
    let Tout = u.p2;
    let Fout = u.p3;
    if (ot >= Tout || of_bin >= Fout) { return; }
    let pix = ot * Fout + of_bin;

    let it_base = i32(ot * 2u) - 1;
    let if_base = i32(of_bin * 2u) - 1;
    let wb = c * 9u;
    var acc: f32 = c_in2[c];

    for (var kt: i32 = 0; kt < 3; kt++) {
        let it = it_base + kt;
        if (it >= 0 && it < Tin) {
            for (var kf: i32 = 0; kf < 3; kf++) {
                let fi = if_base + kf;
                if (fi >= 0 && fi < Fin) {
                    let xv = c_in0[(u32(it) * u.p1 + u32(fi)) * 256u + c];
                    acc += xv * c_in1[wb + u32(kt * 3 + kf)];
                }
            }
        }
    }
    c_out0[pix * 256u + c] = acc;
}

// ============================================================================
// 3. SUBSAMPLER POINTWISE 1x1 CONV (256 -> 256) + bias + SiLU
//     From CohereAsrV2EncoderSubsamplingConv2D
//    Outer-product FMA GEMM (BM=64 pix x BN=64 oc x BK=16, WG=128, 8 KiB LDS,
//    8x4 = 32 FMAs/thread, ZERO bank conflicts!)
//    Bindings: 0=u, 1=in[N_pix,256], 2=w[256,256], 3=b[256], 4=out[N_pix,256]
//    Uniforms: p0=N_pix
//    Grid: (ceil(N_pix / 64), 4, 1), WG: (128, 1, 1)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn c2a_sub_pw1x1_silu(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let N_pix = u.p0;
    let p0 = wg_id.x * 64u;
    let oc0 = wg_id.y * 64u;
    if (p0 >= N_pix) { return; }

    let tm = lid >> 4u;    // 0..7 -> 8 pixels: tm + {0,8,16,24,32,40,48,56}
    let tn = lid & 15u;    // 0..15 -> 4 oc: tn + {0,16,32,48}
    let r32 = lid >> 2u;   // 0..31
    let c4  = lid & 3u;    // 0..3 -> 4 k values

    var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
    var a4 = vec4<f32>(0.0); var a5 = vec4<f32>(0.0);
    var a6 = vec4<f32>(0.0); var a7 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < 256u; k0 += 16u) {
        let k_s = c4 * 4u;

        // Load X[64 x 16] -> transposed pw_x[k * 64 + p]
        let pg0 = p0 + r32;
        if (pg0 < N_pix) {
            let xp = pg0 * 256u + k0 + k_s;
            pw_x[(k_s + 0u) * 64u + r32] = c_in0[xp + 0u];
            pw_x[(k_s + 1u) * 64u + r32] = c_in0[xp + 1u];
            pw_x[(k_s + 2u) * 64u + r32] = c_in0[xp + 2u];
            pw_x[(k_s + 3u) * 64u + r32] = c_in0[xp + 3u];
        } else {
            pw_x[(k_s + 0u) * 64u + r32] = 0.0;
            pw_x[(k_s + 1u) * 64u + r32] = 0.0;
            pw_x[(k_s + 2u) * 64u + r32] = 0.0;
            pw_x[(k_s + 3u) * 64u + r32] = 0.0;
        }
        let pg1 = p0 + r32 + 32u;
        if (pg1 < N_pix) {
            let xp = pg1 * 256u + k0 + k_s;
            pw_x[(k_s + 0u) * 64u + r32 + 32u] = c_in0[xp + 0u];
            pw_x[(k_s + 1u) * 64u + r32 + 32u] = c_in0[xp + 1u];
            pw_x[(k_s + 2u) * 64u + r32 + 32u] = c_in0[xp + 2u];
            pw_x[(k_s + 3u) * 64u + r32 + 32u] = c_in0[xp + 3u];
        } else {
            pw_x[(k_s + 0u) * 64u + r32 + 32u] = 0.0;
            pw_x[(k_s + 1u) * 64u + r32 + 32u] = 0.0;
            pw_x[(k_s + 2u) * 64u + r32 + 32u] = 0.0;
            pw_x[(k_s + 3u) * 64u + r32 + 32u] = 0.0;
        }

        // Load W[64 x 16] -> transposed pw_w[k * 64 + oc]
        let wp0 = (oc0 + r32) * 256u + k0 + k_s;
        pw_w[(k_s + 0u) * 64u + r32] = c_in1[wp0 + 0u];
        pw_w[(k_s + 1u) * 64u + r32] = c_in1[wp0 + 1u];
        pw_w[(k_s + 2u) * 64u + r32] = c_in1[wp0 + 2u];
        pw_w[(k_s + 3u) * 64u + r32] = c_in1[wp0 + 3u];

        let wp1 = (oc0 + r32 + 32u) * 256u + k0 + k_s;
        pw_w[(k_s + 0u) * 64u + r32 + 32u] = c_in1[wp1 + 0u];
        pw_w[(k_s + 1u) * 64u + r32 + 32u] = c_in1[wp1 + 1u];
        pw_w[(k_s + 2u) * 64u + r32 + 32u] = c_in1[wp1 + 2u];
        pw_w[(k_s + 3u) * 64u + r32 + 32u] = c_in1[wp1 + 3u];

        workgroupBarrier();

        for (var k: u32 = 0u; k < 16u; k++) {
            let kb = k * 64u;
            let wv = vec4<f32>(
                pw_w[kb + tn],
                pw_w[kb + tn + 16u],
                pw_w[kb + tn + 32u],
                pw_w[kb + tn + 48u]
            );
            a0 = fma(vec4<f32>(pw_x[kb + tm +  0u]), wv, a0);
            a1 = fma(vec4<f32>(pw_x[kb + tm +  8u]), wv, a1);
            a2 = fma(vec4<f32>(pw_x[kb + tm + 16u]), wv, a2);
            a3 = fma(vec4<f32>(pw_x[kb + tm + 24u]), wv, a3);
            a4 = fma(vec4<f32>(pw_x[kb + tm + 32u]), wv, a4);
            a5 = fma(vec4<f32>(pw_x[kb + tm + 40u]), wv, a5);
            a6 = fma(vec4<f32>(pw_x[kb + tm + 48u]), wv, a6);
            a7 = fma(vec4<f32>(pw_x[kb + tm + 56u]), wv, a7);
        }
        workgroupBarrier();
    }

    let c0 = oc0 + tn;
    let c1 = c0 + 16u;
    let c2 = c0 + 32u;
    let c3 = c0 + 48u;
    let bv = vec4<f32>(c_in2[c0], c_in2[c1], c_in2[c2], c_in2[c3]);
    let accs = array<vec4<f32>, 8>(
        a0 + bv, a1 + bv, a2 + bv, a3 + bv,
        a4 + bv, a5 + bv, a6 + bv, a7 + bv
    );
    for (var i: u32 = 0u; i < 8u; i++) {
        let pg = p0 + tm + i * 8u;
        if (pg < N_pix) {
            let ob = pg * 256u;
            let v = accs[i];
            c_out0[ob + c0] = c2a_silu(v.x);
            c_out0[ob + c1] = c2a_silu(v.y);
            c_out0[ob + c2] = c2a_silu(v.z);
            c_out0[ob + c3] = c2a_silu(v.w);
        }
    }
}

// ============================================================================
// 4. ENCODER IN-PLACE Q/K PER-HEAD RMSNORM (Hd=96) + NEOX RoPE (theta=10000)
//     From CohereAsrV2EncoderAttention and CohereAsrV2EncoderRotaryEmbedding
//    Bindings: 0=u, 2=q_norm_w[96], 3=k_norm_w[96], 4=qkv[T, 2304] (read_write)
//    Uniforms: p0=T, f0=eps
//    Grid: (T, 16, 1), WG: (96, 1, 1) (wg_y 0..7 = Q, 8..15 = K)
// ============================================================================
@compute @workgroup_size(96, 1, 1)
fn c2a_enc_qk_norm_rope_hd96(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let t = wg_id.x;
    let h = wg_id.y;
    let d = local_id.x;
    if (t >= u.p0 || h >= 16u) { return; }

    let is_k = h >= 8u;
    let hh = select(h, h - 8u, is_k);
    let ptr = t * 2304u + select(0u, 768u, is_k) + hh * 96u;
    let nw = select(c_in1[d], c_in2[d], is_k);

    let v = c_out0[ptr + d];
    l_dot[d] = v * v;
    workgroupBarrier();
    if (d < 32u) { l_dot[d] += l_dot[d + 64u]; }
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s >>= 1u) {
        if (d < s) { l_dot[d] += l_dot[d + s]; }
        workgroupBarrier();
    }

    let inv = inverseSqrt(l_dot[0] * (1.0 / 96.0) + u.f0);
    l_tmp[d] = v * inv * nw;
    workgroupBarrier();

    let ic = select(d - 48u, d, d < 48u);
    let angle = f32(t) * ENC_ROPE_INV_FREQ[ic];
    let sn = sin(angle);
    let cs = cos(angle);
    let x0 = l_tmp[ic];
    let x1 = l_tmp[ic + 48u];
    c_out0[ptr + d] = select(x0 * sn + x1 * cs, x0 * cs - x1 * sn, d < 48u);
}

// ============================================================================
// 5. ENCODER BIDIRECTIONAL TILED ONLINE-SOFTMAX ATTENTION (H=8, Hd=96)
//     From CohereAsrV2EncoderAttention
//    Bindings: 0=u, 10=qkv_v4[T, 576] (vec4<f32>), 4=out_f32[T, 768]
//    Uniforms: p0=T
//    Grid: (ceil(T / 16), 8, 1), WG: (128, 1, 1) (16 queries x 8 lanes/query)
//    LDS: fa_k (3K) + fa_v (3K) + fa_p (4K) + fa_s (0.5K) = 10.5 KiB <= 16 KiB
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn c2a_enc_attn_hd96(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let lid = local_id.x;
    let T = u.p0;
    let q0_wg = wg_id.x * 16u;
    let h = wg_id.y;
    if (q0_wg >= T || h >= 8u) { return; }

    let qi = lid >> 3u;     // 0..15 query within tile
    let lane = lid & 7u;    // 0..7 -> owns 3 vec4<f32> = 12 dims
    let d_off = lane * 3u;
    let qg = q0_wg + qi;
    let scale = 0.10206207261596575; // 1 / sqrt(96)

    var q0 = vec4<f32>(0.0);
    var q1 = vec4<f32>(0.0);
    var q2 = vec4<f32>(0.0);
    if (qg < T) {
        let qb = qg * 576u + h * 24u + d_off;
        q0 = c_in0_v4[qb + 0u] * scale;
        q1 = c_in0_v4[qb + 1u] * scale;
        q2 = c_in0_v4[qb + 2u] * scale;
    }

    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var m_max: f32 = -1e30;
    var l_sum: f32 = 0.0;

    for (var k0: u32 = 0u; k0 < T; k0 += 8u) {
        // Cooperative coalesced load of 8 keys & 8 values (192 vec4 each)
        for (var idx: u32 = lid; idx < 192u; idx += 128u) {
            let ki = idx / 24u;
            let c4 = idx - ki * 24u;
            let kg = k0 + ki;
            var kv = vec4<f32>(0.0);
            var vv = vec4<f32>(0.0);
            if (kg < T) {
                let kbase = kg * 576u + 192u + h * 24u + c4;
                kv = c_in0_v4[kbase];
                vv = c_in0_v4[kbase + 192u];
            }
            fa_k[idx] = kv;
            fa_v[idx] = vv;
        }
        workgroupBarrier();

        // Partial dot products for all 8 keys in tile
        for (var ki: u32 = 0u; ki < 8u; ki++) {
            let kb = ki * 24u + d_off;
            fa_p[(qi * 8u + ki) * 8u + lane] =
                dot(q0, fa_k[kb + 0u]) + dot(q1, fa_k[kb + 1u]) + dot(q2, fa_k[kb + 2u]);
        }
        workgroupBarrier();

        // Reduce 8 lanes per (qi, ki): 128 threads = exact 1:1 mapping!
        let pb = lid * 8u;
        fa_s[lid] = (fa_p[pb + 0u] + fa_p[pb + 1u] + fa_p[pb + 2u] + fa_p[pb + 3u])
                  + (fa_p[pb + 4u] + fa_p[pb + 5u] + fa_p[pb + 6u] + fa_p[pb + 7u]);
        workgroupBarrier();

        // Online softmax + V accumulation
        let sb = qi * 8u;
        var m_tile: f32 = -1e30;
        for (var ki: u32 = 0u; ki < 8u; ki++) {
            if (k0 + ki < T) {
                m_tile = max(m_tile, fa_s[sb + ki]);
            }
        }
        let m_new = max(m_max, m_tile);
        let alpha = exp(m_max - m_new);
        m_max = m_new;
        l_sum *= alpha;
        o0 *= alpha;
        o1 *= alpha;
        o2 *= alpha;

        for (var ki: u32 = 0u; ki < 8u; ki++) {
            if (k0 + ki < T) {
                let p = exp(fa_s[sb + ki] - m_new);
                l_sum += p;
                let vb = ki * 24u + d_off;
                o0 += p * fa_v[vb + 0u];
                o1 += p * fa_v[vb + 1u];
                o2 += p * fa_v[vb + 2u];
            }
        }
        workgroupBarrier();
    }

    if (qg < T) {
        let inv_l = select(0.0, 1.0 / l_sum, l_sum > 0.0);
        o0 *= inv_l; o1 *= inv_l; o2 *= inv_l;
        let ob = qg * 768u + h * 96u + lane * 12u;
        c_out0[ob + 0u] = o0.x; c_out0[ob + 1u] = o0.y; c_out0[ob + 2u] = o0.z; c_out0[ob + 3u] = o0.w;
        c_out0[ob + 4u] = o1.x; c_out0[ob + 5u] = o1.y; c_out0[ob + 6u] = o1.z; c_out0[ob + 7u] = o1.w;
        c_out0[ob + 8u] = o2.x; c_out0[ob + 9u] = o2.y; c_out0[ob + 10u] = o2.z; c_out0[ob + 11u] = o2.w;
    }
}

// ============================================================================
// 6. CONFORMER CONV MIDDLE: FUSED GLU + DEPTHWISE CONV1D (k=9, BN-FOLDED) + SiLU
//     From CohereAsrV2EncoderConvolutionModule
//    Bindings: 0=u, 1=pw1[T,1536], 2=dw_w[768,9], 3=dw_b[768], 4=out[T,768]
//    Uniforms: p0=T
//    Grid: (12, ceil(T / 32), 1), WG: (64, 1, 1) (64 channels x 32 frames, 10 KiB LDS)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn c2a_conv_glu_dw9_silu(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let g = wg_id.x;        // 0..11
    let t0 = wg_id.y * 32u;
    let lid = local_id.x;   // 0..63
    let T = u.p0;
    if (g >= 12u || t0 >= T) { return; }

    let c = g * 64u + lid;
    let Ti = i32(T);

    for (var i: u32 = 0u; i < 40u; i++) {
        let tg = i32(t0) + i32(i) - 4;
        var v: f32 = 0.0;
        if (tg >= 0 && tg < Ti) {
            let p = u32(tg) * 1536u + c;
            v = c_in0[p] * c2a_sigmoid(c_in0[p + 768u]);
        }
        l_glu[i * 64u + lid] = v;
    }

    let wb = c * 9u;
    var w: array<f32, 9>;
    for (var k: u32 = 0u; k < 9u; k++) {
        w[k] = c_in1[wb + k];
    }
    let bv = c_in2[c];

    let tn = min(T - t0, 32u);
    for (var i: u32 = 0u; i < tn; i++) {
        var acc: f32 = bv;
        for (var k: u32 = 0u; k < 9u; k++) {
            acc += l_glu[(i + k) * 64u + lid] * w[k];
        }
        c_out0[(t0 + i) * 768u + c] = c2a_silu(acc);
    }
}

// ============================================================================
// 7a. TIED Q8F TOKEN EMBEDDING LOOKUP (K = 1024 = 4 x blk_q8f)
//     From CohereAsrV2Decoder
//     Bindings: 0=u, 5=W_q8(u32), 6=tok_ids(u32), 4=out[B, 1024]
//     Uniforms: p0=B_total
//     Grid: (B_total, 4, 1), WG: (64, 1, 1)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn c2a_embed_q8f_k1024(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let t = wg_id.x;
    let bi = wg_id.y;
    let lid = local_id.x;
    if (t >= u.p0 || bi >= 4u) { return; }

    let tok = c_u_in1[t];
    let blk = (tok * 4u + bi) * 68u;
    let sb = lid >> 3u;
    let dp = unpack2x16float(c_u_in0[blk + (sb >> 1u)]);
    let d = select(dp.x, dp.y, (sb & 1u) != 0u);
    let vals = c2a_unpack_i8x4(c_u_in0[blk + 4u + lid]) * d;

    let dst = t * 1024u + bi * 256u + lid * 4u;
    c_out0[dst + 0u] = vals.x;
    c_out0[dst + 1u] = vals.y;
    c_out0[dst + 2u] = vals.z;
    c_out0[dst + 3u] = vals.w;
}

// ============================================================================
// 8. CROSS-ATTN K RMSNORM (Hd=128, NO RoPE) + PACKED FP16 CROSS KV CACHE
//     From CohereAsrV2CrossAttention
//    Bindings: 0=u, 1=kv_in[T_enc,2048], 2=k_norm_w[128], 8=k_cache(u32), 9=v_cache(u32)
//    Uniforms: p0=T_enc, f0=eps
//    Grid: (T_enc, 8, 1), WG: (128, 1, 1)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn c2a_dec_cross_kv_pack(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let t = wg_id.x;
    let h = wg_id.y;
    let d = local_id.x;
    if (t >= u.p0 || h >= 8u) { return; }

    let p = t * 2048u;
    let kv = c_in0[p + h * 128u + d];
    let vv = c_in0[p + 1024u + h * 128u + d];

    l_dot[d] = kv * kv;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s >>= 1u) {
        if (d < s) { l_dot[d] += l_dot[d + s]; }
        workgroupBarrier();
    }

    let kn = kv * inverseSqrt(l_dot[0] * (1.0 / 128.0) + u.f0) * c_in1[d];
    l_tmp[d] = kn;
    l_tmp2[d] = vv;
    workgroupBarrier();

    if (d < 64u) {
        let dst = (t * 8u + h) * 64u + d;
        c_u_out0[dst] = pack2x16float(vec2<f32>(l_tmp[d * 2u], l_tmp[d * 2u + 1u]));
        c_u_out1[dst] = pack2x16float(vec2<f32>(l_tmp2[d * 2u], l_tmp2[d * 2u + 1u]));
    }
}

// ============================================================================
// 9. DECODER SELF-ATTN Q/K RMSNORM + NEOX RoPE (theta=10000) + PACKED FP16 KV CACHE
//     From CohereAsrV2Attention and CohereAsrV2RotaryEmbedding
//    Bindings: 0=u, 1=qkv[B,2048], 2=q_norm_w[128], 3=k_norm_w[128],
//              5=tok_pos[B], 4=q_out[B,1024], 8=k_cache(u32), 9=v_cache(u32)
//    Uniforms: p0=B_total, f0=eps
//    Grid: (B_total, 12, 1), WG: (128, 1, 1) (wg_y 0..7 = Q, 8..11 = K/V)
// ============================================================================
@compute @workgroup_size(128, 1, 1)
fn c2a_dec_qk_norm_rope_kv(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let t = wg_id.x;
    let h = wg_id.y;
    let d = local_id.x;
    if (t >= u.p0 || h >= 12u) { return; }

    let pos = c_u_in0[t];
    let qkv_t = t * 2048u;
    let is_k = h >= 8u;
    let kh = select(0u, h - 8u, is_k);

    var v_in: f32;
    var nw: f32;
    if (!is_k) {
        v_in = c_in0[qkv_t + h * 128u + d];
        nw = c_in1[d];
    } else {
        v_in = c_in0[qkv_t + 1024u + kh * 128u + d];
        nw = c_in2[d];
    }

    l_dot[d] = v_in * v_in;
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s >>= 1u) {
        if (d < s) { l_dot[d] += l_dot[d + s]; }
        workgroupBarrier();
    }

    l_tmp[d] = v_in * inverseSqrt(l_dot[0] * (1.0 / 128.0) + u.f0) * nw;
    workgroupBarrier();

    let ic = d & 63u;
    let angle = f32(pos) * DEC_ROPE_INV_FREQ[ic];
    let sn = sin(angle);
    let cs = cos(angle);
    let x0 = l_tmp[ic];
    let x1 = l_tmp[ic + 64u];
    let out_v = select(x0 * sn + x1 * cs, x0 * cs - x1 * sn, d < 64u);

    if (!is_k) {
        c_out0[t * 1024u + h * 128u + d] = out_v;
    } else {
        let vv = c_in0[qkv_t + 1536u + kh * 128u + d];
        workgroupBarrier(); // ensure all threads finished reading l_tmp before overwriting!
        l_tmp[d] = out_v;
        l_tmp2[d] = vv;
        workgroupBarrier();
        if (d < 64u) {
            let dst = (pos * 4u + kh) * 64u + d;
            c_u_out0[dst] = pack2x16float(vec2<f32>(l_tmp[d * 2u], l_tmp[d * 2u + 1u]));
            c_u_out1[dst] = pack2x16float(vec2<f32>(l_tmp2[d * 2u], l_tmp2[d * 2u + 1u]));
        }
    }
}

// ============================================================================
// 10. DECODER SELF-ATTN CAUSAL GQA-2 (8 Q / 4 KV, Hd=128) — 16x16 SPLIT-KV
//     From CohereAsrV2Attention
//     Bindings: 0=u, 1=q_in[B,1024], 5=k_cache(read), 6=v_cache(read),
//               7=tok_pos[B], 4=out[B,1024]
//     Uniforms: p0=B_total, p1=max_kv_len (uniform loop bound >= max(tok_pos)+1)
//     Grid: (B_total, 8, 1), WG: (256, 1, 1) (16 splits x 16 lanes, 9.1 KiB LDS)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn c2a_dec_self_attn_gqa2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let t = wg_id.x;
    let h = wg_id.y;        // 0..7 Q head
    let lid = local_id.x;   // 0..255
    if (t >= u.p0 || h >= 8u) { return; }

    let kh = h >> 1u;       // 0..3 KV head (GQA-2)
    let split = lid >> 4u;  // 0..15
    let lane = lid & 15u;   // 0..15 (owns 8 dims = 4 packed FP16 u32 words)
    let kv_len = c_u_in2[t] + 1u;

    let scale = 0.08838834764831845; // 1 / sqrt(128)
    let qb = t * 1024u + h * 128u + lane * 8u;
    let q0 = vec4<f32>(c_in0[qb + 0u], c_in0[qb + 1u], c_in0[qb + 2u], c_in0[qb + 3u]) * scale;
    let q1 = vec4<f32>(c_in0[qb + 4u], c_in0[qb + 5u], c_in0[qb + 6u], c_in0[qb + 7u]) * scale;

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < u.p1; k0 += 16u) {
        let k = k0 + split;
        var part: f32 = 0.0;
        var v0 = vec4<f32>(0.0);
        var v1 = vec4<f32>(0.0);
        if (k < kv_len) {
            let koff = (k * 4u + kh) * 64u + lane * 4u;
            let k01 = unpack2x16float(c_u_in0[koff + 0u]);
            let k23 = unpack2x16float(c_u_in0[koff + 1u]);
            let k45 = unpack2x16float(c_u_in0[koff + 2u]);
            let k67 = unpack2x16float(c_u_in0[koff + 3u]);
            part = dot(q0, vec4<f32>(k01, k23)) + dot(q1, vec4<f32>(k45, k67));

            let v01 = unpack2x16float(c_u_in1[koff + 0u]);
            let v23 = unpack2x16float(c_u_in1[koff + 1u]);
            let v45 = unpack2x16float(c_u_in1[koff + 2u]);
            let v67 = unpack2x16float(c_u_in1[koff + 3u]);
            v0 = vec4<f32>(v01, v23);
            v1 = vec4<f32>(v45, v67);
        }

        l_dot[lid] = part;
        workgroupBarrier();
        if (lane < 8u) { l_dot[lid] += l_dot[lid + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { l_dot[lid] += l_dot[lid + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { l_dot[lid] += l_dot[lid + 2u]; }
        workgroupBarrier();

        if (k < kv_len) {
            let s = l_dot[split * 16u] + l_dot[split * 16u + 1u];
            if (s > m) {
                let al = exp(m - s);
                m = s;
                l = l * al + 1.0;
                o0 = o0 * al + v0;
                o1 = o1 * al + v1;
            } else {
                let p = exp(s - m);
                l += p;
                o0 += p * v0;
                o1 += p * v1;
            }
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        l_m[split] = m;
        l_l[split] = l;
    }
    let ob = split * 128u + lane * 8u;
    l_o[ob + 0u] = o0.x; l_o[ob + 1u] = o0.y; l_o[ob + 2u] = o0.z; l_o[ob + 3u] = o0.w;
    l_o[ob + 4u] = o1.x; l_o[ob + 5u] = o1.y; l_o[ob + 6u] = o1.z; l_o[ob + 7u] = o1.w;
    workgroupBarrier();

    if (lid < 128u) {
        var mg: f32 = -1e30;
        for (var w: u32 = 0u; w < 16u; w++) {
            if (l_l[w] > 0.0 && l_m[w] > mg) { mg = l_m[w]; }
        }
        var lg: f32 = 0.0;
        var og: f32 = 0.0;
        for (var w: u32 = 0u; w < 16u; w++) {
            let lw = l_l[w];
            if (lw > 0.0) {
                let wt = exp(l_m[w] - mg);
                lg += lw * wt;
                og += l_o[w * 128u + lid] * wt;
            }
        }
        c_out0[t * 1024u + h * 128u + lid] = select(0.0, og / lg, lg > 0.0);
    }
}

// ============================================================================
// 11. FUSED DECODER CROSS-ATTN: Q RMSNORM + 16x16 SPLIT-KV ATTENTION (Hd=128)
//     From CohereAsrV2CrossAttention
//     Bindings: 0=u, 1=q_in[B,1024], 2=q_norm_w[128], 5=k_cache(read),
//               6=v_cache(read), 4=out[B,1024]
//     Uniforms: p0=B_total, p1=T_enc, f0=eps
//     Grid: (B_total, 8, 1), WG: (256, 1, 1) (16 splits x 16 lanes, 9.6 KiB LDS)
// ============================================================================
@compute @workgroup_size(256, 1, 1)
fn c2a_dec_cross_qnorm_attn(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>
) {
    let t = wg_id.x;
    let h = wg_id.y;        // 0..7
    let lid = local_id.x;   // 0..255
    if (t >= u.p0 || h >= 8u) { return; }

    let T_enc = u.p1;
    let scale = 0.08838834764831845; // 1 / sqrt(128)

    // Step 1: Q per-head RMSNorm across 128 dims into l_tmp[128]
    var qraw: f32 = 0.0;
    if (lid < 128u) {
        qraw = c_in0[t * 1024u + h * 128u + lid];
        l_dot[lid] = qraw * qraw;
    }
    workgroupBarrier();
    for (var s: u32 = 64u; s > 0u; s >>= 1u) {
        if (lid < s) { l_dot[lid] += l_dot[lid + s]; }
        workgroupBarrier();
    }
    if (lid < 128u) {
        let inv = inverseSqrt(l_dot[0] * (1.0 / 128.0) + u.f0) * scale;
        l_tmp[lid] = qraw * c_in1[lid] * inv;
    }
    workgroupBarrier();

    // Step 2: 16x16 split-KV online softmax over [0 .. T_enc-1]
    let split = lid >> 4u;  // 0..15
    let lane = lid & 15u;   // 0..15
    let d0 = lane * 8u;
    let q0 = vec4<f32>(l_tmp[d0 + 0u], l_tmp[d0 + 1u], l_tmp[d0 + 2u], l_tmp[d0 + 3u]);
    let q1 = vec4<f32>(l_tmp[d0 + 4u], l_tmp[d0 + 5u], l_tmp[d0 + 6u], l_tmp[d0 + 7u]);

    var m: f32 = -1e30;
    var l: f32 = 0.0;
    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);

    for (var k0: u32 = 0u; k0 < T_enc; k0 += 16u) {
        let k = k0 + split;
        var part: f32 = 0.0;
        var v0 = vec4<f32>(0.0);
        var v1 = vec4<f32>(0.0);
        if (k < T_enc) {
            let koff = (k * 8u + h) * 64u + lane * 4u;
            let k01 = unpack2x16float(c_u_in0[koff + 0u]);
            let k23 = unpack2x16float(c_u_in0[koff + 1u]);
            let k45 = unpack2x16float(c_u_in0[koff + 2u]);
            let k67 = unpack2x16float(c_u_in0[koff + 3u]);
            part = dot(q0, vec4<f32>(k01, k23)) + dot(q1, vec4<f32>(k45, k67));

            let v01 = unpack2x16float(c_u_in1[koff + 0u]);
            let v23 = unpack2x16float(c_u_in1[koff + 1u]);
            let v45 = unpack2x16float(c_u_in1[koff + 2u]);
            let v67 = unpack2x16float(c_u_in1[koff + 3u]);
            v0 = vec4<f32>(v01, v23);
            v1 = vec4<f32>(v45, v67);
        }

        l_dot[lid] = part;
        workgroupBarrier();
        if (lane < 8u) { l_dot[lid] += l_dot[lid + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { l_dot[lid] += l_dot[lid + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { l_dot[lid] += l_dot[lid + 2u]; }
        workgroupBarrier();

        if (k < T_enc) {
            let s = l_dot[split * 16u] + l_dot[split * 16u + 1u];
            if (s > m) {
                let al = exp(m - s);
                m = s;
                l = l * al + 1.0;
                o0 = o0 * al + v0;
                o1 = o1 * al + v1;
            } else {
                let p = exp(s - m);
                l += p;
                o0 += p * v0;
                o1 += p * v1;
            }
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        l_m[split] = m;
        l_l[split] = l;
    }
    let ob = split * 128u + lane * 8u;
    l_o[ob + 0u] = o0.x; l_o[ob + 1u] = o0.y; l_o[ob + 2u] = o0.z; l_o[ob + 3u] = o0.w;
    l_o[ob + 4u] = o1.x; l_o[ob + 5u] = o1.y; l_o[ob + 6u] = o1.z; l_o[ob + 7u] = o1.w;
    workgroupBarrier();

    if (lid < 128u) {
        var mg: f32 = -1e30;
        for (var w: u32 = 0u; w < 16u; w++) {
            if (l_l[w] > 0.0 && l_m[w] > mg) { mg = l_m[w]; }
        }
        var lg: f32 = 0.0;
        var og: f32 = 0.0;
        for (var w: u32 = 0u; w < 16u; w++) {
            let lw = l_l[w];
            if (lw > 0.0) {
                let wt = exp(l_m[w] - mg);
                lg += lw * wt;
                og += l_o[w * 128u + lid] * wt;
            }
        }
        c_out0[t * 1024u + h * 128u + lid] = select(0.0, og / lg, lg > 0.0);
    }
}

// ============================================================================
// 11. Aux CTC Alignment Helpers: In-Pass F32 Copy & Row LogSoftmax Gather
//     From CohereAsrV2EncoderCTCHead
// ============================================================================

// Copy u.p0 floats from c_in0[u.p1 + idx] -> c_out0[u.p2 + idx] without breaking compute pass.
@compute @workgroup_size(256, 1, 1)
fn c2a_copy_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < u.p0) {
        c_out0[u.p2 + idx] = c_in0[u.p1 + idx];
    }
}

// Per-frame row log-softmax over vocab_raw (u.p0=14965, row stride u.p1=14976),
// gathering only u.p2 (U <= 512) unique CTC class log-probs into c_out0[(u.p3 + t) * u.p2 + j].
// Bindings: c_in0 = d_ctc_logits [tileM, 14976], c_u_in0 = d_ctc_cls [U], c_out0 = d_ctc_out [T_enc * U].
var<workgroup> l_ctc_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn c2a_ctc_gather_logsoftmax(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let t         = wid.x;
    let lid       = lid_v.x;
    let vocab_raw = u.p0;
    let vocab_pad = u.p1;
    let n_uniq    = u.p2;
    let dst_row   = u.p3 + t;
    let row_base  = t * vocab_pad;

    // 1. Row max over [0 .. vocab_raw)
    var mx: f32 = -1e30;
    var v: u32 = lid;
    while (v < vocab_raw) {
        let val = c_in0[row_base + v];
        if (val > mx) { mx = val; }
        v += 256u;
    }
    l_ctc_red[lid] = mx;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride && l_ctc_red[lid + stride] > l_ctc_red[lid]) {
            l_ctc_red[lid] = l_ctc_red[lid + stride];
        }
        workgroupBarrier();
    }
    let row_max = l_ctc_red[0];

    // 2. Row sum(exp(x - row_max)) over [0 .. vocab_raw)
    var sm: f32 = 0.0;
    v = lid;
    while (v < vocab_raw) {
        sm += exp(c_in0[row_base + v] - row_max);
        v += 256u;
    }
    l_ctc_red[lid] = sm;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            l_ctc_red[lid] += l_ctc_red[lid + stride];
        }
        workgroupBarrier();
    }
    let lse = row_max + log(max(l_ctc_red[0], 1e-30));

    // 3. Gather only the U unique class log-probs for this frame
    var j: u32 = lid;
    while (j < n_uniq) {
        let cid = c_u_in0[j];
        c_out0[dst_row * n_uniq + j] = c_in0[row_base + cid] - lse;
        j += 256u;
    }
}

