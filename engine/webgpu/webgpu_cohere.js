// ============================================================================
// WebGpuCohereEngine — Portable WebGPU Compute Engine for Cohere Transcribe 2 Nano
// - Core WGSL 1.0 (works on AMD, NVIDIA, Apple Silicon, Intel iGPU — no subgroups/f16 req)
// - Supports Q4F (4.5 bpw), Q8F (8.5 bpw), and Q4F and Q8F tensors side by side
// - Zero runtime GPUBuffer / GPUBindGroup allocations (dynamic uniform ring buffer)
// - Single GPUCommandEncoder + single queue.submit() per encodeMel / decodeStep
// - Speculative parallel prefix verification + locked-prefix forcing + cleanMode toggle
// - GPU argmax + step-0 tok0Prob / tok0Entropy (only 16 B/token readback!)
// ============================================================================
// The model's calculations follow Cohere's model code in Hugging Face Transformers (Apache 2.0):
// https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere_asr_v2/modeling_cohere_asr_v2.py
// "From" below names the class there.

const C2A_TOK_EOS      = 3;
const C2A_TOK_BOS      = 4;
const C2A_TOK_PNC      = 5;
const C2A_TOK_SOC      = 7;
const C2A_TOK_START    = 13764;
const C2A_TOK_JA       = 98;
const C2A_TOK_VERBATIM = 221;
const C2A_TOK_CLEAN    = 222;

const ENC_LAYERS  = 24;
const ENC_DIM     = 768;
const ENC_FF      = 2304;
const DEC_LAYERS  = 4;
const DEC_DIM     = 1024;
const DEC_FF      = 3072;
const VOCAB_SIZE  = 16384;
const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const MAX_UNIFORM_SLOTS = 1536; // Supports fused encode+prefill AND 16-step GPU-chained AR decode in ONE submit!

function alignUp(v, a = 256) {
    return (v + a - 1) & ~(a - 1);
}

async function shaderCode(name) {
    const url = new URL(`./${name}`, import.meta.url);
    const r = await fetch(url);
    if (!r.ok) throw new Error(`Failed to fetch ${url}: ${r.status}`);
    return r.text();
}

export class WebGpuCohereEngine {
    constructor(device) {
        this.device = device;
        this._buffers = [];
        this._destroyed = false;
        this.lastEncMs = 0;
        this.tier = 'core-wgsl';
        this._prevTickHitEosInPre = false;
    }

    _trackBuf(buf) {
        this._buffers.push(buf);
        return buf;
    }

    _createBuf(size, usage) {
        const aligned = Math.max(16, alignUp(size, 16));
        return this._trackBuf(this.device.createBuffer({ size: aligned, usage }));
    }

    static async create(device, manifest, shardArrayBuffers) {
        const eng = new WebGpuCohereEngine(device);

        eng.rmsEps = manifest.hparams.rms_eps;
        eng.maxMelFrames = 3600;
        eng.maxT1 = Math.floor((eng.maxMelFrames + 1) / 2);
        eng.maxT2 = Math.floor((eng.maxT1 + 1) / 2);
        eng.maxEnc = Math.floor((eng.maxT2 + 1) / 2);
        eng.maxDecCtx = 512;

        // 1. Load & compile WGSL shader modules
        const [commonCode, cohereCode] = await Promise.all([shaderCode('shaders_common.wgsl'), shaderCode('shaders_cohere.wgsl')]);
        const modCommon = device.createShaderModule({ label: 'c2a_common', code: commonCode });
        const modCohere = device.createShaderModule({ label: 'c2a_cohere', code: cohereCode });

        // Check compilation diagnostics immediately for clean error reporting
        for (const [label, mod] of [['shaders_common.wgsl', modCommon], ['shaders_cohere.wgsl', modCohere]]) {
            if (typeof mod.getCompilationInfo === 'function') {
                const info = await mod.getCompilationInfo();
                const errs = info.messages.filter(m => m.type === 'error');
                if (errs.length > 0) {
                    const msg = errs.map(e => `${label}:${e.lineNum}:${e.linePos}: ${e.message}`).join('\n');
                    throw new Error(`WGSL compilation error:\n${msg}`);
                }
            }
        }

        // 2. Upload weight shards (<= 60 MiB each -> strictly below 128 MiB portable limit!)
        eng.shardBufs = shardArrayBuffers.map((ab, idx) => {
            const u8 = ab instanceof Uint8Array ? ab : new Uint8Array(ab);
            const bufSize = Math.max(256, alignUp(u8.byteLength, 256));
            const buf = eng._trackBuf(device.createBuffer({
                label: `shard_${idx}`,
                size: bufSize,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            }));
            // writeBuffer requires 4-byte multiple size
            const writeLen = (u8.byteLength + 3) & ~3;
            if (writeLen === u8.byteLength) {
                device.queue.writeBuffer(buf, 0, u8.buffer, u8.byteOffset, u8.byteLength);
            } else {
                const padded = new Uint8Array(writeLen);
                padded.set(u8);
                device.queue.writeBuffer(buf, 0, padded);
            }
            return buf;
        });

        const tensors = new Map(manifest.tensors.map((t) => [t.name, t]));
        const getBinding = (name) => {
            const desc = tensors.get(name);
            if (!desc) throw new Error(`WebGpuCohereEngine: missing tensor ${name}`);
            if ((desc.offset & 255) !== 0) throw new Error(`Tensor ${name} is not 256-byte aligned`);
            return {
                binding: { buffer: eng.shardBufs[desc.shard], offset: desc.offset, size: Math.max(16, alignUp(desc.nbytes, 4)) },
                dtype: desc.dtype,
            };
        };

        // 3. Allocate pre-sized GPU scratch, KV caches, dynamic uniforms, and readback staging
        const STORAGE_RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

        eng.uBuf = eng._trackBuf(device.createBuffer({
            label: 'uniform_ring',
            size: MAX_UNIFORM_SLOTS * UNIFORM_STRIDE,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }));
        eng.uArrayBuf = new ArrayBuffer(MAX_UNIFORM_SLOTS * UNIFORM_STRIDE);
        eng.uDataU32 = new Uint32Array(eng.uArrayBuf);
        eng.uDataF32 = new Float32Array(eng.uArrayBuf);
        eng.uSlot = 0;

        eng.dummyBias = eng._createBuf(256, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);

        eng.d_mel      = eng._createBuf(eng.maxMelFrames * 128 * 4, STORAGE_RW);
        // +64 row padding on GEMM output buffers keeps direct 16x16 WMMA stores strictly in-bounds
        eng.d_sub_a    = eng._createBuf(Math.max(eng.maxT1 * 64 * 256, (eng.maxEnc + 64) * DEC_DIM) * 4, STORAGE_RW);
        eng.d_sub_b    = eng._createBuf(Math.max(eng.maxT2 * 32 * 256, (eng.maxEnc + 64) * ENC_FF) * 4, STORAGE_RW);
        eng.d_enc_x    = eng._createBuf((eng.maxEnc + 64) * ENC_DIM * 4, STORAGE_RW);
        eng.d_enc_big  = eng._createBuf((eng.maxEnc + 64) * (ENC_FF * 2) * 4, STORAGE_RW);

        // FP16-packed (u32) KV caches
        const crossKvBytes = eng.maxEnc * 8 * 64 * 4;       // [maxEnc, 8, 128] FP16
        const selfKvBytes  = eng.maxDecCtx * 4 * 64 * 4;    // [maxDecCtx, 4, 128] FP16
        eng.d_cross_k = [];
        eng.d_cross_v = [];
        eng.d_self_k  = [];
        eng.d_self_v  = [];
        for (let l = 0; l < DEC_LAYERS; l++) {
            eng.d_cross_k.push(eng._createBuf(crossKvBytes, STORAGE_RW));
            eng.d_cross_v.push(eng._createBuf(crossKvBytes, STORAGE_RW));
            eng.d_self_k.push(eng._createBuf(selfKvBytes, STORAGE_RW));
            eng.d_self_v.push(eng._createBuf(selfKvBytes, STORAGE_RW));
        }

        eng.d_dec_x     = eng._createBuf((eng.maxDecCtx + 64) * DEC_DIM * 4, STORAGE_RW);
        eng.d_dec_norm  = eng._createBuf((eng.maxDecCtx + 64) * DEC_FF * 4, STORAGE_RW);
        eng.d_dec_q     = eng._createBuf((eng.maxDecCtx + 64) * DEC_DIM * 4, STORAGE_RW);
        eng.d_dec_big   = eng._createBuf((eng.maxDecCtx + 64) * (DEC_FF * 2) * 4, STORAGE_RW);
        eng.d_logits    = eng._createBuf((eng.maxDecCtx + 64) * VOCAB_SIZE * 4, STORAGE_RW);

        eng.d_tok_ids   = eng._createBuf(eng.maxDecCtx * 4, STORAGE_RW);
        eng.d_tok_pos   = eng._createBuf(eng.maxDecCtx * 4, STORAGE_RW);
        eng.d_out_stats = eng._createBuf(eng.maxDecCtx * 16, STORAGE_RW);
        eng.stg_stats   = eng._trackBuf(device.createBuffer({
            label: 'stg_stats',
            size: eng.maxDecCtx * 16,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        }));

        eng.h_tok_ids = new Uint32Array(eng.maxDecCtx);
        eng.h_tok_pos = new Uint32Array(eng.maxDecCtx);

        // 4. Create explicit BindGroupLayouts & ComputePipelines
        const uEntry = {
            binding: 0,
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 },
        };
        const ro = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } });
        const rw = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } });

        const mkBgl = (label, entries) => device.createBindGroupLayout({ label, entries: [uEntry, ...entries] });
        const mkPipe = (label, bgl, module, entryPoint) => device.createComputePipeline({
            label,
            layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
            compute: { module, entryPoint },
        });

        const bglMatmul       = mkBgl('mm',       [ro(1), ro(2), rw(3), ro(4)]);
        const bglRmsNorm      = mkBgl('rmsnorm',  [ro(5), ro(6), rw(8)]);
        const bglSiluMul      = mkBgl('silumul',  [ro(12), rw(13)]);
        const bglArgmaxChain  = mkBgl('argchain', [ro(5), rw(9), rw(10), rw(11)]);
        const bglCohere3In1O  = mkBgl('c3i1o',    [ro(1), ro(2), ro(3), rw(4)]);
        const bglEncQkRope    = mkBgl('encqkr',   [ro(2), ro(3), rw(4)]);
        const bglEncAttn      = mkBgl('encattn',  [ro(10), rw(4)]);
        const bglEmbed        = mkBgl('embed',    [ro(5), ro(6), rw(4)]);
        const bglCrossKvPack  = mkBgl('ckvpack',  [ro(1), ro(2), rw(8), rw(9)]);
        const bglDecQkRopeKv  = mkBgl('decqkrkv', [ro(1), ro(2), ro(3), rw(4), ro(5), rw(8), rw(9)]);
        const bglDecSelfAttn  = mkBgl('decself',  [ro(1), rw(4), ro(5), ro(6), ro(7)]);
        const bglDecCrossAttn = mkBgl('deccross', [ro(1), ro(2), rw(4), ro(5), ro(6)]);
        const bglCopyF32      = mkBgl('copyf32',  [ro(1), rw(4)]);
        const bglCtcGather    = mkBgl('ctcgath',  [ro(1), ro(5), rw(4)]);

        eng._bglMatmul    = bglMatmul;
        eng._bglCopyF32   = bglCopyF32;
        eng._bglCtcGather = bglCtcGather;
        eng._ctc          = null;

        eng.pipes = {
            mm_q8f_gemv:     mkPipe('mm_q8f_gemv',     bglMatmul,       modCommon, 'matmul_q8f_gemv'),
            mm_q4f_gemv:     mkPipe('mm_q4f_gemv',     bglMatmul,       modCommon, 'matmul_q4f_gemv'),
            mm_q8f_gemm:     mkPipe('mm_q8f_gemm',     bglMatmul,       modCommon, 'matmul_q8f_gemm'),
            mm_q4f_gemm:     mkPipe('mm_q4f_gemm',     bglMatmul,       modCommon, 'matmul_q4f_gemm'),
            mm_q8f_gemm_m32: mkPipe('mm_q8f_gemm_m32', bglMatmul,       modCommon, 'matmul_q8f_gemm_m32'),
            mm_q4f_gemm_m32: mkPipe('mm_q4f_gemm_m32', bglMatmul,       modCommon, 'matmul_q4f_gemm_m32'),
            rmsnorm:            mkPipe('rmsnorm',            bglRmsNorm,      modCommon, 'rmsnorm'),
            silu_mul:           mkPipe('silu_mul',           bglSiluMul,      modCommon, 'silu_mul'),
            argmax_stats:       mkPipe('argmax_stats',       bglArgmaxChain,  modCommon, 'argmax_and_tok0_stats'),
            argmax_chain:       mkPipe('argmax_chain',       bglArgmaxChain,  modCommon, 'argmax_step_chain'),
            sub_c0:             mkPipe('sub_c0',             bglCohere3In1O,  modCohere, 'c2a_sub_c0_s2_silu'),
            sub_dw:             mkPipe('sub_dw',             bglCohere3In1O,  modCohere, 'c2a_sub_dw3_s2'),
            sub_pw:             mkPipe('sub_pw',             bglCohere3In1O,  modCohere, 'c2a_sub_pw1x1_silu'),
            sub_pw_wmma:        null,
            enc_qk_rope:        mkPipe('enc_qk_rope',        bglEncQkRope,    modCohere, 'c2a_enc_qk_norm_rope_hd96'),
            enc_attn:           mkPipe('enc_attn',           bglEncAttn,      modCohere, 'c2a_enc_attn_hd96'),
            enc_conv:           mkPipe('enc_conv',           bglCohere3In1O,  modCohere, 'c2a_conv_glu_dw9_silu'),
            embed_q8f:          mkPipe('embed_q8f',          bglEmbed,        modCohere, 'c2a_embed_q8f_k1024'),
            cross_kv_pack:      mkPipe('cross_kv_pack',      bglCrossKvPack,  modCohere, 'c2a_dec_cross_kv_pack'),
            dec_qk_rope_kv:     mkPipe('dec_qk_rope_kv',     bglDecQkRopeKv,  modCohere, 'c2a_dec_qk_norm_rope_kv'),
            dec_self_attn:      mkPipe('dec_self_attn',      bglDecSelfAttn,  modCohere, 'c2a_dec_self_attn_gqa2'),
            dec_cross_attn:     mkPipe('dec_cross_attn',     bglDecCrossAttn, modCohere, 'c2a_dec_cross_qnorm_attn'),
            copy_f32:           mkPipe('copy_f32',           bglCopyF32,      modCohere, 'c2a_copy_f32'),
            ctc_gather:         mkPipe('ctc_gather',         bglCtcGather,    modCohere, 'c2a_ctc_gather_logsoftmax'),
            mm_q4f_wmma:        null,
            mm_q4f_wmma_32:     null,
            mm_q4f_wmma_32_bk64: null,
            mm_q4f_swiglu_64:   null,
            mm_q4f_swiglu_32:   null,
            mm_q8f_wmma:        null,
            mm_q8f_wmma_32:     null,
        };

        // 4b. Optional Tier 1: Standard W3C subgroups fast kernels (zero-barrier GEMV, RMSNorm, Argmax)
        const hasF16 = device.features?.has('shader-f16') ?? false;
        const hasSubgroups = device.features?.has('subgroups') ?? false;
        const hasWmma = device.features?.has('chromium-experimental-subgroup-matrix') ?? false;

        if (hasSubgroups) {
            try {
                const subF16Code = await shaderCode('shaders_sub_f16.wgsl');
                device.pushErrorScope('validation');
                const modSubF16 = device.createShaderModule({ label: 'c2a_subgroups', code: subF16Code });
                let ok = true;
                if (typeof modSubF16.getCompilationInfo === 'function') {
                    const info = await modSubF16.getCompilationInfo();
                    if (info.messages.some(m => m.type === 'error')) ok = false;
                }
                let tier1 = null;
                if (ok) {
                    tier1 = {
                        mm_q8f_gemv:    mkPipe('mm_q8f_gemv_sg',    bglMatmul,      modSubF16, 'matmul_q8f_gemv_sg'),
                        mm_q4f_gemv:    mkPipe('mm_q4f_gemv_sg',    bglMatmul,      modSubF16, 'matmul_q4f_gemv_sg'),
                        rmsnorm:        mkPipe('rmsnorm_sg',        bglRmsNorm,     modSubF16, 'rmsnorm_sg'),
                        argmax_stats:   mkPipe('argmax_stats_sg',   bglArgmaxChain, modSubF16, 'argmax_and_tok0_stats_sg'),
                        argmax_chain:   mkPipe('argmax_chain_sg',   bglArgmaxChain, modSubF16, 'argmax_step_chain_sg'),
                    };
                }
                const valErr = await device.popErrorScope();
                if (!valErr && tier1) {
                    Object.assign(eng.pipes, tier1);
                    eng.tier = 'subgroups';
                }
            } catch (_) {
                // Keep portable Core WGSL 1.0 fallback
            }
        }

        // 4c. Optional Tier 2: Hardware WMMA 16x16x16 f16->f32 tensor cores (chromium-experimental-subgroup-matrix)
        if (hasF16 && hasSubgroups && hasWmma) {
            try {
                const wmmaCode = await shaderCode('shaders_wmma.wgsl');
                const splitMarker = '// --- SUBSAMPLER_WMMA ---';
                const [wmmaMainCode, wmmaSubCode] = wmmaCode.split(splitMarker);

                device.pushErrorScope('validation');
                const modWmma = device.createShaderModule({ label: 'c2a_wmma', code: wmmaMainCode });
                let ok = true;
                if (typeof modWmma.getCompilationInfo === 'function') {
                    const info = await modWmma.getCompilationInfo();
                    if (info.messages.some(m => m.type === 'error')) ok = false;
                }
                let tier2 = null;
                if (ok) {
                    tier2 = {
                        mm_q4f_wmma:         mkPipe('mm_q4f_wmma_64x64',    bglMatmul, modWmma, 'matmul_q4f_wmma_64x64'),
                        mm_q4f_wmma_32:      mkPipe('mm_q4f_wmma_32x32',    bglMatmul, modWmma, 'matmul_q4f_wmma_32x32'),
                        mm_q4f_wmma_32_bk64: mkPipe('mm_q4f_wmma_32_bk64',  bglMatmul, modWmma, 'matmul_q4f_wmma_32x32_bk64'),
                        mm_q4f_swiglu_64:    mkPipe('mm_q4f_swiglu_64x32',  bglMatmul, modWmma, 'matmul_q4f_wmma_swiglu_64x32'),
                        mm_q4f_swiglu_32:    mkPipe('mm_q4f_swiglu_32x32',  bglMatmul, modWmma, 'matmul_q4f_wmma_swiglu_32x32'),
                        mm_q8f_wmma:         mkPipe('mm_q8f_wmma_64x64',    bglMatmul, modWmma, 'matmul_q8f_wmma_64x64'),
                        mm_q8f_wmma_32:      mkPipe('mm_q8f_wmma_32x32',    bglMatmul, modWmma, 'matmul_q8f_wmma_32x32'),
                    };
                }
                const valErr = await device.popErrorScope();
                if (!valErr && tier2) {
                    Object.assign(eng.pipes, tier2);
                    eng.tier = 'wmma-f16';

                    device.pushErrorScope('validation');
                    const modWmmaSub = device.createShaderModule({ label: 'c2a_wmma_sub', code: wmmaSubCode });
                    let subOk = true;
                    if (typeof modWmmaSub.getCompilationInfo === 'function') {
                        const info = await modWmmaSub.getCompilationInfo();
                        if (info.messages.some(m => m.type === 'error')) subOk = false;
                    }
                    let subPipe = null;
                    if (subOk) {
                        subPipe = mkPipe('sub_pw_wmma', bglCohere3In1O, modWmmaSub, 'c2a_sub_pw1x1_silu_wmma');
                    }
                    const subErr = await device.popErrorScope();
                    if (!subErr && subPipe) {
                        eng.pipes.sub_pw_wmma = subPipe;
                    }
                }
            } catch (_) {
                // Keep Tier 1 f16-subgroups or Tier 0 Core WGSL 1.0 fallback
            }
        }

        // 5. Pre-create ALL static GPUBindGroups once -> ZERO allocations at runtime!
        const uRes = { buffer: eng.uBuf, offset: 0, size: 32 };
        const bufRes = (b) => (b && b.buffer ? b : { buffer: b });
        const mkBg = (layout, entries) => device.createBindGroup({
            layout,
            entries: [{ binding: 0, resource: uRes }, ...entries.map(([binding, res]) => ({ binding, resource: bufRes(res) }))],
        });

        const mkMm = (wDesc, xBuf, yBuf, biasDesc = null) => ({
            dtype: wDesc.dtype,
            hasBias: biasDesc ? 1 : 0,
            bg: mkBg(bglMatmul, [
                [1, wDesc.binding],
                [2, xBuf],
                [3, yBuf],
                [4, biasDesc ? biasDesc.binding : eng.dummyBias],
            ]),
        });

        // Subsampler bindings
        const sub_c0_w  = getBinding('sub.c0.w');
        const sub_c0_b  = getBinding('sub.c0.b');
        const sub_dw2_w = getBinding('sub.dw2.w');
        const sub_dw2_b = getBinding('sub.dw2.b');
        const sub_pw3_w = getBinding('sub.pw3.w');
        const sub_pw3_b = getBinding('sub.pw3.b');
        const sub_dw5_w = getBinding('sub.dw5.w');
        const sub_dw5_b = getBinding('sub.dw5.b');
        const sub_pw6_w = getBinding('sub.pw6.w');
        const sub_pw6_b = getBinding('sub.pw6.b');
        const sub_lin_w = getBinding('sub.lin.w');
        const sub_lin_b = getBinding('sub.lin.b');

        eng.bg = {
            sub_c0:  mkBg(bglCohere3In1O, [[1, eng.d_mel],   [2, sub_c0_w.binding],  [3, sub_c0_b.binding],  [4, eng.d_sub_a]]),
            sub_dw2: mkBg(bglCohere3In1O, [[1, eng.d_sub_a], [2, sub_dw2_w.binding], [3, sub_dw2_b.binding], [4, eng.d_sub_b]]),
            sub_pw3: mkBg(bglCohere3In1O, [[1, eng.d_sub_b], [2, sub_pw3_w.binding], [3, sub_pw3_b.binding], [4, eng.d_sub_a]]),
            sub_dw5: mkBg(bglCohere3In1O, [[1, eng.d_sub_a], [2, sub_dw5_w.binding], [3, sub_dw5_b.binding], [4, eng.d_sub_b]]),
            sub_pw6: mkBg(bglCohere3In1O, [[1, eng.d_sub_b], [2, sub_pw6_w.binding], [3, sub_pw6_b.binding], [4, eng.d_sub_a]]),
            sub_lin: mkMm(sub_lin_w, eng.d_sub_a, eng.d_enc_x, sub_lin_b),
            enc_silu: mkBg(bglSiluMul, [[12, eng.d_enc_big], [13, eng.d_sub_b]]),
            enc_attn: mkBg(bglEncAttn, [[10, eng.d_enc_big], [4, eng.d_sub_b]]),
            enc_layers: [],
            dec_layers: [],
            dec_silu: mkBg(bglSiluMul, [[12, eng.d_dec_big], [13, eng.d_dec_norm]]),
            argmax_chain: mkBg(bglArgmaxChain, [
                [5, eng.d_logits], [9, eng.d_out_stats], [10, eng.d_tok_ids], [11, eng.d_tok_pos],
            ]),
        };

        // 24 Encoder layers
        for (let l = 0; l < ENC_LAYERS; l++) {
            const p = `enc.${l}`;
            const norm_ff1   = getBinding(`${p}.norm_ff1.w`);
            const ff1_gu_w   = getBinding(`${p}.ff1_gu.w`);
            const ff1_gu_b   = getBinding(`${p}.ff1_gu.b`);
            const ff1_dn_w   = getBinding(`${p}.ff1_down.w`);
            const ff1_dn_b   = getBinding(`${p}.ff1_down.b`);
            const norm_attn  = getBinding(`${p}.norm_attn.w`);
            const attn_qkv_w = getBinding(`${p}.attn_qkv.w`);
            const q_norm     = getBinding(`${p}.q_norm.w`);
            const k_norm     = getBinding(`${p}.k_norm.w`);
            const attn_o_w   = getBinding(`${p}.attn_o.w`);
            const attn_o_b   = getBinding(`${p}.attn_o.b`);
            const norm_conv  = getBinding(`${p}.norm_conv.w`);
            const pw1_w      = getBinding(`${p}.conv_pw1.w`);
            const pw1_b      = getBinding(`${p}.conv_pw1.b`);
            const dw_w       = getBinding(`${p}.conv_dw.w`);
            const dw_b       = getBinding(`${p}.conv_dw.b`);
            const pw2_w      = getBinding(`${p}.conv_pw2.w`);
            const pw2_b      = getBinding(`${p}.conv_pw2.b`);
            const norm_ff2   = getBinding(`${p}.norm_ff2.w`);
            const ff2_gu_w   = getBinding(`${p}.ff2_gu.w`);
            const ff2_gu_b   = getBinding(`${p}.ff2_gu.b`);
            const ff2_dn_w   = getBinding(`${p}.ff2_down.w`);
            const ff2_dn_b   = getBinding(`${p}.ff2_down.b`);

            eng.bg.enc_layers.push({
                norm_ff1:      mkBg(bglRmsNorm, [[5, eng.d_enc_x], [6, norm_ff1.binding], [8, eng.d_sub_b]]),
                ff1_gu:        mkMm(ff1_gu_w, eng.d_sub_b,   eng.d_enc_big, ff1_gu_b),
                ff1_down:      mkMm(ff1_dn_w, eng.d_sub_b,   eng.d_enc_x,   ff1_dn_b),
                ff1_down_big:  mkMm(ff1_dn_w, eng.d_enc_big, eng.d_enc_x,   ff1_dn_b),
                norm_attn:     mkBg(bglRmsNorm, [[5, eng.d_enc_x], [6, norm_attn.binding], [8, eng.d_sub_b]]),
                attn_qkv:      mkMm(attn_qkv_w, eng.d_sub_b, eng.d_enc_big, null),
                qk_rope:       mkBg(bglEncQkRope, [[2, q_norm.binding], [3, k_norm.binding], [4, eng.d_enc_big]]),
                attn_o:        mkMm(attn_o_w, eng.d_sub_b, eng.d_enc_x, attn_o_b),
                norm_conv:     mkBg(bglRmsNorm, [[5, eng.d_enc_x], [6, norm_conv.binding], [8, eng.d_sub_b]]),
                conv_pw1:      mkMm(pw1_w, eng.d_sub_b, eng.d_enc_big, pw1_b),
                conv_mid:      mkBg(bglCohere3In1O, [[1, eng.d_enc_big], [2, dw_w.binding], [3, dw_b.binding], [4, eng.d_sub_b]]),
                conv_pw2:      mkMm(pw2_w, eng.d_sub_b, eng.d_enc_x, pw2_b),
                norm_ff2:      mkBg(bglRmsNorm, [[5, eng.d_enc_x], [6, norm_ff2.binding], [8, eng.d_sub_b]]),
                ff2_gu:        mkMm(ff2_gu_w, eng.d_sub_b,   eng.d_enc_big, ff2_gu_b),
                ff2_down:      mkMm(ff2_dn_w, eng.d_sub_b,   eng.d_enc_x,   ff2_dn_b),
                ff2_down_big:  mkMm(ff2_dn_w, eng.d_enc_big, eng.d_enc_x,   ff2_dn_b),
            });
        }

        // Encoder output norm + MM projector
        const enc_out_norm = getBinding('enc.out_norm.w');
        const mm_proj_w    = getBinding('mm_proj.w');
        eng.bg.enc_out_norm = mkBg(bglRmsNorm, [[5, eng.d_enc_x], [6, enc_out_norm.binding], [8, eng.d_sub_b]]);
        eng.bg.mm_proj      = mkMm(mm_proj_w, eng.d_sub_b, eng.d_sub_a, null);

        // Tied embedding + LM head
        const embed_w = getBinding('embed.w');
        eng.bg.embed = mkBg(bglEmbed, [[5, embed_w.binding], [6, eng.d_tok_ids], [4, eng.d_dec_x]]);

        const dec_final_norm = getBinding('dec.final_norm.w');
        eng.bg.dec_final_norm = mkBg(bglRmsNorm, [[5, eng.d_dec_x], [6, dec_final_norm.binding], [8, eng.d_dec_norm]]);
        eng.bg.lm_head        = mkMm(embed_w, eng.d_dec_norm, eng.d_logits, null);

        // 4 Decoder layers
        for (let l = 0; l < DEC_LAYERS; l++) {
            const p = `dec.${l}`;
            const input_ln     = getBinding(`${p}.input_ln.w`);
            const self_qkv_w   = getBinding(`${p}.self_qkv.w`);
            const self_q_norm  = getBinding(`${p}.self_q_norm.w`);
            const self_k_norm  = getBinding(`${p}.self_k_norm.w`);
            const self_o_w     = getBinding(`${p}.self_o.w`);
            const post_attn_ln = getBinding(`${p}.post_attn_ln.w`);
            const cross_kv_w   = getBinding(`${p}.cross_kv.w`);
            const cross_k_norm = getBinding(`${p}.cross_k_norm.w`);
            const cross_q_w    = getBinding(`${p}.cross_q.w`);
            const cross_q_norm = getBinding(`${p}.cross_q_norm.w`);
            const cross_o_w    = getBinding(`${p}.cross_o.w`);
            const final_ln     = getBinding(`${p}.final_ln.w`);
            const mlp_gu_w     = getBinding(`${p}.mlp_gu.w`);
            const mlp_down_w   = getBinding(`${p}.mlp_down.w`);

            eng.bg.dec_layers.push({
                // Cross-KV precompute (run during encodeMel!)
                cross_kv:      mkMm(cross_kv_w, eng.d_sub_a, eng.d_enc_big, null),
                cross_kv_pack: mkBg(bglCrossKvPack, [
                    [1, eng.d_enc_big], [2, cross_k_norm.binding], [8, eng.d_cross_k[l]], [9, eng.d_cross_v[l]],
                ]),
                // Self-Attention
                input_ln:      mkBg(bglRmsNorm, [[5, eng.d_dec_x], [6, input_ln.binding], [8, eng.d_dec_norm]]),
                self_qkv:      mkMm(self_qkv_w, eng.d_dec_norm, eng.d_dec_big, null),
                qk_rope_kv:    mkBg(bglDecQkRopeKv, [
                    [1, eng.d_dec_big], [2, self_q_norm.binding], [3, self_k_norm.binding],
                    [4, eng.d_dec_q], [5, eng.d_tok_pos], [8, eng.d_self_k[l]], [9, eng.d_self_v[l]],
                ]),
                self_attn:     mkBg(bglDecSelfAttn, [
                    [1, eng.d_dec_q], [4, eng.d_dec_norm],
                    [5, eng.d_self_k[l]], [6, eng.d_self_v[l]], [7, eng.d_tok_pos],
                ]),
                self_o:        mkMm(self_o_w, eng.d_dec_norm, eng.d_dec_x, null),
                // Cross-Attention
                post_attn_ln:  mkBg(bglRmsNorm, [[5, eng.d_dec_x], [6, post_attn_ln.binding], [8, eng.d_dec_norm]]),
                cross_q:       mkMm(cross_q_w, eng.d_dec_norm, eng.d_dec_q, null),
                cross_attn:    mkBg(bglDecCrossAttn, [
                    [1, eng.d_dec_q], [2, cross_q_norm.binding], [4, eng.d_dec_norm],
                    [5, eng.d_cross_k[l]], [6, eng.d_cross_v[l]],
                ]),
                cross_o:       mkMm(cross_o_w, eng.d_dec_norm, eng.d_dec_x, null),
                // SwiGLU MLP
                final_ln:      mkBg(bglRmsNorm, [[5, eng.d_dec_x], [6, final_ln.binding], [8, eng.d_dec_norm]]),
                mlp_gu:        mkMm(mlp_gu_w,   eng.d_dec_norm, eng.d_dec_big, null),
                mlp_down:      mkMm(mlp_down_w, eng.d_dec_norm, eng.d_dec_x,   null),
                mlp_down_big:  mkMm(mlp_down_w, eng.d_dec_big,  eng.d_dec_x,   null),
            });
        }

        return eng;
    }

    _pushU(p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, f0 = 0, f1 = 0) {
        const slot = this.uSlot++;
        if (slot >= MAX_UNIFORM_SLOTS) {
            throw new Error(`Uniform ring buffer overflow (${slot} >= ${MAX_UNIFORM_SLOTS})`);
        }
        const off = slot * 64; // 256 bytes / 4
        this.uDataU32[off + 0] = p0 >>> 0;
        this.uDataU32[off + 1] = p1 >>> 0;
        this.uDataU32[off + 2] = p2 >>> 0;
        this.uDataU32[off + 3] = p3 >>> 0;
        this.uDataU32[off + 4] = p4 >>> 0;
        this.uDataU32[off + 5] = p5 >>> 0;
        this.uDataF32[off + 6] = f0;
        this.uDataF32[off + 7] = f1;
        return slot * UNIFORM_STRIDE;
    }

    _flushUniforms() {
        if (this.uSlot > 0) {
            this.device.queue.writeBuffer(this.uBuf, 0, this.uDataU32, 0, this.uSlot * 64);
        }
    }

    _dispatchMatmul(pass, mm, N, K, M, mode, yStride) {
        const dynOff = this._pushU(N, K, M, mode, yStride, mm.hasBias, 0, 0);
        const isQ4 = (mm.dtype === 'q4f');
        if (M === 1) {
            pass.setPipeline(isQ4 ? this.pipes.mm_q4f_gemv : this.pipes.mm_q8f_gemv);
            pass.setBindGroup(0, mm.bg, [dynOff]);
            pass.dispatchWorkgroups((N + 7) >> 3, 1, 1);
        } else if (this.pipes.mm_q4f_wmma && (N & 63) === 0 && (K & 255) === 0) {
            if (isQ4 && N <= 1024 && K >= 1024 && M <= 80) {
                pass.setPipeline(this.pipes.mm_q4f_wmma_32_bk64);
                pass.setBindGroup(0, mm.bg, [dynOff]);
                pass.dispatchWorkgroups((N + 31) >> 5, (M + 31) >> 5, 1);
            } else if (isQ4 && (N <= 1024 || M <= 80)) {
                pass.setPipeline(this.pipes.mm_q4f_wmma_32);
                pass.setBindGroup(0, mm.bg, [dynOff]);
                pass.dispatchWorkgroups((N + 31) >> 5, (M + 31) >> 5, 1);
            } else if (!isQ4 && (N <= 1024 || M <= 80)) {
                pass.setPipeline(this.pipes.mm_q8f_wmma_32);
                pass.setBindGroup(0, mm.bg, [dynOff]);
                pass.dispatchWorkgroups((N + 31) >> 5, (M + 31) >> 5, 1);
            } else {
                pass.setPipeline(isQ4 ? this.pipes.mm_q4f_wmma : this.pipes.mm_q8f_wmma);
                pass.setBindGroup(0, mm.bg, [dynOff]);
                pass.dispatchWorkgroups((N + 63) >> 6, (M + 63) >> 6, 1);
            }
        } else if (M > 128 && N > 1024) {
            pass.setPipeline(isQ4 ? this.pipes.mm_q4f_gemm : this.pipes.mm_q8f_gemm);
            pass.setBindGroup(0, mm.bg, [dynOff]);
            pass.dispatchWorkgroups((N + 63) >> 6, (M + 63) >> 6, 1);
        } else {
            pass.setPipeline(isQ4 ? this.pipes.mm_q4f_gemm_m32 : this.pipes.mm_q8f_gemm_m32);
            pass.setBindGroup(0, mm.bg, [dynOff]);
            pass.dispatchWorkgroups((N + 63) >> 6, (M + 31) >> 5, 1);
        }
    }

    _dispatchSwiglu(pass, mmGu, H, K, M) {
        if (M <= 1 || mmGu.dtype !== 'q4f' || (H & 31) !== 0 || (K & 255) !== 0) {
            return false;
        }
        const pipe32 = this.pipes.mm_q4f_swiglu_32;
        const pipe64 = this.pipes.mm_q4f_swiglu_64;
        if (!pipe32) return false;

        const dynOff = this._pushU(H, K, M, 0, H, mmGu.hasBias, 0, 0);
        if (M <= 80) {
            pass.setPipeline(pipe32);
            pass.setBindGroup(0, mmGu.bg, [dynOff]);
            pass.dispatchWorkgroups(H >> 5, (M + 31) >> 5, 1);
        } else {
            pass.setPipeline(pipe64);
            pass.setBindGroup(0, mmGu.bg, [dynOff]);
            pass.dispatchWorkgroups(H >> 5, (M + 63) >> 6, 1);
        }
        return true;
    }

    // From CohereAsrV2RMSNorm
    _dispatchRmsNorm(pass, bg, K, B, rowOffset = 0) {
        const dynOff = this._pushU(K, B, rowOffset, 0, 0, 0, this.rmsEps, 0);
        pass.setPipeline(this.pipes.rmsnorm);
        pass.setBindGroup(0, bg, [dynOff]);
        pass.dispatchWorkgroups(B, 1, 1);
    }

    // From CohereAsrV2Encoder.forward
    _recordEncodeMel(pass, T0, T1, T2, T3) {
        // 1. Subsampler (3-stage Conv2D + Q8F/Q4F linear). From CohereAsrV2EncoderSubsamplingConv2D
        {
            const d0 = this._pushU(T0, T1);
            pass.setPipeline(this.pipes.sub_c0);
            pass.setBindGroup(0, this.bg.sub_c0, [d0]);
            pass.dispatchWorkgroups(T1, 64, 1);

            const d1 = this._pushU(T1, 64, T2, 32);
            pass.setPipeline(this.pipes.sub_dw);
            pass.setBindGroup(0, this.bg.sub_dw2, [d1]);
            pass.dispatchWorkgroups(T2, 32, 1);

            const subPwPipe = this.pipes.sub_pw_wmma || this.pipes.sub_pw;
            const npix2 = T2 * 32;
            const d2 = this._pushU(npix2);
            pass.setPipeline(subPwPipe);
            pass.setBindGroup(0, this.bg.sub_pw3, [d2]);
            pass.dispatchWorkgroups((npix2 + 63) >> 6, 4, 1);

            const d3 = this._pushU(T2, 32, T3, 16);
            pass.setPipeline(this.pipes.sub_dw);
            pass.setBindGroup(0, this.bg.sub_dw5, [d3]);
            pass.dispatchWorkgroups(T3, 16, 1);

            const npix3 = T3 * 16;
            const d4 = this._pushU(npix3);
            pass.setPipeline(subPwPipe);
            pass.setBindGroup(0, this.bg.sub_pw6, [d4]);
            pass.dispatchWorkgroups((npix3 + 63) >> 6, 4, 1);

            this._dispatchMatmul(pass, this.bg.sub_lin, ENC_DIM, 4096, T3, 0, ENC_DIM);
        }

        // 2. 24-Layer FastConformer Encoder. From CohereAsrV2EncoderBlock
        const siluGridX = ((ENC_FF >> 2) + 255) >> 8;
        const attnGridX = (T3 + 15) >> 4;
        const convGridY = (T3 + 31) >> 5;

        for (let l = 0; l < ENC_LAYERS; l++) {
            const L = this.bg.enc_layers[l];

            // 2a. Macaron FF1: x += 0.5 * down(silu(gate) * up). From CohereAsrV2EncoderFeedForward
            this._dispatchRmsNorm(pass, L.norm_ff1, ENC_DIM, T3);
            if (this._dispatchSwiglu(pass, L.ff1_gu, ENC_FF, ENC_DIM, T3)) {
                this._dispatchMatmul(pass, L.ff1_down_big, ENC_DIM, ENC_FF, T3, 4, ENC_DIM);
            } else {
                this._dispatchMatmul(pass, L.ff1_gu, ENC_FF * 2, ENC_DIM, T3, 0, ENC_FF * 2);
                const ds = this._pushU(ENC_FF, T3);
                pass.setPipeline(this.pipes.silu_mul);
                pass.setBindGroup(0, this.bg.enc_silu, [ds]);
                pass.dispatchWorkgroups(siluGridX, T3, 1);
                this._dispatchMatmul(pass, L.ff1_down, ENC_DIM, ENC_FF, T3, 4, ENC_DIM);
            }

            // 2b. Bidirectional Self-Attention (QK-Norm + NEOX RoPE + Tiled Online Softmax). From CohereAsrV2EncoderAttention
            this._dispatchRmsNorm(pass, L.norm_attn, ENC_DIM, T3);
            this._dispatchMatmul(pass, L.attn_qkv, ENC_DIM * 3, ENC_DIM, T3, 0, ENC_DIM * 3);
            {
                const dq = this._pushU(T3, 0, 0, 0, 0, 0, this.rmsEps, 0);
                pass.setPipeline(this.pipes.enc_qk_rope);
                pass.setBindGroup(0, L.qk_rope, [dq]);
                pass.dispatchWorkgroups(T3, 16, 1);

                const da = this._pushU(T3);
                pass.setPipeline(this.pipes.enc_attn);
                pass.setBindGroup(0, this.bg.enc_attn, [da]);
                pass.dispatchWorkgroups(attnGridX, 8, 1);
            }
            this._dispatchMatmul(pass, L.attn_o, ENC_DIM, ENC_DIM, T3, 1, ENC_DIM);

            // 2c. Convolution Module: pw1 -> GLU + DWConv1d(k=9, BN-folded) + SiLU -> pw2. From CohereAsrV2EncoderConvolutionModule
            this._dispatchRmsNorm(pass, L.norm_conv, ENC_DIM, T3);
            this._dispatchMatmul(pass, L.conv_pw1, ENC_DIM * 2, ENC_DIM, T3, 0, ENC_DIM * 2);
            {
                const dc = this._pushU(T3);
                pass.setPipeline(this.pipes.enc_conv);
                pass.setBindGroup(0, L.conv_mid, [dc]);
                pass.dispatchWorkgroups(12, convGridY, 1);
            }
            this._dispatchMatmul(pass, L.conv_pw2, ENC_DIM, ENC_DIM, T3, 1, ENC_DIM);

            // 2d. Macaron FF2: x += 0.5 * down(silu(gate) * up)
            this._dispatchRmsNorm(pass, L.norm_ff2, ENC_DIM, T3);
            if (this._dispatchSwiglu(pass, L.ff2_gu, ENC_FF, ENC_DIM, T3)) {
                this._dispatchMatmul(pass, L.ff2_down_big, ENC_DIM, ENC_FF, T3, 4, ENC_DIM);
            } else {
                this._dispatchMatmul(pass, L.ff2_gu, ENC_FF * 2, ENC_DIM, T3, 0, ENC_FF * 2);
                const ds = this._pushU(ENC_FF, T3);
                pass.setPipeline(this.pipes.silu_mul);
                pass.setBindGroup(0, this.bg.enc_silu, [ds]);
                pass.dispatchWorkgroups(siluGridX, T3, 1);
                this._dispatchMatmul(pass, L.ff2_down, ENC_DIM, ENC_FF, T3, 4, ENC_DIM);
            }

            if (this._ctc && l === this._ctc.ctcLayer) {
                const nFloats = T3 * ENC_DIM;
                const dc = this._pushU(nFloats, 0, 0);
                pass.setPipeline(this.pipes.copy_f32);
                pass.setBindGroup(0, this._ctc.bgSaveL8, [dc]);
                pass.dispatchWorkgroups((nFloats + 255) >> 8, 1, 1);
            }
        }

        // 3. Encoder Final RMSNorm + MM Projector (768 -> 1024). From CohereAsrV2MultiModalProjector
        this._dispatchRmsNorm(pass, this.bg.enc_out_norm, ENC_DIM, T3);

        this._dispatchMatmul(pass, this.bg.mm_proj, DEC_DIM, ENC_DIM, T3, 0, DEC_DIM);

        // 4. Precompute Cross-Attention FP16-packed K/V for all 4 decoder layers. From CohereAsrV2CrossAttention
        for (let l = 0; l < DEC_LAYERS; l++) {
            const DL = this.bg.dec_layers[l];
            this._dispatchMatmul(pass, DL.cross_kv, DEC_DIM * 2, DEC_DIM, T3, 0, DEC_DIM * 2);
            const dp = this._pushU(T3, 0, 0, 0, 0, 0, this.rmsEps, 0);
            pass.setPipeline(this.pipes.cross_kv_pack);
            pass.setBindGroup(0, DL.cross_kv_pack, [dp]);
            pass.dispatchWorkgroups(T3, 8, 1);
        }
    }

    async encodeMel(melF32, T_mel) {
        if (this._destroyed) throw new Error('WebGpuCohereEngine already destroyed');
        if (T_mel < 8 || T_mel > this.maxMelFrames) {
            throw new Error(`Invalid T_mel=${T_mel} (supported 8..${this.maxMelFrames})`);
        }

        const t0 = performance.now();
        const T0 = T_mel >>> 0;
        const T1 = (T0 + 1) >>> 1;
        const T2 = (T1 + 1) >>> 1;
        const T3 = (T2 + 1) >>> 1;
        if (T3 === 0 || T3 > this.maxEnc) throw new Error(`Invalid T_enc=${T3}`);

        // Upload mel frames [T0, 128]
        const melLen = T0 * 128;
        this.device.queue.writeBuffer(this.d_mel, 0, melF32.buffer, melF32.byteOffset, melLen * 4);

        this.uSlot = 0;
        const enc = this.device.createCommandEncoder({ label: 'c2a_encode' });
        const pass = enc.beginComputePass({ label: 'c2a_enc_pass' });

        this._recordEncodeMel(pass, T0, T1, T2, T3);
        pass.end();
        this._flushUniforms();
        this.device.queue.submit([enc.finish()]);
        await this.device.queue.onSubmittedWorkDone();

        this.lastEncMs = performance.now() - t0;
        return T3;
    }

    // From CohereAsrV2Decoder.forward and CohereAsrV2DecoderLayer
    _recordDecoderBody(pass, B, T_enc, maxKvLen, logitStartRow = 0) {
        // 1. Token embedding lookup
        const de = this._pushU(B);
        pass.setPipeline(this.pipes.embed_q8f);
        pass.setBindGroup(0, this.bg.embed, [de]);
        pass.dispatchWorkgroups(B, 4, 1);

        // 2. 4 Decoder Layers
        const decSiluGridX = ((DEC_FF >> 2) + 255) >> 8;
        for (let l = 0; l < DEC_LAYERS; l++) {
            const DL = this.bg.dec_layers[l];

            // Self-Attention (Causal GQA-2: 8Q / 4KV, Hd=128). From CohereAsrV2Attention
            this._dispatchRmsNorm(pass, DL.input_ln, DEC_DIM, B);
            this._dispatchMatmul(pass, DL.self_qkv, 2048, DEC_DIM, B, 0, 2048);
            const dq = this._pushU(B, 0, 0, 0, 0, 0, this.rmsEps, 0);
            pass.setPipeline(this.pipes.dec_qk_rope_kv);
            pass.setBindGroup(0, DL.qk_rope_kv, [dq]);
            pass.dispatchWorkgroups(B, 12, 1);

            const ds = this._pushU(B, maxKvLen);
            pass.setPipeline(this.pipes.dec_self_attn);
            pass.setBindGroup(0, DL.self_attn, [ds]);
            pass.dispatchWorkgroups(B, 8, 1);
            this._dispatchMatmul(pass, DL.self_o, DEC_DIM, DEC_DIM, B, 1, DEC_DIM);

            // Cross-Attention (8Q / 8KV, Hd=128). From CohereAsrV2CrossAttention
            this._dispatchRmsNorm(pass, DL.post_attn_ln, DEC_DIM, B);
            this._dispatchMatmul(pass, DL.cross_q, DEC_DIM, DEC_DIM, B, 0, DEC_DIM);
            const dc = this._pushU(B, T_enc, 0, 0, 0, 0, this.rmsEps, 0);
            pass.setPipeline(this.pipes.dec_cross_attn);
            pass.setBindGroup(0, DL.cross_attn, [dc]);
            pass.dispatchWorkgroups(B, 8, 1);
            this._dispatchMatmul(pass, DL.cross_o, DEC_DIM, DEC_DIM, B, 1, DEC_DIM);

            // SwiGLU MLP. From CohereAsrV2DecoderMLP
            this._dispatchRmsNorm(pass, DL.final_ln, DEC_DIM, B);
            if (this._dispatchSwiglu(pass, DL.mlp_gu, DEC_FF, DEC_DIM, B)) {
                this._dispatchMatmul(pass, DL.mlp_down_big, DEC_DIM, DEC_FF, B, 1, DEC_DIM);
            } else {
                this._dispatchMatmul(pass, DL.mlp_gu, DEC_FF * 2, DEC_DIM, B, 0, DEC_FF * 2);
                const dm = this._pushU(DEC_FF, B);
                pass.setPipeline(this.pipes.silu_mul);
                pass.setBindGroup(0, this.bg.dec_silu, [dm]);
                pass.dispatchWorkgroups(decSiluGridX, B, 1);
                this._dispatchMatmul(pass, DL.mlp_down, DEC_DIM, DEC_FF, B, 1, DEC_DIM);
            }
        }

        // 3. Final RMSNorm + Tied LM Head (only compute tail rows [logitStartRow .. B-1]!)
        const B_logits = B - logitStartRow;
        this._dispatchRmsNorm(pass, this.bg.dec_final_norm, DEC_DIM, B_logits, logitStartRow);
        this._dispatchMatmul(pass, this.bg.lm_head, VOCAB_SIZE, DEC_DIM, B_logits, 0, VOCAB_SIZE);
    }

    async _readStatsBuffer(count) {
        const statsBytes = count * 16;
        await this.stg_stats.mapAsync(GPUMapMode.READ, 0, statsBytes);
        const raw = this.stg_stats.getMappedRange(0, statsBytes);
        const u32 = new Uint32Array(raw);
        const f32 = new Float32Array(raw);
        const outToks = new Int32Array(count);
        const outProbs = new Float32Array(count);
        const outEnts = new Float32Array(count);
        for (let i = 0; i < count; i++) {
            outToks[i]  = u32[i * 4 + 0];
            outProbs[i] = f32[i * 4 + 1];
            outEnts[i]  = f32[i * 4 + 2];
        }
        this.stg_stats.unmap();
        return { outToks, outProbs, outEnts };
    }

    async _decodeStep(B, T_enc, maxKvLen, logitStartRow, statsStartRow) {
        this.device.queue.writeBuffer(this.d_tok_ids, 0, this.h_tok_ids, 0, B);
        this.device.queue.writeBuffer(this.d_tok_pos, 0, this.h_tok_pos, 0, B);

        const B_logits = B - logitStartRow;
        this.uSlot = 0;
        const enc = this.device.createCommandEncoder({ label: 'c2a_dec_step' });
        const pass = enc.beginComputePass({ label: 'c2a_dec_pass' });

        this._recordDecoderBody(pass, B, T_enc, maxKvLen, logitStartRow);
        {
            const da = this._pushU(VOCAB_SIZE, B_logits, statsStartRow, 0);
            pass.setPipeline(this.pipes.argmax_stats);
            pass.setBindGroup(0, this.bg.argmax_chain, [da]);
            pass.dispatchWorkgroups(B_logits, 1, 1);
        }

        pass.end();

        const statsBytes = B_logits * 16;
        enc.copyBufferToBuffer(this.d_out_stats, 0, this.stg_stats, 0, statsBytes);

        this._flushUniforms();
        this.device.queue.submit([enc.finish()]);

        return this._readStatsBuffer(B_logits);
    }

    // GPU-chained K-step autoregressive decode in ONE command encoder & ONE mapAsync!
    async _decodeChainAR(K, startTok, startPos, T_enc, wantStatsOnStep0) {
        this.h_tok_ids[0] = startTok;
        this.h_tok_pos[0] = startPos;
        this.device.queue.writeBuffer(this.d_tok_ids, 0, this.h_tok_ids, 0, 1);
        this.device.queue.writeBuffer(this.d_tok_pos, 0, this.h_tok_pos, 0, 1);

        this.uSlot = 0;
        const enc = this.device.createCommandEncoder({ label: 'c2a_dec_chain' });
        const pass = enc.beginComputePass({ label: 'c2a_dec_chain_pass' });

        const maxPos = this.maxDecCtx - 1;
        for (let s = 0; s < K; s++) {
            const curPos = Math.min(startPos + s, maxPos);
            const nextPos = Math.min(startPos + s + 1, maxPos);
            this._recordDecoderBody(pass, 1, T_enc, curPos + 1, 0);
            const da = this._pushU(VOCAB_SIZE, s, nextPos, (s === 0 && wantStatsOnStep0) ? 1 : 0);
            pass.setPipeline(this.pipes.argmax_chain);
            pass.setBindGroup(0, this.bg.argmax_chain, [da]);
            pass.dispatchWorkgroups(1, 1, 1);
        }

        pass.end();
        const statsBytes = K * 16;
        enc.copyBufferToBuffer(this.d_out_stats, 0, this.stg_stats, 0, statsBytes);
        this._flushUniforms();
        this.device.queue.submit([enc.finish()]);

        return this._readStatsBuffer(K);
    }

    _preparePrefill(langTok, cleanMode, draftToks, nLocked, maxNew) {
        const maxAllowed = this.maxDecCtx - 8;
        const maxN = (maxNew > 0) ? Math.min(maxNew, maxAllowed) : maxAllowed;
        const nPrompt = 6;
        const prompt = [
            C2A_TOK_START,
            C2A_TOK_SOC,
            C2A_TOK_BOS,
            C2A_TOK_PNC,
            cleanMode ? C2A_TOK_CLEAN : C2A_TOK_VERBATIM,
            (langTok > 0) ? langTok : C2A_TOK_JA,
        ];

        let nDraft = (draftToks && draftToks.length > 0) ? draftToks.length : 0;
        if (nDraft > maxN - 1) nDraft = maxN - 1;
        const locked = Math.max(0, Math.min(nLocked | 0, nDraft));

        const B_pre = nPrompt + nDraft;
        for (let i = 0; i < nPrompt; i++) {
            this.h_tok_ids[i] = prompt[i];
            this.h_tok_pos[i] = i;
        }
        for (let i = 0; i < nDraft; i++) {
            const pos = nPrompt + i;
            this.h_tok_ids[pos] = draftToks[i];
            this.h_tok_pos[pos] = pos;
        }

        // Skip LM-head matmul + argmax on prompt[0..4] & locked prefix tokens!
        const logitStartRow = nPrompt - 1 + locked;
        const statsStartRow = (locked > 0) ? 0xFFFF : ((nPrompt - 1) - logitStartRow);

        return { nPrompt, nDraft, locked, maxN, B_pre, logitStartRow, statsStartRow };
    }

    async _finishDecodeAfterPrefill(pre, prep, draftToks, T_enc, specSteps = 0) {
        const { nPrompt, nDraft, locked, maxN, B_pre, logitStartRow } = prep;
        const B_logits = B_pre - logitStartRow;

        // Exact step-0 tok0Prob / tok0Entropy logic
        let tok0Prob = 1.0;
        let tok0Entropy = 0.0;
        let gotTok0Stats = (locked > 0);
        if (!gotTok0Stats) {
            const idxFirst = (nPrompt - 1) - logitStartRow;
            const firstT = pre.outToks[idxFirst];
            if (firstT !== C2A_TOK_START && firstT !== C2A_TOK_EOS) {
                tok0Prob = pre.outProbs[idxFirst];
                tok0Entropy = pre.outEnts[idxFirst];
                gotTok0Stats = true;
            } else if (firstT === C2A_TOK_START && nDraft >= 1 && draftToks[0] === C2A_TOK_START) {
                tok0Prob = pre.outProbs[idxFirst + 1];
                tok0Entropy = pre.outEnts[idxFirst + 1];
                gotTok0Stats = true;
            }
        }

        // 2. Verify locked prefix & speculative draft tokens
        const gen = [];
        let accepted = 0;
        for (let i = 0; i < locked; i++) {
            gen.push(draftToks[i]);
            accepted++;
        }

        let needAR = false;
        let nextTok = pre.outToks[(nPrompt - 1 + locked) - logitStartRow];
        let hitEos = false;
        for (let i = locked; i < nDraft; i++) {
            if (nextTok === C2A_TOK_EOS) {
                hitEos = true;
                break;
            }
            gen.push(nextTok);
            if (nextTok !== draftToks[i]) {
                needAR = true;
                break;
            }
            accepted++;
            nextTok = pre.outToks[(nPrompt + i) - logitStartRow];
        }

        if (!hitEos && !needAR) {
            if (nextTok === C2A_TOK_EOS) {
                hitEos = true;
            } else {
                gen.push(nextTok);
                needAR = true;
            }
        }

        // Remember whether this tick ended right in prefill (guides next tick's speculative AR length)
        this._prevTickHitEosInPre = (hitEos && !needAR);

        // 2b. Consume fused speculative AR tokens if ALL draft tokens matched (bit-exact, 0 extra submit!)
        if (!hitEos && needAR && accepted === nDraft && specSteps > 0) {
            for (let s = 0; s < specSteps && gen.length < maxN; s++) {
                const tok = pre.outToks[B_logits + s];
                if (!gotTok0Stats && gen.length === 1 && tok !== C2A_TOK_EOS) {
                    tok0Prob = pre.outProbs[B_logits + s];
                    tok0Entropy = pre.outEnts[B_logits + s];
                    gotTok0Stats = true;
                }
                if (tok === C2A_TOK_EOS) {
                    hitEos = true;
                    needAR = false;
                    break;
                }
                gen.push(tok);
            }
            if (gen.length >= maxN) needAR = false;
        }

        // 3. Adaptive GPU-chained autoregressive B=1 decode (chains up to 16 steps/submit!)
        if (!hitEos && needAR) {
            let chainK = (nDraft > 0) ? 5 : 8;
            while (gen.length < maxN) {
                const rem = maxN - gen.length;
                const K = Math.min(chainK, rem, 16);
                const startPos = nPrompt + gen.length - 1;
                const wantStats = (!gotTok0Stats && gen.length === 1);
                const chain = await this._decodeChainAR(K, gen[gen.length - 1], startPos, T_enc, wantStats);

                let stopped = false;
                for (let s = 0; s < K; s++) {
                    const tok = chain.outToks[s];
                    if (!gotTok0Stats && gen.length === 1 && tok !== C2A_TOK_EOS) {
                        tok0Prob = chain.outProbs[s];
                        tok0Entropy = chain.outEnts[s];
                        gotTok0Stats = true;
                    }
                    if (tok === C2A_TOK_EOS) {
                        stopped = true;
                        break;
                    }
                    gen.push(tok);
                }
                if (stopped) break;
                if (chainK < 16) chainK = Math.min(16, chainK * 2);
            }
        }

        return {
            tokens: Int32Array.from(gen),
            specAccepted: accepted,
            specDrafted: nDraft,
            tok0Prob,
            tok0Entropy,
        };
    }

    async decodeSpec(T_enc, langTok = C2A_TOK_JA, cleanMode = false, draftToks = null, nLocked = 0, maxNew = 448) {
        if (this._destroyed) throw new Error('WebGpuCohereEngine already destroyed');
        const td0 = performance.now();

        const prep = this._preparePrefill(langTok, cleanMode, draftToks, nLocked, maxNew);
        const pre = await this._decodeStep(prep.B_pre, T_enc, prep.B_pre, prep.logitStartRow, prep.statsStartRow);
        const out = await this._finishDecodeAfterPrefill(pre, prep, draftToks, T_enc);
        const decMs = performance.now() - td0;
        return {
            ...out,
            encMs: this.lastEncMs,
            decMs,
        };
    }

    // Fused single-submit encode + decoder prefill + tail-only LM-head!
    // Eliminates the mid-step onSubmittedWorkDone() stall & second GPU submit on every live tick!
    async encodeAndDecodeSpec(melF32, T_mel, langTok = C2A_TOK_JA, cleanMode = false, draftToks = null, nLocked = 0, maxNew = 448) {
        if (this._destroyed) throw new Error('WebGpuCohereEngine already destroyed');
        if (T_mel < 8 || T_mel > this.maxMelFrames) {
            throw new Error(`Invalid T_mel=${T_mel} (supported 8..${this.maxMelFrames})`);
        }
        const t0 = performance.now();
        const T0 = T_mel >>> 0;
        const T1 = (T0 + 1) >>> 1;
        const T2 = (T1 + 1) >>> 1;
        const T3 = (T2 + 1) >>> 1;
        if (T3 === 0 || T3 > this.maxEnc) throw new Error(`Invalid T_enc=${T3}`);

        const prep = this._preparePrefill(langTok, cleanMode, draftToks, nLocked, maxNew);
        const B_logits = prep.B_pre - prep.logitStartRow;

        // Speculatively chain AR steps directly inside the fused encode+prefill submit when nDraft === 0
        // (new utterance start: 100% hit rate, eliminates the 2nd Chrome GPU-process submit+mapAsync!).
        // When nDraft > 0, partial tail tokens frequently revise on new audio so we run prefill cleanly
        // and let _decodeChainAR(chainK=5) finish any diverging/growing tail in a single AR submit.
        let specSteps = 0;
        if (prep.nDraft === 0) {
            specSteps = Math.min(6, Math.max(0, prep.maxN - 1));
        }
        const maxPos = this.maxDecCtx - 1;
        specSteps = Math.min(specSteps, Math.max(0, maxPos - prep.B_pre));

        // Upload mel + prompt/draft tokens before ONE fused GPU command buffer
        this.device.queue.writeBuffer(this.d_mel, 0, melF32.buffer, melF32.byteOffset, T0 * 128 * 4);
        this.device.queue.writeBuffer(this.d_tok_ids, 0, this.h_tok_ids, 0, prep.B_pre);
        this.device.queue.writeBuffer(this.d_tok_pos, 0, this.h_tok_pos, 0, prep.B_pre);

        this.uSlot = 0;
        const enc = this.device.createCommandEncoder({ label: 'c2a_fused_enc_dec' });
        const pass = enc.beginComputePass({ label: 'c2a_fused_pass' });

        this._recordEncodeMel(pass, T0, T1, T2, T3);
        this._recordDecoderBody(pass, prep.B_pre, T3, prep.B_pre, prep.logitStartRow);
        {
            const seedPos = specSteps > 0 ? prep.B_pre : 0;
            const da = this._pushU(VOCAB_SIZE, B_logits, prep.statsStartRow, seedPos);
            pass.setPipeline(this.pipes.argmax_stats);
            pass.setBindGroup(0, this.bg.argmax_chain, [da]);
            pass.dispatchWorkgroups(B_logits, 1, 1);
        }

        for (let s = 0; s < specSteps; s++) {
            const curPos = prep.B_pre + s;
            const nextPos = Math.min(curPos + 1, maxPos);
            this._recordDecoderBody(pass, 1, T3, curPos + 1, 0);
            const wantStats = (s === 0 && prep.nDraft === 0 && prep.locked === 0) ? 1 : 0;
            const da = this._pushU(VOCAB_SIZE, B_logits + s, nextPos, wantStats);
            pass.setPipeline(this.pipes.argmax_chain);
            pass.setBindGroup(0, this.bg.argmax_chain, [da]);
            pass.dispatchWorkgroups(1, 1, 1);
        }

        const totalStats = B_logits + specSteps;
        pass.end();
        enc.copyBufferToBuffer(this.d_out_stats, 0, this.stg_stats, 0, totalStats * 16);
        this._flushUniforms();
        this.device.queue.submit([enc.finish()]);

        const pre = await this._readStatsBuffer(totalStats);
        const encPrefillMs = performance.now() - t0;
        this.lastEncMs = encPrefillMs;

        const tAr0 = performance.now();
        const out = await this._finishDecodeAfterPrefill(pre, prep, draftToks, T3, specSteps);
        const arMs = performance.now() - tAr0;

        return {
            ...out,
            T_enc: T3,
            encMs: encPrefillMs,
            decMs: arMs,
        };
    }

    get hasCtcHead() {
        return Boolean(this._ctc);
    }

    /**
     * Load optional Cohere Transcribe 2 Nano native aux_ctc head ("C2CT" v1 binary, Q8F).
     * Returns { tokMapBytes, decVocabSize, blankId } for WASM Viterbi.
     */
    loadCtcHead(c2ctBytes) {
        if (this._destroyed) throw new Error('WebGpuCohereEngine already destroyed');
        const u8 = c2ctBytes instanceof Uint8Array ? c2ctBytes : new Uint8Array(c2ctBytes);
        if (u8.byteLength < 64) throw new Error('Invalid C2CT buffer: too small');
        const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
        const magic = dv.getUint32(0, true);
        const version = dv.getUint32(4, true);
        if (magic !== 0x54433243 || version !== 1) {
            throw new Error(`Invalid C2CT header (magic=0x${magic.toString(16)}, version=${version})`);
        }
        const vocabRaw     = dv.getUint32(8, true);
        const vocabPad     = dv.getUint32(12, true);
        const encDim       = dv.getUint32(16, true);
        const ctcLayer     = dv.getUint32(20, true);
        const blankId      = dv.getUint32(24, true);
        const decVocabSize = dv.getUint32(28, true);
        const wOff         = dv.getUint32(32, true);
        const wBytes       = dv.getUint32(36, true);
        const bOff         = dv.getUint32(40, true);
        const bBytes       = dv.getUint32(44, true);
        const mapOff       = dv.getUint32(48, true);
        const mapBytes     = dv.getUint32(52, true);

        if (encDim !== ENC_DIM || wOff + wBytes > u8.byteLength ||
            bOff + bBytes > u8.byteLength || mapOff + mapBytes > u8.byteLength) {
            throw new Error('Corrupt C2CT section offsets');
        }

        const TILE_M = 64;
        const MAX_U  = 512;
        const mkBuf = (size, usage, label) => {
            const b = this.device.createBuffer({ size: Math.max(256, (size + 255) & ~255), usage, label });
            this._buffers.push(b);
            return b;
        };
        const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

        const d_w       = mkBuf(wBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'ctc_w');
        const d_b       = mkBuf(bBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'ctc_b');
        const d_enc_l8  = mkBuf(this.maxEnc * ENC_DIM * 4, S, 'ctc_enc_l8');
        const d_tile_in = mkBuf(TILE_M * ENC_DIM * 4, S, 'ctc_tile_in');
        const d_logits  = mkBuf(TILE_M * vocabPad * 4, S, 'ctc_logits');
        const d_cls     = mkBuf(MAX_U * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'ctc_cls');
        const d_out     = mkBuf(this.maxEnc * MAX_U * 4, S, 'ctc_out');
        const stg_out   = mkBuf(this.maxEnc * MAX_U * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'ctc_stg');

        this.device.queue.writeBuffer(d_w, 0, u8.buffer, u8.byteOffset + wOff, wBytes);
        this.device.queue.writeBuffer(d_b, 0, u8.buffer, u8.byteOffset + bOff, bBytes);

        const mkBg = (layout, entries) => this.device.createBindGroup({
            layout,
            entries: [
                { binding: 0, resource: { buffer: this.uBuf, offset: 0, size: 32 } },
                ...entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
            ],
        });

        const mm = {
            dtype: 'q8f',
            hasBias: 1,
            bg: mkBg(this._bglMatmul, [[1, d_w], [2, d_tile_in], [3, d_logits], [4, d_b]]),
        };
        const bgSaveL8   = mkBg(this._bglCopyF32,   [[1, this.d_enc_x], [4, d_enc_l8]]);
        const bgSliceIn  = mkBg(this._bglCopyF32,   [[1, d_enc_l8],     [4, d_tile_in]]);
        const bgGather   = mkBg(this._bglCtcGather, [[1, d_logits],     [5, d_cls], [4, d_out]]);

        this._ctc = {
            vocabRaw, vocabPad, ctcLayer, TILE_M, MAX_U, d_cls, d_out, stg_out, mm, bgSaveL8, bgSliceIn, bgGather,
        };
        return {
            tokMapBytes: u8.subarray(mapOff, mapOff + mapBytes),
            decVocabSize,
            blankId,
        };
    }

    /**
     * Compute gathered CTC log-probabilities [T_enc, uniqueClasses.length] on the last encoded
     * utterance's layer-8 hidden states (ONLY called on finalized utterances, ~1.5-2.5 ms).
     * From CohereAsrV2EncoderCTCHead.
     */
    async computeCtcLogProbs(T_enc, uniqueClasses) {
        const ctc = this._ctc;
        if (!ctc || this._destroyed || T_enc <= 0 || !uniqueClasses || uniqueClasses.length < 2) {
            return null;
        }
        const U = Math.min(uniqueClasses.length, ctc.MAX_U);
        const T = Math.min(T_enc, this.maxEnc);
        const clsU32 = new Uint32Array(U);
        for (let i = 0; i < U; i++) clsU32[i] = uniqueClasses[i] >>> 0;
        this.device.queue.writeBuffer(ctc.d_cls, 0, clsU32);

        this.uSlot = 0;
        const enc = this.device.createCommandEncoder({ label: 'c2a_ctc_align' });
        const pass = enc.beginComputePass({ label: 'c2a_ctc_pass' });

        for (let t0 = 0; t0 < T; t0 += ctc.TILE_M) {
            const tileM = Math.min(ctc.TILE_M, T - t0);
            const nFloats = tileM * ENC_DIM;
            const dCopy = this._pushU(nFloats, t0 * ENC_DIM, 0);
            pass.setPipeline(this.pipes.copy_f32);
            pass.setBindGroup(0, ctc.bgSliceIn, [dCopy]);
            pass.dispatchWorkgroups((nFloats + 255) >> 8, 1, 1);

            this._dispatchMatmul(pass, ctc.mm, ctc.vocabPad, ENC_DIM, tileM, 0, ctc.vocabPad);

            const dGath = this._pushU(ctc.vocabRaw, ctc.vocabPad, U, t0);
            pass.setPipeline(this.pipes.ctc_gather);
            pass.setBindGroup(0, ctc.bgGather, [dGath]);
            pass.dispatchWorkgroups(tileM, 1, 1);
        }

        const outBytes = T * U * 4;
        pass.end();
        enc.copyBufferToBuffer(ctc.d_out, 0, ctc.stg_out, 0, outBytes);
        this._flushUniforms();
        this.device.queue.submit([enc.finish()]);

        await ctc.stg_out.mapAsync(GPUMapMode.READ, 0, outBytes);
        const res = new Float32Array(ctc.stg_out.getMappedRange(0, outBytes).slice(0));
        ctc.stg_out.unmap();
        return res;
    }

    destroy() {
        if (this._destroyed) return;
        this._destroyed = true;
        for (const buf of this._buffers) {
            try { buf.destroy(); } catch (_) {}
        }
        this._buffers = [];
    }
}
