// Native WGSL WebGPU decoder for Cohere Transcribe 2 / 2 Nano: one compute
// pass of ~60 (Nano, 4 layers) or ~116 (2.0, 8 layers) dispatches per token.
//
// Adapted from rjwittams/earshot (Apache 2.0), hardened for long-lived live
// calls:
//   - Pre-allocates reusable per-layer cross-attention uniform buffers so
//     setCross() does not leak GPUBuffers across thousands of utterances.
//   - clearCross() drops cross-attention bind groups in finally before ORT
//     disposes cross_k / cross_v.
//   - Guards against degenerate repetition loops on noisy audio.
//
// Weights come from decoder.bin + decoder.json: the same 4-bit asymmetric
// values ONNX Runtime uses, stored as q [N, K/2] bytes (low nibble first)
// with per-block (32 or 64) f32 scale and min (value = q * scale + min).

import { EOS_TOKEN, hasRepetitionLoop } from "./cohere-tokenizer.js";

const WG = 256;
// Max keys per attention (decoder positions, or encoder frames of a 35 s chunk)
const MAXT = 2048;

const GEMV = /* wgsl */ `
struct P { K: u32, N: u32, wpb: u32 }
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> mn: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = wg.x * 8u + li / 32u;
  let lane = li % 32u;
  let words = p.K / 8u;
  let nb = words / p.wpb;
  var acc = 0.0;
  if (row < p.N) {
    for (var w = lane; w < words; w += 32u) {
      let v = q[row * words + w];
      let a = x[w * 2u];
      let b = x[w * 2u + 1u];
      let lo = vec4<f32>(f32(v & 15u), f32((v >> 4u) & 15u), f32((v >> 8u) & 15u), f32((v >> 12u) & 15u));
      let hi = vec4<f32>(f32((v >> 16u) & 15u), f32((v >> 20u) & 15u), f32((v >> 24u) & 15u), f32(v >> 28u));
      let blk = row * nb + w / p.wpb;
      acc += sc[blk] * (dot(lo, a) + dot(hi, b)) + mn[blk] * (dot(a, vec4<f32>(1.0)) + dot(b, vec4<f32>(1.0)));
    }
  }
  part[li] = acc;
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (lane < s) { part[li] += part[li + s]; }
    workgroupBarrier();
  }
  if (lane == 0u && row < p.N) { y[row] = part[li]; }
}`;

const EMBED = /* wgsl */ `
@group(0) @binding(0) var<storage, read> tok: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> mn: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
override E: u32;
override BS: u32;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let e = g.x;
  if (e >= E) { return; }
  let t = tok[0];
  let v = q[t * (E / 8u) + e / 8u];
  let blk = t * (E / BS) + e / BS;
  x[e] = f32((v >> (4u * (e % 8u))) & 15u) * sc[blk] + mn[blk];
}`;

const NORM = /* wgsl */ `
struct P { add: u32, eps: f32 }
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> d: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> h: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
override E: u32;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var ss = 0.0;
  for (var i = li; i < E; i += 256u) {
    var v = x[i];
    if (p.add == 1u) { v += d[i]; x[i] = v; }
    ss += v * v;
  }
  part[li] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { part[li] += part[li + s]; }
    workgroupBarrier();
  }
  let r = 1.0 / sqrt(part[0] / f32(E) + p.eps);
  for (var i = li; i < E; i += 256u) { h[i] = x[i] * r * w[i]; }
}`;

const HEADS = /* wgsl */ `
struct P { nq: u32, nk: u32, rope: u32, maxp: u32, eps: f32 }
struct S { pos: u32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> qn: array<f32>;
@group(0) @binding(2) var<storage, read> kn: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> qo: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<f32>;
@group(0) @binding(6) var<storage, read_write> vc: array<f32>;
@group(0) @binding(7) var<uniform> p: P;
@group(0) @binding(8) var<storage, read> st: S;
var<workgroup> y: array<f32, 128>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let hd = wg.x;
  let isq = hd < p.nq;
  let v = qkv[hd * 128u + d];
  part[d] = v * v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { part[d] += part[d + s]; }
    workgroupBarrier();
  }
  let r = 1.0 / sqrt(part[0] / 128.0 + p.eps);
  y[d] = v * r * select(kn[d], qn[d], isq);
  workgroupBarrier();
  var o = y[d];
  if (p.rope == 1u) {
    let c = cs[st.pos * 64u + d % 64u];
    let other = y[(d + 64u) % 128u];
    o = select(y[d] * c.x + other * c.y, y[d] * c.x - other * c.y, d < 64u);
  }
  if (isq) {
    qo[hd * 128u + d] = o;
  } else {
    let kh = hd - p.nq;
    let at = (kh * p.maxp + st.pos) * 128u + d;
    kc[at] = o;
    vc[at] = qkv[(p.nq + p.nk + kh) * 128u + d];
  }
}`;

const ATTN = /* wgsl */ `
struct P { T: u32, usePos: u32, rep: u32, headStride: u32, base: u32, scale: f32 }
struct S { pos: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> st: S;
var<workgroup> qs: array<vec4<f32>, 32>;
var<workgroup> sc: array<f32, ${MAXT}>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let h = wg.x;
  let T = select(p.T, st.pos + 1u, p.usePos == 1u);
  let kb = p.base + (h / p.rep) * p.headStride;
  if (d < 32u) {
    let b = h * 128u + d * 4u;
    qs[d] = vec4<f32>(q[b], q[b + 1u], q[b + 2u], q[b + 3u]);
  }
  workgroupBarrier();
  var m = -3.0e38;
  for (var j = d; j < T; j += 128u) {
    let kr = kb + j * 128u;
    var s = 0.0;
    for (var i = 0u; i < 32u; i++) {
      s += dot(qs[i], vec4<f32>(K[kr + i * 4u], K[kr + i * 4u + 1u], K[kr + i * 4u + 2u], K[kr + i * 4u + 3u]));
    }
    s *= p.scale;
    sc[j] = s;
    m = max(m, s);
  }
  part[d] = m;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { part[d] = max(part[d], part[d + s]); }
    workgroupBarrier();
  }
  let mx = part[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = d; j < T; j += 128u) {
    let e = exp(sc[j] - mx);
    sc[j] = e;
    sum += e;
  }
  part[d] = sum;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { part[d] += part[d + s]; }
    workgroupBarrier();
  }
  let total = part[0];
  var acc = 0.0;
  for (var j = 0u; j < T; j++) { acc += sc[j] * V[kb + j * 128u + d]; }
  o[h * 128u + d] = acc / total;
}`;

const SILU = /* wgsl */ `
@group(0) @binding(0) var<storage, read> gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
override I: u32;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= I) { return; }
  let a = gu[i];
  m[i] = (a / (1.0 + exp(-a))) * gu[I + i];
}`;

const ARGMAX = /* wgsl */ `
@group(0) @binding(0) var<storage, read> l: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
override V: u32;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var v = -3.0e38;
  var idx = 0u;
  for (var i = li; i < V; i += 256u) {
    let x = l[i];
    if (x > v) { v = x; idx = i; }
  }
  bv[li] = v;
  bi[li] = idx;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s && bv[li + s] > bv[li]) { bv[li] = bv[li + s]; bi[li] = bi[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { out[0] = bi[0]; }
}`;

function u32f32(...vals) {
  const buf = new ArrayBuffer(Math.ceil(vals.length / 4) * 16);
  const view = new DataView(buf);
  vals.forEach((v, i) =>
    typeof v === "object"
      ? view.setFloat32(i * 4, v.f, true)
      : view.setUint32(i * 4, v, true)
  );
  return buf;
}

export class CohereGpuDecoder {
  static async create(device, meta, bin, maxPositions = 512) {
    const decoder = new CohereGpuDecoder();
    decoder.device = device;
    decoder.cfg = meta.config;
    decoder.maxp = maxPositions;
    decoder.ownedBuffers = [];

    const c = meta.config;
    const E = c.hidden;
    const H = c.heads;
    const KVH = c.kv_heads;
    const D = c.head_dim;
    const U = GPUBufferUsage;
    if (D !== 128) {
      throw new Error("CohereGpuDecoder assumes head_dim 128");
    }

    const track = (b) => {
      decoder.ownedBuffers.push(b);
      return b;
    };

    const upload = (bytes, usage = U.STORAGE) => {
      const b = track(
        device.createBuffer({
          size: Math.max(16, Math.ceil(bytes.byteLength / 16) * 16),
          usage: usage | U.COPY_DST,
          mappedAtCreation: true,
        })
      );
      new Uint8Array(b.getMappedRange()).set(
        new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
      );
      b.unmap();
      return b;
    };

    const tensor = (name) => {
      const t = meta.tensors[name];
      return upload(new Uint8Array(bin, t.offset, t.size));
    };

    const W = {};
    for (const [name, t] of Object.entries(meta.tensors)) {
      if (t.K) {
        W[name] = {
          q: tensor(`${name}.q`),
          s: tensor(`${name}.s`),
          m: tensor(`${name}.m`),
          K: t.K,
          N: t.N,
          block: t.block,
        };
      } else if (!/\.(q|s|m)$/.test(name)) {
        W[name] = tensor(name);
      }
    }
    decoder.W = W;

    const wq = (n) => W[n];
    const wb = (n) => W[n];

    const buf = (n, usage = U.STORAGE) =>
      track(
        device.createBuffer({
          size: Math.max(16, n * 4),
          usage: usage | U.COPY_DST | U.COPY_SRC,
        })
      );

    const uni = (words) => {
      const b = track(
        device.createBuffer({
          size: Math.max(16, words.byteLength),
          usage: U.UNIFORM | U.COPY_DST,
        })
      );
      device.queue.writeBuffer(b, 0, words);
      return b;
    };

    // RoPE table in float64 -> f32, as interleaved (cos, sin) pairs
    const cs = new Float32Array(maxPositions * 64 * 2);
    for (let pos = 0; pos < maxPositions; pos++) {
      for (let i = 0; i < 64; i++) {
        const a = pos / Math.pow(c.rope_theta, (2 * i) / D);
        cs[(pos * 64 + i) * 2] = Math.cos(a);
        cs[(pos * 64 + i) * 2 + 1] = Math.sin(a);
      }
    }

    const B = (decoder.B = {
      x: buf(E),
      h: buf(E),
      d: buf(E),
      qkv: buf((H + 2 * KVH) * D),
      q: buf(H * D),
      att: buf(H * D),
      gu: buf(2 * c.inter),
      m: buf(c.inter),
      logits: buf(c.vocab),
      tok: buf(4),
      state: buf(4),
      k: [...Array(c.layers)].map(() => buf(KVH * maxPositions * D)),
      v: [...Array(c.layers)].map(() => buf(KVH * maxPositions * D)),
      cs: upload(cs),
    });

    decoder.staging = [0, 1].map(() =>
      track(
        device.createBuffer({
          size: 16,
          usage: U.MAP_READ | U.COPY_DST,
        })
      )
    );

    // Pre-allocate reusable cross-attention uniform buffers (6 * 4 = 24 bytes,
    // rounded to 32 bytes by u32f32) so setCross() never allocates new GPU
    // buffers per utterance.
    decoder.crossUni = [...Array(c.layers)].map(() =>
      track(
        device.createBuffer({
          size: 32,
          usage: U.UNIFORM | U.COPY_DST,
        })
      )
    );

    const pipe = (code, constants = {}) =>
      device.createComputePipeline({
        layout: "auto",
        compute: {
          module: device.createShaderModule({ code }),
          entryPoint: "main",
          constants,
        },
      });

    const P = (decoder.P = {
      gemv: pipe(GEMV),
      embed: pipe(EMBED, { E, BS: wq("emb").block }),
      norm: pipe(NORM, { E }),
      heads: pipe(HEADS),
      attn: pipe(ATTN),
      silu: pipe(SILU, { I: c.inter }),
      argmax: pipe(ARGMAX, { V: c.vocab }),
    });

    const bind = (pipeline, bufs) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: bufs.map((b, i) => ({
          binding: i,
          resource: "buffer" in b ? b : { buffer: b },
        })),
      });

    const ops = [];
    const gemv = (x, w, y) =>
      ops.push([
        P.gemv,
        bind(P.gemv, [
          x,
          w.q,
          w.s,
          w.m,
          y,
          uni(u32f32(w.K, w.N, w.block / 8)),
        ]),
        Math.ceil(w.N / 8),
      ]);
    const norm = (add, w) =>
      ops.push([
        P.norm,
        bind(P.norm, [B.x, B.d, w, B.h, uni(u32f32(add, { f: c.eps }))]),
        1,
      ]);

    ops.push([
      P.embed,
      bind(P.embed, [B.tok, wq("emb").q, wq("emb").s, wq("emb").m, B.x]),
      Math.ceil(E / WG),
    ]);

    decoder.crossOps = [];
    for (let i = 0; i < c.layers; i++) {
      const l = `l${i}`;
      norm(i === 0 ? 0 : 1, wb(`${l}.ln1`));
      gemv(B.h, wq(`${l}.qkv`), B.qkv);
      ops.push([
        P.heads,
        bind(P.heads, [
          B.qkv,
          wb(`${l}.qn`),
          wb(`${l}.kn`),
          B.cs,
          B.q,
          B.k[i],
          B.v[i],
          uni(u32f32(H, KVH, 1, maxPositions, { f: c.eps })),
          B.state,
        ]),
        H + KVH,
      ]);
      ops.push([
        P.attn,
        bind(P.attn, [
          B.q,
          B.k[i],
          B.v[i],
          B.att,
          uni(u32f32(0, 1, H / KVH, maxPositions * D, 0, { f: D ** -0.5 })),
          B.state,
        ]),
        H,
      ]);
      gemv(B.att, wq(`${l}.o`), B.d);
      norm(1, wb(`${l}.ln2`));
      gemv(B.h, wq(`${l}.cq`), B.qkv);
      ops.push([
        P.heads,
        bind(P.heads, [
          B.qkv,
          wb(`${l}.cqn`),
          wb(`${l}.cqn`),
          B.cs,
          B.q,
          B.k[i],
          B.v[i],
          uni(u32f32(H, 0, 0, maxPositions, { f: c.eps })),
          B.state,
        ]),
        H,
      ]);
      decoder.crossOps.push(ops.length);
      ops.push(null); // bound per chunk in setCross()
      gemv(B.att, wq(`${l}.co`), B.d);
      norm(1, wb(`${l}.ln3`));
      gemv(B.h, wq(`${l}.gateup`), B.gu);
      ops.push([
        P.silu,
        bind(P.silu, [B.gu, B.m]),
        Math.ceil(c.inter / WG),
      ]);
      gemv(B.m, wq(`${l}.down`), B.d);
    }

    norm(1, wb("norm"));
    gemv(B.h, wq("lm"), B.logits);
    ops.push([P.argmax, bind(P.argmax, [B.logits, B.tok]), 1]);

    decoder.ops = ops;
    decoder.bind = bind;
    return decoder;
  }

  // Point cross-attention at the encoder's K/V ([L, H, S, D] f32 GPU buffers).
  setCross(crossK, crossV, S) {
    if (S > MAXT) {
      throw new Error(`encoder length ${S} > ${MAXT}`);
    }
    const c = this.cfg;
    const D = c.head_dim;
    const H = c.heads;
    const size = c.layers * H * S * D * 4;
    const scale = D ** -0.5;
    this.crossOps.forEach((at, i) => {
      this.device.queue.writeBuffer(
        this.crossUni[i],
        0,
        u32f32(S, 0, 1, S * D, i * H * S * D, { f: scale })
      );
      this.ops[at] = [
        this.P.attn,
        this.bind(this.P.attn, [
          this.B.q,
          { buffer: crossK, size },
          { buffer: crossV, size },
          this.B.att,
          this.crossUni[i],
          this.B.state,
        ]),
        H,
      ];
    });
  }

  // Drop cross-attention bind groups before ORT disposes cross_k / cross_v.
  clearCross() {
    for (const at of this.crossOps) {
      this.ops[at] = null;
    }
  }

  step(pos, forcedToken, stagingIdx) {
    const dev = this.device;
    if (forcedToken != null) {
      dev.queue.writeBuffer(this.B.tok, 0, Uint32Array.of(forcedToken));
    }
    dev.queue.writeBuffer(this.B.state, 0, Uint32Array.of(pos));
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const [p, bg, n] of this.ops) {
      pass.setPipeline(p);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(n);
    }
    pass.end();
    if (stagingIdx != null) {
      enc.copyBufferToBuffer(this.B.tok, 0, this.staging[stagingIdx], 0, 4);
    }
    dev.queue.submit([enc.finish()]);
  }

  async read(i) {
    const s = this.staging[i];
    await s.mapAsync(GPUMapMode.READ);
    const token = new Uint32Array(s.getMappedRange())[0];
    s.unmap();
    return token;
  }

  // Greedy decode after the prompt; returns generated token ids (without EOS).
  async decode(prompt, { eos = EOS_TOKEN, maxLength = this.maxp } = {}) {
    const limit = Math.min(maxLength, this.maxp);
    const out = [];
    for (let p = 0; p < prompt.length - 1; p++) {
      this.step(p, prompt[p], null);
    }

    // Two steps in flight: step pos+1 is queued while pos is read back so the
    // GPU stays busy without waiting for JavaScript.
    let pos = prompt.length - 1;
    this.step(pos, prompt[pos], 0);
    let pending = this.read(0);
    let idx = 0;
    for (;;) {
      const next = pos + 1 < limit;
      if (next) {
        this.step(pos + 1, null, 1 - idx);
      }
      const token = await pending;
      if (token === eos || !next) {
        if (next) {
          await this.read(1 - idx); // drain the speculative step
        }
        if (token !== eos) {
          out.push(token);
        }
        break;
      }
      out.push(token);
      if (hasRepetitionLoop(out)) {
        if (next) {
          await this.read(1 - idx);
        }
        break;
      }
      pending = this.read(1 - idx);
      idx = 1 - idx;
      pos++;
    }
    return out;
  }

  destroy() {
    this.clearCross();
    for (const b of this.ownedBuffers) {
      try {
        b.destroy();
      } catch {
        // ignore already-destroyed buffers
      }
    }
    this.ownedBuffers = [];
  }
}
