// Log-mel feature extraction and quiet-point audio chunking for Cohere
// Transcribe 2 / 2 Nano, matching transformers' CohereAsrFeatureExtractor
// (without dither). Adapted from rjwittams/earshot (Apache 2.0).
//
// Input: 16 kHz mono Float32Array.
// Output: { data: Float32Array(frames * 128), frames }.

export const SAMPLE_RATE = 16000;

const N_FFT = 512;
const WIN = 400;
const HOP = 160;
const N_MELS = 128;
const N_BINS = N_FFT / 2 + 1;
const PREEMPH = 0.97;
const LOG_GUARD = 2 ** -24;
const EPS = 1e-5;

const CHUNK_S = 35;
const OVERLAP_S = 5;
const ENERGY_WIN = 1600; // 0.1 s at 16 kHz

// Symmetric Hann window (torch periodic=False), centred inside the n_fft frame.
const WIN_OFF = (N_FFT - WIN) / 2;
const HANN = new Float32Array(N_FFT);
for (let i = 0; i < WIN; i++) {
  HANN[WIN_OFF + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1));
}

// 512-point real FFT implemented as a 256-point complex FFT of even/odd
// samples plus one untangling pass.
const M = N_FFT / 2;
const LOG2M = Math.log2(M);
const REV = new Uint16Array(M);
for (let i = 0; i < M; i++) {
  let r = 0;
  for (let b = 0; b < LOG2M; b++) {
    r |= ((i >> b) & 1) << (LOG2M - 1 - b);
  }
  REV[i] = r;
}

const COS_M = new Float64Array(M / 2);
const SIN_M = new Float64Array(M / 2);
for (let i = 0; i < M / 2; i++) {
  COS_M[i] = Math.cos((2 * Math.PI * i) / M);
  SIN_M[i] = -Math.sin((2 * Math.PI * i) / M);
}

const COS_N = new Float64Array(M + 1);
const SIN_N = new Float64Array(M + 1);
for (let k = 0; k <= M; k++) {
  COS_N[k] = Math.cos((2 * Math.PI * k) / N_FFT);
  SIN_N[k] = -Math.sin((2 * Math.PI * k) / N_FFT);
}

// Exact Slaney mel filterbank (128 filters across 0..8000 Hz, 257 FFT bins),
// stored as each filter's sparse nonzero span (~500 nonzeros out of 32,896).
// Matches transformers/librosa mel_filters.bin within 1 ULP of float32.
export function buildSlaneyMelFilters() {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;

  const hzToMel = (f) =>
    f >= minLogHz ? minLogMel + Math.log(f / minLogHz) / logStep : f / fSp;
  const melToHz = (m) =>
    m >= minLogMel ? minLogHz * Math.exp(logStep * (m - minLogMel)) : fSp * m;

  const nyquist = SAMPLE_RATE / 2;
  const fftFreqs = new Float64Array(N_BINS);
  for (let k = 0; k < N_BINS; k++) {
    fftFreqs[k] = (nyquist * k) / (N_BINS - 1);
  }

  const melMin = hzToMel(0.0);
  const melMax = hzToMel(nyquist);
  const filterFreqs = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    filterFreqs[i] = melToHz(
      melMin + ((melMax - melMin) * i) / (N_MELS + 1)
    );
  }

  const sparse = [];
  for (let m = 0; m < N_MELS; m++) {
    const f0 = filterFreqs[m];
    const f1 = filterFreqs[m + 1];
    const f2 = filterFreqs[m + 2];
    const enorm = 2.0 / (f2 - f0);

    const row = new Float32Array(N_BINS);
    let lo = N_BINS;
    let hi = 0;
    for (let k = 0; k < N_BINS; k++) {
      const fk = fftFreqs[k];
      const lower = (fk - f0) / (f1 - f0);
      const upper = (f2 - fk) / (f2 - f1);
      const val = Math.max(0.0, Math.min(lower, upper)) * enorm;
      if (val > 0) {
        row[k] = val;
        if (k < lo) {
          lo = k;
        }
        hi = k + 1;
      }
    }
    sparse.push({
      lo: lo < hi ? lo : 0,
      w: lo < hi ? Float64Array.from(row.subarray(lo, hi)) : new Float64Array(0),
    });
  }
  return sparse;
}

const SPARSE_MEL = buildSlaneyMelFilters();

function fftM(re, im) {
  for (let i = 0; i < M; i++) {
    const j = REV[i];
    if (j > i) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= M; size <<= 1) {
    const half = size >> 1;
    const step = M / size;
    for (let start = 0; start < M; start += size) {
      for (let k = 0, t = 0; k < half; k++, t += step) {
        const c = COS_M[t];
        const s = SIN_M[t];
        const a = start + k;
        const b = a + half;
        const tr = re[b] * c - im[b] * s;
        const ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

function powerSpectrum(frame, re, im, power) {
  for (let n = 0; n < M; n++) {
    re[n] = frame[2 * n];
    im[n] = frame[2 * n + 1];
  }
  fftM(re, im);
  for (let k = 0; k <= M; k++) {
    const a = k % M;
    const b = (M - k) % M;
    const ar = re[a];
    const ai = im[a];
    const br = re[b];
    const bi = im[b];
    const er = (ar + br) / 2;
    const ei = (ai - bi) / 2;
    const or = (ai + bi) / 2;
    const oi = (br - ar) / 2;
    const c = COS_N[k];
    const s = SIN_N[k];
    const xr = er + c * or - s * oi;
    const xi = ei + c * oi + s * or;
    power[k] = xr * xr + xi * xi;
  }
}

export function logMel(audio) {
  const length = audio.length;
  const frames = Math.floor(length / HOP);
  if (frames < 2) {
    throw new Error("audio too short");
  }

  // Pre-emphasis
  const x = new Float32Array(length);
  x[0] = audio[0];
  for (let i = 1; i < length; i++) {
    x[i] = audio[i] - PREEMPH * audio[i - 1];
  }

  const out = new Float32Array(frames * N_MELS);
  const frame = new Float64Array(N_FFT);
  const re = new Float64Array(M);
  const im = new Float64Array(M);
  const power = new Float64Array(N_BINS);

  for (let f = 0; f < frames; f++) {
    const start = f * HOP - N_FFT / 2 + WIN_OFF;
    if (start >= 0 && start + WIN <= length) {
      for (let k = 0; k < WIN; k++) {
        frame[WIN_OFF + k] = x[start + k] * HANN[WIN_OFF + k];
      }
    } else {
      for (let k = 0; k < WIN; k++) {
        const idx = start + k;
        frame[WIN_OFF + k] =
          idx >= 0 && idx < length ? x[idx] * HANN[WIN_OFF + k] : 0;
      }
    }
    powerSpectrum(frame, re, im, power);

    const offset = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      const { lo, w } = SPARSE_MEL[m];
      let sum = 0;
      for (let j = 0; j < w.length; j++) {
        sum += w[j] * power[lo + j];
      }
      out[offset + m] = Math.log(sum + LOG_GUARD);
    }
  }

  // Per-mel-bin normalization over time (unbiased std)
  const mean = new Float64Array(N_MELS);
  const sq = new Float64Array(N_MELS);
  for (let f = 0; f < frames; f++) {
    const base = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      mean[m] += out[base + m];
    }
  }
  for (let m = 0; m < N_MELS; m++) {
    mean[m] /= frames;
  }
  for (let f = 0; f < frames; f++) {
    const base = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      const d = out[base + m] - mean[m];
      sq[m] += d * d;
    }
  }
  const inv = new Float64Array(N_MELS);
  for (let m = 0; m < N_MELS; m++) {
    inv[m] = 1 / (Math.sqrt(sq[m] / (frames - 1)) + EPS);
  }
  for (let f = 0; f < frames; f++) {
    const base = f * N_MELS;
    for (let m = 0; m < N_MELS; m++) {
      out[base + m] = (out[base + m] - mean[m]) * inv[m];
    }
  }

  return { data: out, frames };
}

// Split audio longer than 30 s at the quietest 0.1 s window in the last 5 s
// of each 35 s chunk (matching transformers' CohereAsrFeatureExtractor).
export function splitAudio(audio) {
  const size = CHUNK_S * SAMPLE_RATE;
  const ctx = OVERLAP_S * SAMPLE_RATE;
  if (audio.length <= (CHUNK_S - OVERLAP_S) * SAMPLE_RATE) {
    return [{ start: 0, audio }];
  }

  const chunks = [];
  let idx = 0;
  while (idx < audio.length) {
    if (idx + size >= audio.length) {
      chunks.push([idx, audio.length]);
      break;
    }
    const s = Math.max(idx, idx + size - ctx);
    const e = Math.min(idx + size, audio.length);
    let split = Math.floor((s + e) / 2);
    if (e - s > ENERGY_WIN) {
      let best = Infinity;
      for (let i = s; i < e - ENERGY_WIN; i += ENERGY_WIN) {
        let energy = 0;
        for (let j = i; j < i + ENERGY_WIN; j++) {
          energy += audio[j] * audio[j];
        }
        if (energy < best) {
          best = energy;
          split = i;
        }
      }
    }
    split = Math.max(idx + 1, Math.min(split, audio.length));
    chunks.push([idx, split]);
    idx = split;
  }

  return chunks.map(([a, b]) => ({ start: a, audio: audio.subarray(a, b) }));
}
