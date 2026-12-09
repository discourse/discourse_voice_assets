// Bare specifier on purpose: the build aliases every "onnxruntime-web"
// import (ours and parakeet.js's) to the native WebGPU EP entry, so both
// share one runtime instance.
import * as ort from "onnxruntime-web";
import { fromUrls } from "parakeet.js";
import { loadCohereModel } from "./cohere-runner.js";
import {
  evictOtherModels,
  fetchModelFile,
  MODEL_CACHE,
} from "./model-cache.js";

// Dedicated Worker owning the ASR model for live subtitles. The main thread's
// SubtitlesManager sends one init message, then VAD-committed utterance
// windows ({type:"transcribe"}); results come back as captions. Protocol
// mirrors the noise-suppression worklet contract: init → progress*/ready |
// error, so the UI can show download progress and flip the toggle off on any
// failure.
//
// Supports two model families selected by `config.engine`:
//   - "parakeet" (default): Parakeet TDT exports with a single-file,
//     MatMulNBits-quantized encoder on WebGPU and int8 decoder on
//     single-threaded WASM (multithreaded ort-wasm needs SharedArrayBuffer and
//     therefore COOP/COEP headers Discourse doesn't set).
//   - "cohere": Cohere Transcribe 2 / 2 Nano quantized ONNX exports with an
//     externalized FastConformer encoder on WebGPU (fp16 when shader-f16 is
//     available, fp32 fallback) and native WGSL GpuDecoder (ORT decoder.onnx
//     fallback).
const PARAKEET_FILES = {
  encoder: "encoder-model.onnx",
  decoder: "decoder_joint-model.int8.onnx",
  tokenizer: "vocab.txt",
};
const SAMPLE_RATE = 16000;

// Utterances shorter than this are VAD noise; transcribing them wastes an
// encoder pass and tends to hallucinate short filler words.
const MIN_UTTERANCE_SECONDS = 0.4;

// Backpressure: on a machine slower than the incoming speech the queue grows
// without bound and captions drift minutes behind live audio. Jobs are
// stamped when the main thread posts them and dropped at execution time once
// they are too old to still be worth showing — losing a line beats being
// permanently behind. Interims go stale almost immediately (a newer snapshot
// or the final supersedes them); finals get a longer grace.
const INTERIM_MAX_LAG_MS = 3_000;
const FINAL_MAX_LAG_MS = 15_000;

// Sustained-throughput tracking: an EMA of the realtime factor (transcribe
// time / audio duration). When the model can't keep up, the main thread is
// told to stop producing interim snapshots entirely (finals only), roughly
// halving the work; interims resume once there is comfortable headroom.
const RTF_SLOW_THRESHOLD = 1.0;
const RTF_RECOVER_THRESHOLD = 0.6;
const RTF_EMA_ALPHA = 0.3;
let rtfEma = null;
let reportedSlow = false;

let model = null;
let queue = Promise.resolve();

// Interim (mid-utterance) jobs are coalesced: only the newest snapshot per
// speaker is worth transcribing, and nothing interim may run once the
// utterance's final pass has been queued behind it.
const latestInterimJob = new Map();
const lastFinalUtterance = new Map();

// Bumped by a flush (speaker detached / room left); queued jobs from an
// older generation are discarded instead of transcribed.
const speakerGeneration = new Map();

self.onmessage = (event) => {
  const message = event.data;
  if (message?.type === "init") {
    initialize(message.config);
  } else if (message?.type === "transcribe") {
    enqueue(message);
  } else if (message?.type === "flush") {
    flushSpeaker(message);
  }
};

function flushSpeaker({ roomId, userId }) {
  const speaker = `${roomId}:${userId}`;
  speakerGeneration.set(speaker, (speakerGeneration.get(speaker) || 0) + 1);
  latestInterimJob.delete(speaker);
  lastFinalUtterance.delete(speaker);
}

async function loadParakeetModel({ base, cache, backend, onProgress }) {
  const urls = Object.fromEntries(
    Object.entries(PARAKEET_FILES).map(([role, name]) => [
      role,
      new URL(`${base}/${name}`, self.location.href).href,
    ])
  );

  if (cache) {
    await evictOtherModels(cache, Object.values(urls)).catch(() => {});
  }
  const file = (role) =>
    fetchModelFile(cache, urls[role], PARAKEET_FILES[role], (loaded, total) =>
      onProgress({ loaded, total, file: PARAKEET_FILES[role] })
    );

  return fromUrls({
    // Must be a mode parakeet.js maps to execution providers
    // ("webgpu-hybrid"/"webgpu-strict"/"wasm"): the bare "webgpu" alias
    // falls through its EP selection, leaving executionProviders empty,
    // and onnxruntime-web then silently runs the encoder on the CPU EP.
    backend: backend || "webgpu-hybrid",
    cpuThreads: 1,
    progress: ({ loaded, total, file: name }) =>
      onProgress({ loaded, total, file: name }),
    encoderUrl: await file("encoder"),
    decoderUrl: await file("decoder"),
    tokenizerUrl: await file("tokenizer"),
    preprocessorBackend: "js",
  });
}

async function initialize(config) {
  try {
    if (config.backend !== "wasm" && !navigator.gpu) {
      throw new Error("WebGPU is not available in this browser");
    }
    if (!config.modelBaseUrl) {
      throw new Error("modelBaseUrl is required");
    }

    // Explicit URLs (not a directory prefix) for the ort runtime, set on
    // the bundled ort instance directly: the library's wasmPaths option is
    // never applied, and it falls back to a jsdelivr CDN when env is unset.
    // The glue ships under a .js name — nginx serves .mjs as
    // application/octet-stream, which module imports hard-reject.
    ort.env.wasm.wasmPaths = {
      mjs: config.ortWasmJsUrl,
      wasm: config.ortWasmBinaryUrl,
    };
    ort.env.wasm.numThreads = 1;

    const base = config.modelBaseUrl.replace(/\/$/, "");
    const cache = await caches.open(MODEL_CACHE).catch(() => null);
    const onProgress = ({ loaded, total, file }) =>
      self.postMessage({ type: "progress", loaded, total, file });

    const engine = config.engine || "parakeet";
    if (engine === "cohere") {
      model = await loadCohereModel({
        ort,
        base,
        tokenizerUrl: config.cohereTokenizerUrl,
        cache,
        backend: config.backend || "webgpu",
        language: config.language ?? null,
        mode: config.mode || "clean",
        onProgress,
      });
    } else if (engine === "parakeet") {
      model = await loadParakeetModel({
        base,
        cache,
        backend: config.backend,
        onProgress,
      });
    } else {
      throw new Error(`unsupported STT engine: ${engine}`);
    }

    // Warm-up: catches broken backends now and primes the WebGPU pipelines
    // so the first real caption isn't slow.
    await model.transcribe(new Float32Array(SAMPLE_RATE), SAMPLE_RATE);

    self.postMessage({ type: "ready" });
  } catch (error) {
    model = null;
    self.postMessage({
      type: "error",
      message: String(error?.message || error),
    });
  }
}

function enqueue({ jobId, roomId, userId, utteranceId, interim, pcm, sentAt }) {
  const audio = new Float32Array(pcm);
  if (!model || audio.length < SAMPLE_RATE * MIN_UTTERANCE_SECONDS) {
    return;
  }

  const speaker = `${roomId}:${userId}`;
  const generation = speakerGeneration.get(speaker) || 0;
  if (interim) {
    latestInterimJob.set(speaker, jobId);
  } else {
    lastFinalUtterance.set(speaker, utteranceId);
  }

  // One job at a time: the model is stateless across jobs but a single
  // WebGPU queue serves everyone, and captions should arrive in order.
  queue = queue
    .then(async () => {
      // The speaker was flushed (detached, or their room was left) while
      // this job sat in the queue.
      if ((speakerGeneration.get(speaker) || 0) !== generation) {
        return;
      }

      // Superseded by a newer snapshot (or by the utterance's own final
      // pass) while waiting in the queue.
      if (
        interim &&
        (latestInterimJob.get(speaker) !== jobId ||
          (lastFinalUtterance.get(speaker) ?? -1) >= utteranceId)
      ) {
        return;
      }

      // Too old to still be live captioning: drop it and snap back to the
      // present instead of falling ever further behind. A dropped final
      // still emits an empty caption so any provisional line it would have
      // replaced gets withdrawn.
      const lag = sentAt ? Date.now() - sentAt : 0;
      if (lag > (interim ? INTERIM_MAX_LAG_MS : FINAL_MAX_LAG_MS)) {
        if (!interim) {
          self.postMessage({
            type: "caption",
            jobId,
            roomId,
            userId,
            utteranceId,
            interim: false,
            text: "",
          });
        }
        return;
      }

      const startedAt = Date.now();
      const result = await model.transcribe(audio, SAMPLE_RATE);
      trackThroughput(Date.now() - startedAt, audio.length);
      const text = result?.utterance_text ?? result?.text ?? "";
      // eslint-disable-next-line no-console
      console.debug(
        "[resenha] stt result",
        JSON.stringify({
          text,
          interim: !!interim,
          samples: audio.length,
          metrics: result?.metrics,
        })
      );
      self.postMessage({
        type: "caption",
        jobId,
        roomId,
        userId,
        utteranceId,
        interim: !!interim,
        text,
      });
    })
    .catch((error) => {
      self.postMessage({
        type: "job-error",
        jobId,
        roomId,
        userId,
        message: String(error?.message || error),
      });
    });
}

// Tells the main thread when transcription is running slower than realtime
// (with hysteresis so the signal doesn't flap) so it can shed the optional
// interim passes and keep finals flowing.
function trackThroughput(elapsedMs, samples) {
  const rtf = elapsedMs / 1000 / (samples / SAMPLE_RATE);
  rtfEma = rtfEma === null ? rtf : rtfEma + RTF_EMA_ALPHA * (rtf - rtfEma);

  const slow = reportedSlow
    ? rtfEma > RTF_RECOVER_THRESHOLD
    : rtfEma > RTF_SLOW_THRESHOLD;
  if (slow !== reportedSlow) {
    reportedSlow = slow;
    self.postMessage({ type: "throughput", slow });
  }
}
