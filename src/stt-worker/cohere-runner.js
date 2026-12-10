// Cohere Transcribe 2 / 2 Nano inference runner for the subtitles worker.
//
// WebGPU only: runs the quantized FastConformer encoder on ORT WebGPU
// (preferring fp16 activations when the adapter supports shader-f16, falling
// back to fp32 on WebGPU), and decodes with the native WGSL CohereGpuDecoder
// (decoder.bin + decoder.json). Word-alignment heads (align.onnx) are not
// downloaded or executed.

import { logMel, SAMPLE_RATE, splitAudio } from "./cohere-features.js";
import { CohereGpuDecoder } from "./cohere-gpu-decoder.js";
import { CohereTokenizer, EOS_TOKEN } from "./cohere-tokenizer.js";
import { evictOtherModels, fetchModelBlob } from "./model-cache.js";

const MAX_LENGTH = 512;

function encoderSessionOptions() {
  return {
    executionProviders: ["webgpu"],
    logSeverityLevel: 3,
    graphOptimizationLevel: "all",
    preferredOutputLocation: {
      cross_k: "gpu-buffer",
      cross_v: "gpu-buffer",
    },
  };
}

async function createEncoderSession(ort, graphBlob, dataFilename, dataBlob) {
  const graphBytes = new Uint8Array(await graphBlob.arrayBuffer());
  const dataUrl = URL.createObjectURL(dataBlob);
  try {
    return await ort.InferenceSession.create(graphBytes, {
      ...encoderSessionOptions(),
      externalData: [{ path: dataFilename, data: dataUrl }],
    });
  } finally {
    URL.revokeObjectURL(dataUrl);
  }
}

export async function loadCohereModel({
  ort,
  base,
  tokenizerUrl,
  cache,
  language = null,
  mode = "clean",
  onProgress,
}) {
  if (!tokenizerUrl) {
    throw new Error("cohereTokenizerUrl is required for Cohere models");
  }

  const adapter = await navigator.gpu?.requestAdapter?.().catch(() => null);
  if (!adapter) {
    throw new Error("WebGPU adapter is not available in this browser");
  }

  const tokenizerResponse = await fetch(tokenizerUrl);
  if (!tokenizerResponse.ok) {
    throw new Error(
      `cohere tokenizer fetch failed: ${tokenizerResponse.status}`
    );
  }
  const tokenizer = new CohereTokenizer(await tokenizerResponse.json());

  const useF16 = !!adapter.features?.has("shader-f16");
  let encoderFile = useF16 ? "encoder-fp16.onnx" : "encoder.onnx";

  const modelUrl = (file) => new URL(`${base}/${file}`, self.location.href).href;

  // Planned downloads for cache eviction and combined progress reporting.
  const plannedFiles = [
    encoderFile,
    `${encoderFile}.data`,
    "decoder.json",
    "decoder.bin",
  ];
  const keptUrls = new Set(plannedFiles.map(modelUrl));

  if (cache) {
    await evictOtherModels(cache, [...keptUrls]).catch(() => {});
  }

  const progressMap = new Map();
  const expectedFiles = plannedFiles.length;
  let lastReportedPercent = -1;
  const reportCombined = (filename, loaded, total) => {
    progressMap.set(filename, { loaded, total });
    if (progressMap.size < expectedFiles) {
      return;
    }
    let sumLoaded = 0;
    let sumTotal = 0;
    for (const entry of progressMap.values()) {
      sumLoaded += entry.loaded;
      sumTotal += entry.total;
    }
    if (sumTotal > 0) {
      const percent = Math.min(100, Math.floor((sumLoaded / sumTotal) * 100));
      if (percent !== lastReportedPercent) {
        lastReportedPercent = percent;
        onProgress?.({ loaded: sumLoaded, total: sumTotal, file: filename });
      }
    }
  };

  const getBlob = (file) => {
    const url = modelUrl(file);
    keptUrls.add(url);
    return fetchModelBlob(cache, url, file, (loaded, total) =>
      reportCombined(file, loaded, total)
    );
  };

  const blobs = Object.fromEntries(
    await Promise.all(
      plannedFiles.map(async (file) => [file, await getBlob(file)])
    )
  );

  let encoder;
  try {
    encoder = await createEncoderSession(
      ort,
      blobs[encoderFile],
      `${encoderFile}.data`,
      blobs[`${encoderFile}.data`]
    );
  } catch (error) {
    if (encoderFile === "encoder.onnx") {
      throw error;
    }
    // Some browsers/drivers advertise shader-f16 but fail fp16 kernels; fall
    // back to the fp32-activation encoder on WebGPU.
    keptUrls.delete(modelUrl(encoderFile));
    keptUrls.delete(modelUrl(`${encoderFile}.data`));
    progressMap.delete(encoderFile);
    progressMap.delete(`${encoderFile}.data`);
    encoderFile = "encoder.onnx";
    const [fp32Graph, fp32Data] = await Promise.all([
      getBlob("encoder.onnx"),
      getBlob("encoder.onnx.data"),
    ]);
    encoder = await createEncoderSession(
      ort,
      fp32Graph,
      "encoder.onnx.data",
      fp32Data
    );
  }

  const decMeta = JSON.parse(await blobs["decoder.json"].text());
  const decBin = await blobs["decoder.bin"].arrayBuffer();
  const gpuDevice = await ort.env.webgpu.device;
  const gpuDecoder = await CohereGpuDecoder.create(
    gpuDevice,
    decMeta,
    decBin,
    MAX_LENGTH
  );

  // If encoder fell back from fp16 to fp32, drop the unused fp16 files too.
  if (cache) {
    await evictOtherModels(cache, [...keptUrls]).catch(() => {});
  }

  const prompt = tokenizer.buildPrompt({ language, mode });

  async function transcribeChunk(audio) {
    const { data, frames } = logMel(audio);
    const feats = new ort.Tensor("float32", data, [1, frames, 128]);
    let enc;
    try {
      enc = await encoder.run({ features: feats }, ["cross_k", "cross_v"]);
    } finally {
      feats.dispose?.();
    }

    const crossK = enc.cross_k;
    const crossV = enc.cross_v;
    const audioSeconds = audio.length / SAMPLE_RATE;
    const maxLength = Math.min(
      MAX_LENGTH,
      prompt.length + Math.max(64, Math.ceil(audioSeconds * 16))
    );

    let tokens;
    try {
      gpuDecoder.setCross(crossK.gpuBuffer, crossV.gpuBuffer, crossK.dims[2]);
      tokens = await gpuDecoder.decode(prompt, { eos: EOS_TOKEN, maxLength });
    } finally {
      gpuDecoder.clearCross();
      crossK.dispose?.();
      crossV.dispose?.();
    }

    return tokenizer.decode(tokens).trim();
  }

  return {
    async transcribe(audio) {
      const chunks = splitAudio(audio);
      const parts = [];
      for (const chunk of chunks) {
        if (chunk.audio.length < 320) {
          continue;
        }
        const text = await transcribeChunk(chunk.audio);
        if (text) {
          parts.push(text);
        }
      }
      return { text: parts.join(" ") };
    },
  };
}
