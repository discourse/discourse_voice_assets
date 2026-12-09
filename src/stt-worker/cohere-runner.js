// Cohere Transcribe 2 / 2 Nano inference runner for the subtitles worker.
//
// Runs the quantized FastConformer encoder on ORT WebGPU (preferring fp16
// activations when the adapter supports shader-f16, falling back to fp32),
// and decodes with the native WGSL GpuDecoder (falling back to ORT's fused
// decoder.onnx if the GPU decoder cannot initialize or when backend is "wasm").
// Word-alignment heads (align.onnx) are not downloaded or executed.

import { logMel, SAMPLE_RATE, splitAudio } from "./cohere-features.js";
import { CohereGpuDecoder } from "./cohere-gpu-decoder.js";
import {
  CohereTokenizer,
  EOS_TOKEN,
  hasRepetitionLoop,
} from "./cohere-tokenizer.js";
import { evictOtherModels, fetchModelBlob } from "./model-cache.js";

const MAX_LENGTH = 512;
const MAX_LAYERS = 32;

function sessionOptions(device, gpuOutputs) {
  return {
    executionProviders: [device],
    logSeverityLevel: 3,
    graphOptimizationLevel: "all",
    ...(device === "webgpu" && gpuOutputs.length
      ? {
          preferredOutputLocation: Object.fromEntries(
            gpuOutputs.map((name) => [name, "gpu-buffer"])
          ),
        }
      : {}),
  };
}

async function createSessionWithExternalData(
  ort,
  graphBlob,
  dataFilename,
  dataBlob,
  options
) {
  const graphBytes = new Uint8Array(await graphBlob.arrayBuffer());
  const dataUrl = URL.createObjectURL(dataBlob);
  try {
    return await ort.InferenceSession.create(graphBytes, {
      ...options,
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
  backend = "webgpu",
  language = null,
  mode = "clean",
  onProgress,
}) {
  if (!tokenizerUrl) {
    throw new Error("cohereTokenizerUrl is required for Cohere models");
  }

  const tokenizerResponse = await fetch(tokenizerUrl);
  if (!tokenizerResponse.ok) {
    throw new Error(`cohere tokenizer fetch failed: ${tokenizerResponse.status}`);
  }
  const tokenizer = new CohereTokenizer(await tokenizerResponse.json());

  const wantWasm = backend === "wasm";
  const adapter =
    !wantWasm && "gpu" in navigator
      ? await navigator.gpu.requestAdapter().catch(() => null)
      : null;
  if (!wantWasm && !adapter) {
    throw new Error("WebGPU adapter is not available in this browser");
  }
  const device = adapter ? "webgpu" : "wasm";
  const useF16 = device === "webgpu" && !!adapter.features?.has("shader-f16");
  let encoderFile = useF16 ? "encoder-fp16.onnx" : "encoder.onnx";
  let useCustomDecoder = device === "webgpu";

  const modelUrl = (file) => new URL(`${base}/${file}`, self.location.href).href;

  // Planned downloads for cache eviction and combined progress reporting.
  const plannedFiles = [
    encoderFile,
    `${encoderFile}.data`,
    ...(useCustomDecoder
      ? ["decoder.json", "decoder.bin"]
      : ["decoder.onnx", "decoder.onnx.data"]),
  ];
  const keptUrls = new Set(plannedFiles.map(modelUrl));

  if (cache) {
    await evictOtherModels(cache, [...keptUrls]).catch(() => {});
  }

  const progressMap = new Map();
  let expectedFiles = plannedFiles.length;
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

  // Keep cross K/V on the GPU when decoding on the GPU.
  const encOutputs = device === "webgpu" ? ["cross_k", "cross_v"] : [];
  let encoder;
  try {
    encoder = await createSessionWithExternalData(
      ort,
      blobs[encoderFile],
      `${encoderFile}.data`,
      blobs[`${encoderFile}.data`],
      sessionOptions(device, encOutputs)
    );
  } catch (error) {
    if (encoderFile === "encoder.onnx") {
      throw error;
    }
    // Some browsers/drivers advertise shader-f16 but fail fp16 kernels; fall
    // back to the fp32-activation encoder.
    keptUrls.delete(modelUrl(encoderFile));
    keptUrls.delete(modelUrl(`${encoderFile}.data`));
    progressMap.delete(encoderFile);
    progressMap.delete(`${encoderFile}.data`);
    encoderFile = "encoder.onnx";
    const [fp32Graph, fp32Data] = await Promise.all([
      getBlob("encoder.onnx"),
      getBlob("encoder.onnx.data"),
    ]);
    encoder = await createSessionWithExternalData(
      ort,
      fp32Graph,
      "encoder.onnx.data",
      fp32Data,
      sessionOptions(device, encOutputs)
    );
  }

  const kvOutputs = [
    "present_k",
    "present_v",
    ...[...Array(MAX_LAYERS).keys()].flatMap((i) => [
      `present_k_${i}`,
      `present_v_${i}`,
    ]),
  ];

  let gpuDecoder = null;
  let ortDecoder = null;

  if (useCustomDecoder) {
    try {
      const decMeta = JSON.parse(await blobs["decoder.json"].text());
      const decBin = await blobs["decoder.bin"].arrayBuffer();
      const gpuDevice = await ort.env.webgpu.device;
      gpuDecoder = await CohereGpuDecoder.create(
        gpuDevice,
        decMeta,
        decBin,
        MAX_LENGTH
      );
    } catch {
      // Unexpected WebGPU limits or device-sharing failure: fall back to ORT's
      // fused decoder graph.
      useCustomDecoder = false;
      keptUrls.delete(modelUrl("decoder.json"));
      keptUrls.delete(modelUrl("decoder.bin"));
      progressMap.delete("decoder.json");
      progressMap.delete("decoder.bin");
      const [decGraph, decData] = await Promise.all([
        getBlob("decoder.onnx"),
        getBlob("decoder.onnx.data"),
      ]);
      ortDecoder = await createSessionWithExternalData(
        ort,
        decGraph,
        "decoder.onnx.data",
        decData,
        sessionOptions("webgpu", kvOutputs)
      );
    }
  } else {
    ortDecoder = await createSessionWithExternalData(
      ort,
      blobs["decoder.onnx"],
      "decoder.onnx.data",
      blobs["decoder.onnx.data"],
      sessionOptions(device, kvOutputs)
    );
  }

  // If a fallback occurred, drop the unused files from the cache as well.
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
    if (gpuDecoder) {
      try {
        gpuDecoder.setCross(crossK.gpuBuffer, crossV.gpuBuffer, crossK.dims[2]);
        tokens = await gpuDecoder.decode(prompt, { eos: EOS_TOKEN, maxLength });
      } finally {
        gpuDecoder.clearCross();
        crossK.dispose?.();
        crossV.dispose?.();
      }
    } else {
      tokens = await decodeWithOrt(
        ort,
        ortDecoder,
        crossK,
        crossV,
        prompt,
        maxLength
      );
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

async function decodeWithOrt(ort, decoder, crossK, crossV, prompt, maxLength) {
  const layers = crossK.dims[0];
  const meta = (name) => {
    const entry = decoder.inputMetadata?.find?.((m) => m.name === name);
    return entry?.isTensor ? entry.shape : undefined;
  };
  const [, kvHeads = 4, , headDim = 128] = meta("past_k_0") || [];
  const empty = (shape) =>
    new ort.Tensor("float32", new Float32Array(0), shape);

  let cache = Object.fromEntries(
    [...Array(layers).keys()].flatMap((i) => [
      [`past_k_${i}`, empty([1, kvHeads, 0, headDim])],
      [`past_v_${i}`, empty([1, kvHeads, 0, headDim])],
    ])
  );
  let ids = prompt;
  let past = 0;
  const out = [];

  try {
    while (prompt.length + out.length < maxLength) {
      const feed = {
        input_ids: new ort.Tensor(
          "int64",
          BigInt64Array.from(ids, BigInt),
          [1, ids.length]
        ),
        cross_k: crossK,
        cross_v: crossV,
        seqlens_k: new ort.Tensor(
          "int32",
          Int32Array.of(past + ids.length - 1),
          [1]
        ),
        total_seq_len: new ort.Tensor(
          "int32",
          Int32Array.of(past + ids.length),
          []
        ),
        ...cache,
      };
      const result = await decoder.run(feed);
      past += ids.length;
      for (const t of Object.values(cache)) {
        t.dispose?.();
      }
      cache = Object.fromEntries(
        Object.keys(cache).map((k) => [k, result[k.replace("past", "present")]])
      );
      const logits = result.logits.data;
      let best = 0;
      for (let i = 1; i < logits.length; i++) {
        if (logits[i] > logits[best]) {
          best = i;
        }
      }
      result.logits.dispose?.();
      if (best === EOS_TOKEN) {
        break;
      }
      out.push(best);
      if (hasRepetitionLoop(out)) {
        break;
      }
      ids = [best];
    }
  } finally {
    for (const t of Object.values(cache)) {
      t.dispose?.();
    }
    crossK.dispose?.();
    crossV.dispose?.();
  }

  return out;
}
