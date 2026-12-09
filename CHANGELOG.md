## [Unreleased]

## [0.3.0] - 2026-12-09

- Add Cohere Transcribe 2 / 2 Nano speech-to-text support (`engine: "cohere"`) alongside Parakeet (`engine: "parakeet"`, default).
- Runs Cohere's quantized FastConformer encoder on ORT 1.30's WebGPU EP (fp16 activations when `shader-f16` is available, fp32 fallback) with a native WGSL WebGPU decoder (`decoder.bin` + `decoder.json`, adapted from `rjwittams/earshot`, falling back to ORT's fused `decoder.onnx`).
- Vendor `stt/cohere-tokenizer.json` (Apache 2.0, derived from pinned `CohereLabs/cohere-transcribe-2.0-nano`), lazy-fetched only when a Cohere model is active.

## [0.2.0] - 2026-10-09

- Speech-to-text runs on onnxruntime-web 1.30's native WebGPU execution provider, which can run quantized (2-bit and 4-bit MatMulNBits) Parakeet encoders such as Parakeet Ultra and Redux.
- **Breaking:** the ORT runtime pair is now `stt/ort/ort-wasm-simd-threaded.asyncify.{js,wasm}` (was `.jsep`).
- **Breaking:** the subtitles worker no longer has a default model or fp16/fp32 encoder selection. `init` requires `modelBaseUrl`, pointing at a directory with `encoder-model.onnx` (single file), `decoder_joint-model.int8.onnx` and `vocab.txt`. `encoderQuant`/`decoderQuant` are ignored.
- The worker keeps only the current model in its Cache API store, evicting files from any other model or mirror (including old multi-GB fp32 copies).

## [0.1.0] - 2026-08-31

- Initial release: assets extracted from the resenha plugin (noise-suppression engines, speech-to-text runtime, MediaPipe segmentation, livekit-client bundle) plus their build toolchain.
