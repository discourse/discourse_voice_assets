# frozen_string_literal: true

RSpec.describe DiscourseVoiceAssets do
  it "has a version number" do
    expect(DiscourseVoiceAssets::VERSION).not_to be_nil
  end

  it "vendors exactly the declared asset directories" do
    # CI's bundler-cache installs gems into vendor/bundle.
    on_disk =
      Dir
        .children(described_class.vendor_path)
        .select { |c| File.directory?(described_class.vendor_path(c)) } -
        %w[bundle]
    expect(on_disk.sort).to eq(described_class::DIRECTORIES)
  end

  # The consuming plugin references these stable paths directly; renaming or
  # dropping any of them is a breaking change requiring a coordinated bump.
  %w[
    dfn3/dfn3-worklet.js
    dfn3/dfn3.wasm
    dfn3/dfn3-model.bin
    dtln/dtln-worklet.js
    dtln/dtln.wasm
    rnnoise/rnnoise-worklet.js
    rnnoise/rnnoise.wasm
    stt/subtitles-worker.js
    stt/cohere-tokenizer.json
    stt/vad.js
    stt/ort/ort-wasm-simd-threaded.asyncify.js
    stt/ort/ort-wasm-simd-threaded.asyncify.wasm
    stt/vad/silero_vad_v5.onnx
    stt/vad/silero_vad_legacy.onnx
    stt/vad/vad.worklet.bundle.min.js
    livekit/livekit-client.js
    mediapipe/vision_bundle.js
    mediapipe/selfie_segmenter.tflite
    mediapipe/wasm/vision_wasm_internal.js
    mediapipe/wasm/vision_wasm_internal.wasm
    mediapipe/wasm/vision_wasm_nosimd_internal.js
    mediapipe/wasm/vision_wasm_nosimd_internal.wasm
  ].each do |file|
    it "vendors #{file}" do
      expect(File).to exist(described_class.vendor_path(file))
    end
  end
end
