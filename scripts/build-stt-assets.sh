#!/usr/bin/env bash
#
# Builds the speech-to-text assets behind live subtitles:
#   1. subtitles-worker.js — parakeet.js + Cohere Transcribe 2 (native WGSL
#      decoder + ORT fallback) + onnxruntime-web's native WebGPU EP entry
#      bundled into a classic Worker script (esbuild)
#   2. vad.js — @ricky0123/vad-web (Silero VAD) + onnxruntime-web bundled as
#      an ES module, dynamic-import()ed on the main thread
#   3. cohere-tokenizer.json — minimal SentencePiece vocab + prompt IDs
#      extracted from pinned CohereLabs/cohere-transcribe-2.0-nano (Apache 2.0),
#      shared by Cohere Transcribe 2 and Cohere Transcribe 2 Nano
#   4. The onnxruntime runtime pair + the VAD model/worklet, under stable
#      names (the consuming plugin serves everything from a gem-version-
#      stamped URL). The ort module glue ships under a .js name:
#      nginx serves .mjs as application/octet-stream, which module imports
#      hard-reject, so nothing user-facing may carry a .mjs extension.
#
# Model weights (~200 MB–1.3 GB per model) are NOT built or committed: they
# come from HuggingFace at runtime (or a live_stt_model_base_url mirror).
#
# Versions are pinned via package.json devDependencies (parakeet.js,
# @ricky0123/vad-web) and the commit/SHA-256 below. Commit vendor/stt/.

set -euo pipefail

COHERE_TOKENIZER_REV="5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
COHERE_TOKENIZER_URL="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/${COHERE_TOKENIZER_REV}/tokenizer.json"
COHERE_TOKENIZER_SHA256="e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUTPUT_DIR="${GEM_ROOT}/vendor/stt"

cd "${GEM_ROOT}"
pnpm install --silent

pkg_version() {
  node -p "JSON.parse(require('fs').readFileSync('node_modules/$1/package.json')).version"
}

PARAKEET_ORT_VERSION="$(pkg_version onnxruntime-web)"
VAD_VERSION="$(pkg_version "@ricky0123/vad-web")"
VAD_ORT_VERSION="$(pkg_version "@ricky0123/vad-web/node_modules/onnxruntime-web" 2>/dev/null || pkg_version onnxruntime-web)"

echo "==> Step 1: Bundle the transcription worker (parakeet.js + Cohere Transcribe 2 + ort ${PARAKEET_ORT_VERSION})"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
WORKER_TMP="${TMP_DIR}/subtitles-worker.js"
VAD_TMP="${TMP_DIR}/vad.js"
COHERE_RAW_TOK="${TMP_DIR}/cohere-raw-tokenizer.json"
COHERE_TOK_TMP="${TMP_DIR}/cohere-tokenizer.json"

# parakeet.js imports the default (JSEP) entry; the alias swaps it for the
# native WebGPU EP build, whose MatMulNBits handles the 2-bit and 4-bit
# encoders JSEP rejects or mis-executes.
pnpm exec esbuild "${GEM_ROOT}/src/stt-worker/worker.js" \
  --bundle --format=iife --minify \
  --alias:onnxruntime-web=onnxruntime-web/webgpu \
  --outfile="${WORKER_TMP}"

echo "==> Step 2: Bundle the VAD module (@ricky0123/vad-web ${VAD_VERSION})"

pnpm exec esbuild "${GEM_ROOT}/src/stt-worker/vad-entry.js" \
  --bundle --format=esm --minify --outfile="${VAD_TMP}"

echo "==> Step 3: Fetch and compact Cohere Transcribe 2 tokenizer (${COHERE_TOKENIZER_REV:0:12})"

curl -fsSL "${COHERE_TOKENIZER_URL}" -o "${COHERE_RAW_TOK}"
echo "${COHERE_TOKENIZER_SHA256}  ${COHERE_RAW_TOK}" | sha256sum -c -
node -e '
const fs = require("node:fs");
const raw = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const entries = Object.entries(raw.model.vocab);
const vocab = new Array(entries.length);
for (const [piece, id] of entries) {
  vocab[id] = piece;
}
const special = raw.added_tokens
  .filter((t) => t.special)
  .map((t) => t.id)
  .sort((a, b) => a - b);
const ids = {};
for (const piece of vocab) {
  if (piece && piece.startsWith("<|")) {
    ids[piece] = raw.model.vocab[piece];
  }
}
fs.writeFileSync(process.argv[2], JSON.stringify({ vocab, special, ids }));
' "${COHERE_RAW_TOK}" "${COHERE_TOK_TMP}"

echo "==> Step 4: Emit assets"

if [ "${VAD_ORT_VERSION}" != "${PARAKEET_ORT_VERSION}" ]; then
  echo "ERROR: vad-web resolved onnxruntime-web ${VAD_ORT_VERSION}, expected ${PARAKEET_ORT_VERSION}." >&2
  echo "       Both bundles must share one runtime dir; align the pins." >&2
  exit 1
fi

rm -rf "${OUTPUT_DIR}"
ORT_DIR="ort"
VAD_DIR="vad"
mkdir -p "${OUTPUT_DIR}/${ORT_DIR}" "${OUTPUT_DIR}/${VAD_DIR}"

install -m 644 "${WORKER_TMP}" "${OUTPUT_DIR}/subtitles-worker.js"
install -m 644 "${VAD_TMP}" "${OUTPUT_DIR}/vad.js"
install -m 644 "${COHERE_TOK_TMP}" "${OUTPUT_DIR}/cohere-tokenizer.json"

# One runtime pair serves both consumers via explicit {mjs, wasm} URLs; the
# asyncify build (what the webgpu entry loads) is a superset of the plain
# wasm one, so the VAD's wasm-only frontend runs on it too.
install -m 644 node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm \
  "${OUTPUT_DIR}/${ORT_DIR}/ort-wasm-simd-threaded.asyncify.wasm"
install -m 644 node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs \
  "${OUTPUT_DIR}/${ORT_DIR}/ort-wasm-simd-threaded.asyncify.js"

install -m 644 node_modules/@ricky0123/vad-web/dist/silero_vad_v5.onnx \
  node_modules/@ricky0123/vad-web/dist/silero_vad_legacy.onnx \
  node_modules/@ricky0123/vad-web/dist/vad.worklet.bundle.min.js \
  "${OUTPUT_DIR}/${VAD_DIR}/"

echo "==> Build complete!"
ls -la "${OUTPUT_DIR}"
