import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildSlaneyMelFilters,
  logMel,
  SAMPLE_RATE,
  splitAudio,
} from "./cohere-features.js";
import {
  CohereTokenizer,
  DECODER_START,
  hasRepetitionLoop,
} from "./cohere-tokenizer.js";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../.."
);

test("buildSlaneyMelFilters produces 128 normalized triangular filters", () => {
  const filters = buildSlaneyMelFilters();
  assert.equal(filters.length, 128);

  for (let m = 0; m < filters.length; m++) {
    const { lo, w } = filters[m];
    assert.ok(w.length > 0, `filter ${m} has nonzero weights`);
    assert.ok(lo >= 0 && lo + w.length <= 257, `filter ${m} stays in 0..256`);
    for (const val of w) {
      assert.ok(val > 0 && Number.isFinite(val));
    }
  }
  // Low-frequency filters are narrow and taller; high-frequency filters span
  // more bins due to log spacing above 1 kHz.
  assert.ok(filters[0].lo < filters[127].lo);
  assert.ok(filters[127].w.length > filters[0].w.length);
});

test("logMel computes normalized 128-bin features and rejects tiny buffers", () => {
  assert.throws(() => logMel(new Float32Array(160)), /audio too short/);

  // 1 second of a 440 Hz sine wave
  const pcm = new Float32Array(SAMPLE_RATE);
  for (let i = 0; i < pcm.length; i++) {
    pcm[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SAMPLE_RATE);
  }
  const { data, frames } = logMel(pcm);
  assert.equal(frames, 100);
  assert.equal(data.length, 100 * 128);

  // Every output value must be finite, and each mel bin is zero-mean.
  for (let m = 0; m < 128; m++) {
    let mean = 0;
    for (let f = 0; f < frames; f++) {
      const v = data[f * 128 + m];
      assert.ok(Number.isFinite(v));
      mean += v;
    }
    mean /= frames;
    assert.ok(Math.abs(mean) < 1e-4, `mel bin ${m} mean=${mean}`);
  }
});

test("splitAudio passes <=30s audio untouched and splits >35s at quiet points", () => {
  const short = new Float32Array(25 * SAMPLE_RATE);
  const single = splitAudio(short);
  assert.equal(single.length, 1);
  assert.equal(single[0].start, 0);
  assert.equal(single[0].audio.length, short.length);

  // 50 s loud signal with a clear silent dip at 32.0..32.5 s (inside 30..35 s).
  const long = new Float32Array(50 * SAMPLE_RATE).fill(0.5);
  long.fill(0, 32 * SAMPLE_RATE, 32.5 * SAMPLE_RATE);
  const chunks = splitAudio(long);
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].start, 0);
  assert.ok(
    chunks[1].start >= 32 * SAMPLE_RATE && chunks[1].start <= 32.5 * SAMPLE_RATE,
    `expected split inside quiet dip, got ${chunks[1].start / SAMPLE_RATE}s`
  );
  assert.equal(chunks[0].audio.length + chunks[1].audio.length, long.length);
});

test("CohereTokenizer decodes SentencePiece pieces, UTF-8 byte tokens, and builds prompts", async () => {
  const json = JSON.parse(
    await readFile(
      path.join(repoRoot, "vendor/stt/cohere-tokenizer.json"),
      "utf8"
    )
  );
  const tok = new CohereTokenizer(json);

  const autoPrompt = tok.buildPrompt({ language: null, mode: "clean" });
  assert.equal(autoPrompt.length, 6);
  assert.equal(autoPrompt[0], DECODER_START);
  assert.equal(autoPrompt[4], tok.id("<|clean|>"));
  assert.equal(autoPrompt[5], tok.id("<|unklang|>"));

  const ptPrompt = tok.buildPrompt({ language: "pt", mode: "verbatim" });
  assert.equal(ptPrompt[4], tok.id("<|verbatim|>"));
  assert.equal(ptPrompt[5], tok.id("<|pt|>"));

  // Synthetic vocab for UTF-8 byte fallback + special-token skipping
  const mini = new CohereTokenizer({
    vocab: ["<pad>", "▁Hello", ",", "▁caf", "<0xC3>", "<0xA9>", "<|eos|>"],
    special: [0, 6],
    ids: { "<|eos|>": 6 },
  });
  assert.equal(mini.decode([0, 1, 2, 3, 4, 5, 6]), "Hello, café");
});

test("hasRepetitionLoop catches degenerate loops without flagging normal repeats", () => {
  assert.equal(hasRepetitionLoop([10, 20, 10, 20, 10, 20]), false);
  assert.equal(hasRepetitionLoop([5, 5, 5, 5, 5]), false);
  assert.equal(hasRepetitionLoop([5, 5, 5, 5, 5, 5]), true);
  assert.equal(
    hasRepetitionLoop([1, 2, 3, 7, 8, 9, 7, 8, 9, 7, 8, 9, 7, 8, 9, 7, 8, 9, 7, 8, 9]),
    true
  );
});
