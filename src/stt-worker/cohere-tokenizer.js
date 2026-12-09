// Minimal decode-only SentencePiece tokenizer for Cohere Transcribe 2 / 2 Nano:
// "▁" -> space, <0xXX> byte fallback, skip special tokens.
// Adapted from rjwittams/earshot (Apache 2.0).

export const DECODER_START = 13764; // "▁"
export const EOS_TOKEN = 3;

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder();

export class CohereTokenizer {
  constructor({ vocab, special, ids }) {
    this.vocab = vocab;
    this.special = new Set(special);
    this.ids = ids;
  }

  id(token) {
    const tokenId = this.ids[token];
    if (tokenId === undefined) {
      throw new Error(`unknown token ${token}`);
    }
    return tokenId;
  }

  buildPrompt({ language = null, mode = "clean" } = {}) {
    return [
      DECODER_START,
      this.id("<|startofcontext|>"),
      this.id("<|startoftranscript|>"),
      this.id("<|pnc|>"),
      this.id(`<|${mode}|>`),
      this.id(language ? `<|${language}|>` : "<|unklang|>"),
    ];
  }

  decode(tokens) {
    const bytes = [];
    for (const token of tokens) {
      if (this.special.has(token)) {
        continue;
      }
      const piece = this.vocab[token];
      if (!piece) {
        continue;
      }
      const byteMatch = /^<0x([0-9A-Fa-f]{2})>$/.exec(piece);
      if (byteMatch) {
        bytes.push(parseInt(byteMatch[1], 16));
      } else {
        for (const b of TEXT_ENCODER.encode(piece.replaceAll("▁", " "))) {
          bytes.push(b);
        }
      }
    }
    const text = TEXT_DECODER.decode(new Uint8Array(bytes));
    return text.startsWith(" ") ? text.slice(1) : text;
  }
}

// Conservative degenerate repetition-loop detector for autoregressive decoding.
// Triggers only when the tail repeats the exact same 1..8 token n-gram at
// least `minRepeats` consecutive times (default 6), so ordinary speech
// repetitions ("yeah yeah", "very, very") are never truncated while runaway
// hallucination loops on noisy audio stop early.
export function hasRepetitionLoop(tokens, maxNgram = 8, minRepeats = 6) {
  const len = tokens.length;
  for (let n = 1; n <= maxNgram; n++) {
    const needed = n * minRepeats;
    if (len < needed) {
      continue;
    }
    let repeating = true;
    const base = len - n;
    for (let r = 1; r < minRepeats && repeating; r++) {
      const start = len - (r + 1) * n;
      for (let k = 0; k < n; k++) {
        if (tokens[start + k] !== tokens[base + k]) {
          repeating = false;
          break;
        }
      }
    }
    if (repeating) {
      return true;
    }
  }
  return false;
}
