// Shared Cache API storage for speech-to-text model weights.
//
// Cached files are stored as slices plus a small manifest written last (its
// presence marks the copy complete). WebKit rejects multi-GB single Cache
// API writes with QuotaExceededError long before the origin quota is
// reached; slice-sized entries work in every engine and also avoid holding
// the whole file in memory during the write.

export const MODEL_CACHE = "resenha-stt-model";

const CACHE_CHUNK_BYTES = 128 * 1024 * 1024;

// The Cache API ignores URL fragments, so slice identity rides a query
// parameter no origin server ever sees.
const CACHE_KEY_PARAM = "resenha_cache";

function cacheKey(url, suffix) {
  return `${url}${url.includes("?") ? "&" : "?"}${CACHE_KEY_PARAM}=${suffix}`;
}

// Fetches one model file with a durable Cache API copy and streamed byte
// progress, returning a disk-backed Blob. The Cache API stores the weights
// on disk, so repeat enables skip the network even when the HTTP cache has
// evicted them; if the cache is unavailable (quota, private browsing) the
// fetch still works, just uncached.
export async function fetchModelBlob(cache, url, filename, onProgress) {
  let blob = cache ? await readCachedFile(cache, url).catch(() => null) : null;
  if (blob) {
    onProgress?.(blob.size, blob.size, filename);
    return blob;
  }

  if (cache) {
    try {
      blob = await downloadIntoCache(cache, url, filename, onProgress);
    } catch {
      // Quota or write failure part-way through; drop the partial copy and
      // fall back to an uncached (in-memory) download.
      await discardCachedFile(cache, url).catch(() => {});
    }
  }
  blob ||= await downloadIntoMemory(url, filename, onProgress);
  return blob;
}

export async function fetchModelFile(cache, url, filename, onProgress) {
  const blob = await fetchModelBlob(cache, url, filename, onProgress);
  return URL.createObjectURL(blob);
}

async function readCachedFile(cache, url) {
  const manifestResponse = await cache.match(cacheKey(url, "manifest"));
  if (!manifestResponse) {
    return null;
  }

  const manifest = await manifestResponse.json();
  const parts = [];
  for (let index = 0; index < manifest.chunks; index++) {
    const slice = await cache.match(cacheKey(url, index));
    if (!slice) {
      return null;
    }
    parts.push(await slice.blob());
  }
  // Blob composition references the cache's disk-backed slices; nothing
  // multi-GB is materialized in memory here.
  return new Blob(parts);
}

async function downloadIntoCache(cache, url, filename, onProgress) {
  // An interrupted earlier download (closed tab) can leave more slices than
  // this download will write; stale higher-index slices must not survive.
  await discardCachedFile(cache, url);

  const reader = await openModelDownload(url, filename, onProgress);

  let chunkCount = 0;
  let parts = [];
  let partBytes = 0;

  const flush = async () => {
    await cache.put(cacheKey(url, chunkCount), new Response(new Blob(parts)));
    chunkCount++;
    parts = [];
    partBytes = 0;
  };

  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    parts.push(value);
    partBytes += value.length;
    reader.reportProgress();
    if (partBytes >= CACHE_CHUNK_BYTES) {
      await flush();
    }
  }
  if (partBytes) {
    await flush();
  }

  await cache.put(
    cacheKey(url, "manifest"),
    new Response(JSON.stringify({ chunks: chunkCount }))
  );

  const blob = await readCachedFile(cache, url);
  if (!blob) {
    throw new Error(`${filename} cache readback failed`);
  }
  return blob;
}

async function downloadIntoMemory(url, filename, onProgress) {
  const reader = await openModelDownload(url, filename, onProgress);

  const parts = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    parts.push(value);
    reader.reportProgress();
  }
  return new Blob(parts);
}

async function openModelDownload(url, filename, onProgress) {
  const network = await fetch(url);
  if (!network.ok) {
    throw new Error(`${filename} fetch failed: ${network.status}`);
  }

  const total = Number(network.headers.get("content-length")) || 0;
  const reader = network.body.getReader();
  let loaded = 0;
  onProgress?.(0, total, filename);

  return {
    async read() {
      const result = await reader.read();
      loaded += result.value?.length || 0;
      return result;
    },
    reportProgress() {
      onProgress?.(loaded, total, filename);
    },
  };
}

// Only one model is kept on disk: switching models (or mirrors) drops the
// previous one's files, which would otherwise pin hundreds of MB to GBs of
// origin storage nobody reads again.
export async function evictOtherModels(cache, urls) {
  const wanted = new Set(urls);
  for (const request of await cache.keys()) {
    const url = new URL(request.url);
    url.searchParams.delete(CACHE_KEY_PARAM);
    if (!wanted.has(url.href)) {
      await cache.delete(request);
    }
  }
}

async function discardCachedFile(cache, url) {
  await cache.delete(cacheKey(url, "manifest"));
  // Slices are contiguous from zero; stop at the first miss.
  for (let index = 0; await cache.delete(cacheKey(url, index)); index++) {
    // deletion happens in the condition
  }
}
