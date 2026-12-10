/**
 * Shared binary weight loader (int8 per-row quantized, fp16, fp32, u8)
 * and fast Float32Array linear-algebra primitives for Pure Local Brain studios.
 */
(function (global) {
  "use strict";

  function fp16ToFp32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) {
      return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    } else if (e === 0x1f) {
      return f ? NaN : (s ? -Infinity : Infinity);
    }
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  /**
   * Fetch a binary weight pack (.json manifest + .bin buffer) with progress callback.
   * Each tensor entry in manifest.tensors:
   *   { name, dtype: "f32"|"f16"|"i8_row"|"u8"|"i32", shape: [...], offset, length, scale_offset?, scale_length? }
   */
  async function loadWeightPack(manifestUrl, binUrl, onProgress) {
    const mResp = await fetch(manifestUrl);
    if (!mResp.ok) throw new Error(`Failed to load manifest ${manifestUrl}: ${mResp.status}`);
    const manifest = await mResp.json();

    const bResp = await fetch(binUrl);
    if (!bResp.ok) throw new Error(`Failed to load weights ${binUrl}: ${bResp.status}`);

    let buf;
    if (bResp.body && onProgress) {
      const total = Number(bResp.headers.get("Content-Length") || manifest.total_bytes || 0);
      const reader = bResp.body.getReader();
      const chunks = [];
      let received = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        onProgress(received, total);
      }
      const merged = new Uint8Array(received);
      let pos = 0;
      for (const c of chunks) {
        merged.set(c, pos);
        pos += c.byteLength;
      }
      buf = merged.buffer;
    } else {
      buf = await bResp.arrayBuffer();
      if (onProgress) onProgress(buf.byteLength, buf.byteLength);
    }

    const tensors = {};
    for (const t of manifest.tensors) {
      if (t.dtype === "f32") {
        tensors[t.name] = {
          data: new Float32Array(buf, t.offset, t.length),
          shape: t.shape,
          dtype: "f32",
        };
      } else if (t.dtype === "u8") {
        tensors[t.name] = {
          data: new Uint8Array(buf, t.offset, t.length),
          shape: t.shape,
          dtype: "u8",
        };
      } else if (t.dtype === "i32") {
        tensors[t.name] = {
          data: new Int32Array(buf, t.offset, t.length),
          shape: t.shape,
          dtype: "i32",
        };
      } else if (t.dtype === "f16") {
        const u16 = new Uint16Array(buf, t.offset, t.length);
        const f32 = new Float32Array(t.length);
        for (let i = 0; i < t.length; i++) f32[i] = fp16ToFp32(u16[i]);
        tensors[t.name] = { data: f32, shape: t.shape, dtype: "f32" };
      } else if (t.dtype === "i8_row") {
        // Keep int8 quantized + float32 per-row scales (saves 4x RAM and speeds up GEMV!)
        const q = new Int8Array(buf, t.offset, t.length);
        const scales = new Float32Array(buf, t.scale_offset, t.scale_length);
        tensors[t.name] = {
          q,
          scales,
          shape: t.shape,
          dtype: "i8_row",
        };
      } else {
        throw new Error(`Unsupported dtype: ${t.dtype}`);
      }
    }

    return { meta: manifest.meta || {}, tensors };
  }

  /** Dequantize an i8_row tensor to Float32Array (when needed for transpose or training). */
  function toFloat32(t) {
    if (t.dtype === "f32") return t.data;
    if (t.dtype === "i8_row") {
      const rows = t.scales.length;
      const cols = t.q.length / rows;
      const out = new Float32Array(t.q.length);
      const q = t.q;
      const sc = t.scales;
      for (let r = 0; r < rows; r++) {
        const s = sc[r];
        const base = r * cols;
        for (let c = 0; c < cols; c++) {
          out[base + c] = q[base + c] * s;
        }
      }
      return out;
    }
    throw new Error(`Cannot convert ${t.dtype} to Float32`);
  }

  /**
   * Compute y = W @ x + b (or y += alpha * W @ x), where W has shape [M, K] (row-major).
   * Supports both f32 and i8_row tensors.
   */
  function matvec(W, x, out, b = null, add = false) {
    const M = W.shape[0];
    const K = W.shape[1];
    if (!out) out = new Float32Array(M);
    if (W.dtype === "i8_row") {
      const q = W.q;
      const sc = W.scales;
      for (let r = 0; r < M; r++) {
        let sum = 0.0;
        const base = r * K;
        let c = 0;
        for (; c + 3 < K; c += 4) {
          sum +=
            q[base + c] * x[c] +
            q[base + c + 1] * x[c + 1] +
            q[base + c + 2] * x[c + 2] +
            q[base + c + 3] * x[c + 3];
        }
        for (; c < K; c++) sum += q[base + c] * x[c];
        const val = sum * sc[r] + (b ? b[r] : 0.0);
        out[r] = add ? out[r] + val : val;
      }
    } else {
      const d = W.data;
      for (let r = 0; r < M; r++) {
        let sum = 0.0;
        const base = r * K;
        let c = 0;
        for (; c + 3 < K; c += 4) {
          sum +=
            d[base + c] * x[c] +
            d[base + c + 1] * x[c + 1] +
            d[base + c + 2] * x[c + 2] +
            d[base + c + 3] * x[c + 3];
        }
        for (; c < K; c++) sum += d[base + c] * x[c];
        const val = sum + (b ? b[r] : 0.0);
        out[r] = add ? out[r] + val : val;
      }
    }
    return out;
  }

  /**
   * Compute y = x @ W + b (i.e. W^T @ x + b), where W has shape [K, M] (row-major).
   */
  function vecmat(x, W, out, b = null, add = false) {
    const K = W.shape[0];
    const M = W.shape[1];
    if (!out) out = new Float32Array(M);
    if (!add) {
      if (b) {
        for (let m = 0; m < M; m++) out[m] = b[m];
      } else {
        out.fill(0.0);
      }
    } else if (b) {
      for (let m = 0; m < M; m++) out[m] += b[m];
    }
    if (W.dtype === "i8_row") {
      const q = W.q;
      const sc = W.scales;
      for (let k = 0; k < K; k++) {
        const xv = x[k];
        if (xv === 0) continue;
        const scaled = xv * sc[k];
        const base = k * M;
        let m = 0;
        for (; m + 3 < M; m += 4) {
          out[m] += scaled * q[base + m];
          out[m + 1] += scaled * q[base + m + 1];
          out[m + 2] += scaled * q[base + m + 2];
          out[m + 3] += scaled * q[base + m + 3];
        }
        for (; m < M; m++) out[m] += scaled * q[base + m];
      }
    } else {
      const d = W.data;
      for (let k = 0; k < K; k++) {
        const xv = x[k];
        if (xv === 0) continue;
        const base = k * M;
        let m = 0;
        for (; m + 3 < M; m += 4) {
          out[m] += xv * d[base + m];
          out[m + 1] += xv * d[base + m + 1];
          out[m + 2] += xv * d[base + m + 2];
          out[m + 3] += xv * d[base + m + 3];
        }
        for (; m < M; m++) out[m] += xv * d[base + m];
      }
    }
    return out;
  }

  function sigmoid(x) {
    return 1.0 / (1.0 + Math.exp(-x));
  }

  function softmax(logits, temp = 1.0) {
    const n = logits.length;
    const out = new Float32Array(n);
    let mx = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = logits[i] / temp;
      if (v > mx) mx = v;
    }
    let s = 0.0;
    for (let i = 0; i < n; i++) {
      const e = Math.exp(logits[i] / temp - mx);
      out[i] = e;
      s += e;
    }
    const inv = 1.0 / (s + 1e-12);
    for (let i = 0; i < n; i++) out[i] *= inv;
    return out;
  }

  function argmax(arr) {
    let best = 0;
    let bestV = arr[0];
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] > bestV) {
        bestV = arr[i];
        best = i;
      }
    }
    return best;
  }

  function l2norm(arr) {
    let s = 0.0;
    for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
    return Math.sqrt(s);
  }

  global.LBWeights = {
    loadWeightPack,
    toFloat32,
    matvec,
    vecmat,
    sigmoid,
    softmax,
    argmax,
    l2norm,
  };
})(typeof window !== "undefined" ? window : globalThis);
