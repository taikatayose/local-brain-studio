/**
 * Shared Vision (Multi-scale V1 + 50K Pure Local Brain 5.8M) and
 * Auditory (Cochlea -> A1 -> A2 -> STG 768-D) pure-JS inference library.
 * Used by Tabs 1 (symbols), 2 (multimodal), and 4 (world).
 */
(function (global) {
  "use strict";

  const W = global.LBWeights;
  const OFFSETS = [
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],  [0, 0],  [0, 1],
    [1, -1],  [1, 0],  [1, 1],
  ];

  // =========================================================================
  // 1. IMAGE / CANVAS / WAV HELPERS (Browser + Node compatible)
  // =========================================================================

  /** Center a 32x32 grayscale [0,1] drawing by center of mass (foveation). */
  function centerSymbol32(gray32) {
    let sy = 0, sx = 0, cnt = 0;
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        if (gray32[y * 32 + x] > 0.15) {
          sy += y;
          sx += x;
          cnt++;
        }
      }
    }
    if (cnt < 4) return gray32;
    const dy = Math.round(15.5 - sy / cnt);
    const dx = Math.round(15.5 - sx / cnt);
    const out = new Float32Array(1024);
    for (let y = 0; y < 32; y++) {
      const ny = y + dy;
      if (ny < 0 || ny >= 32) continue;
      for (let x = 0; x < 32; x++) {
        const nx = x + dx;
        if (nx < 0 || nx >= 32) continue;
        out[ny * 32 + nx] = gray32[y * 32 + x];
      }
    }
    return out;
  }

  /** Convert a browser canvas/image dataURL -> 3x32x32 centered Float32Array (CHW). */
  async function dataUrlTo3chCentered(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const cvs = document.createElement("canvas");
        cvs.width = 32;
        cvs.height = 32;
        const ctx = cvs.getContext("2d");
        ctx.drawImage(img, 0, 0, 32, 32);
        const rgba = ctx.getImageData(0, 0, 32, 32).data;
        const gray = new Float32Array(1024);
        for (let i = 0; i < 1024; i++) {
          const r = rgba[i * 4];
          const g = rgba[i * 4 + 1];
          const b = rgba[i * 4 + 2];
          gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
        }
        const c = centerSymbol32(gray);
        const x3 = new Float32Array(3 * 1024);
        x3.set(c, 0);
        x3.set(c, 1024);
        x3.set(c, 2048);
        resolve(x3);
      };
      img.onerror = reject;
      img.src = dataUrl;
    });
  }

  /** Render 32x32 [0,1] spectrogram to PNG dataURL (vivid navy->blue->cyan->gold colormap). */
  function specToDataUrl(spec32, size = 128) {
    if (typeof document === "undefined") return "";
    const small = document.createElement("canvas");
    small.width = 32;
    small.height = 32;
    const sctx = small.getContext("2d");
    const id = sctx.createImageData(32, 32);
    for (let i = 0; i < 1024; i++) {
      const s = Math.max(0, Math.min(1, spec32[i]));
      const r = Math.max(0, Math.min(1, s < 0.5 ? s * 0.25 : 0.125 + (s - 0.5) * 1.75));
      const g = Math.max(0, Math.min(1, s < 0.35 ? s * 0.5 : 0.175 + (s - 0.35) * 1.25));
      const b = Math.max(0, Math.min(1, s < 0.65 ? 0.14 + s * 1.32 : 1.0 - (s - 0.65) * 1.4));
      id.data[i * 4] = Math.round(r * 255);
      id.data[i * 4 + 1] = Math.round(g * 255);
      id.data[i * 4 + 2] = Math.round(b * 255);
      id.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(id, 0, 0);
    const out = document.createElement("canvas");
    out.width = size;
    out.height = size;
    const octx = out.getContext("2d");
    octx.imageSmoothingEnabled = false;
    octx.drawImage(small, 0, 0, size, size);
    return out.toDataURL("image/png");
  }

  /** Render 3x32x32 uint8 or float [0,1] RGB CHW image to PNG dataURL. */
  function rgb32ToDataUrl(rgbChw, isUint8 = false, size = 96) {
    if (typeof document === "undefined") return "";
    const small = document.createElement("canvas");
    small.width = 32;
    small.height = 32;
    const sctx = small.getContext("2d");
    const id = sctx.createImageData(32, 32);
    for (let i = 0; i < 1024; i++) {
      const r = isUint8 ? rgbChw[i] : Math.round(Math.max(0, Math.min(1, rgbChw[i])) * 255);
      const g = isUint8 ? rgbChw[1024 + i] : Math.round(Math.max(0, Math.min(1, rgbChw[1024 + i])) * 255);
      const b = isUint8 ? rgbChw[2048 + i] : Math.round(Math.max(0, Math.min(1, rgbChw[2048 + i])) * 255);
      id.data[i * 4] = r;
      id.data[i * 4 + 1] = g;
      id.data[i * 4 + 2] = b;
      id.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(id, 0, 0);
    const out = document.createElement("canvas");
    out.width = size;
    out.height = size;
    const octx = out.getContext("2d");
    octx.imageSmoothingEnabled = false;
    octx.drawImage(small, 0, 0, size, size);
    return out.toDataURL("image/png");
  }

  /** Encode Float32Array [-1, 1] mono PCM -> WAV base64 dataURL. */
  function pcmToWavDataUrl(wav, sr = 16000) {
    const n = wav.length;
    let peak = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(wav[i]);
      if (a > peak) peak = a;
    }
    const scale = peak > 1e-5 ? 0.88 / peak : 1.0;
    const buf = new ArrayBuffer(44 + n * 2);
    const dv = new DataView(buf);
    const writeStr = (off, s) => {
      for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    dv.setUint32(4, 36 + n * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    dv.setUint32(16, 16, true);
    dv.setUint16(20, 1, true); // PCM
    dv.setUint16(22, 1, true); // mono
    dv.setUint32(24, sr, true);
    dv.setUint32(28, sr * 2, true);
    dv.setUint16(32, 2, true);
    dv.setUint16(34, 16, true);
    writeStr(36, "data");
    dv.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i++) {
      let v = Math.round(wav[i] * scale * 32767);
      if (v > 32767) v = 32767;
      else if (v < -32768) v = -32768;
      dv.setInt16(44 + i * 2, v, true);
    }
    const bytes = new Uint8Array(buf);
    let bin = "";
    const chunk = 8192;
    for (let i = 0; i < bytes.length; i += chunk) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return "data:audio/wav;base64," + btoa(bin);
  }

  function decodeBase64Pcm16(b64) {
    const bin = atob(b64);
    const n = bin.length >> 1;
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const i16 = new Int16Array(u8.buffer);
    const f32 = new Float32Array(n);
    for (let i = 0; i < n; i++) f32[i] = i16[i] / 32768.0;
    return f32;
  }

  function synthDemoSound(kind, sr = 16000, dur = 0.75) {
    const n = Math.floor(sr * dur);
    const jitter = 0.94 + Math.random() * 0.12;
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const t = (i / Math.max(1, n - 1)) * dur;
      let val = 0;
      if (kind === 0) {
        const f = 880.0 * jitter;
        val = (Math.sin(2 * Math.PI * f * t) + 0.5 * Math.sin(2 * Math.PI * 2.01 * f * t)) * Math.exp(-4.5 * t);
      } else if (kind === 1) {
        const f0 = 350.0 * jitter;
        const f1 = 1800.0 * jitter;
        const phase = 2 * Math.PI * (f0 * t + 0.5 * (f1 - f0) * t * t / dur);
        val = Math.sin(phase) * Math.sin(Math.PI * t / dur);
      } else {
        const e1 = t >= 0.12 ? Math.exp(-28.0 * (t - 0.12)) : 0;
        const e2 = t >= 0.42 ? Math.exp(-28.0 * (t - 0.42)) : 0;
        const f = 190.0 * jitter;
        val = (e1 + 0.9 * e2) * (Math.sin(2 * Math.PI * f * t) + 0.4 * Math.sin(2 * Math.PI * 2.5 * f * t));
      }
      // Small Gaussian-like noise
      const noise = (Math.random() + Math.random() + Math.random() - 1.5) * 0.025;
      y[i] = val + noise;
    }
    const pre = Math.floor(sr * (0.05 + Math.random() * 0.20));
    const post = Math.floor(sr * (0.05 + Math.random() * 0.15));
    const out = new Float32Array(pre + n + post);
    out.set(y, pre);
    return out;
  }

  // =========================================================================
  // 2. VISION: MULTI-SCALE V1 + 50K PURE LOCAL BRAIN (5.8M, 4 LAYERS)
  // =========================================================================

  function reflectIdx(i, n) {
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
  }

  function applyColorFn(x3, fnName) {
    if (fnName === "rgb") return { data: x3, C: 3 };
    if (fnName === "to_luminance_gpu") {
      const out = new Float32Array(1024);
      for (let i = 0; i < 1024; i++) {
        out[i] = 0.299 * x3[i] + 0.587 * x3[1024 + i] + 0.114 * x3[2048 + i];
      }
      return { data: out, C: 1 };
    }
    if (fnName === "to_color_opponent_gpu") {
      const out = new Float32Array(2048);
      for (let i = 0; i < 1024; i++) {
        const r = x3[i], g = x3[1024 + i], b = x3[2048 + i];
        out[i] = r - g;
        out[1024 + i] = 0.5 * (r + g) - b;
      }
      return { data: out, C: 2 };
    }
    throw new Error(`Unknown color fn: ${fnName}`);
  }

  function extractMultiscaleV1(x3, pack) {
    const T = pack.tensors;
    const perm = T["v1.perm_32"].data;
    const colPtr = T["v1.K_col_ptr"].data;
    const rowIdx = T["v1.K_row_idx"].data;
    const kVals = T["v1.K_vals"].data;

    const groupsOut = [];
    let totalC = 0;

    for (const grp of pack.meta.branches) {
      const ps = grp.patch_sz;
      const padL = ps % 2 === 0 ? ps / 2 - 1 : (ps - 1) / 2;
      const padT = padL;
      const grpC = grp.items.reduce((a, b) => a + b.nc, 0);
      const grpMap = new Float32Array(grpC * 1024);
      let cOff = 0;

      for (const item of grp.items) {
        const p = item.prefix;
        const { data: xc, C } = applyColorFn(x3, item.fn);
        const D = C * ps * ps;
        const K = item.K;
        const K2 = 2 * K;
        const nc = item.nc;

        const mu = T[`${p}.mu`].data;
        const PW = T[`${p}.PW`].data; // (D, K)
        const tlo = T[`${p}.tlo`].data;
        const s0 = T[`${p}.s0`].data;
        const gGain = T[`${p}.g`].data;
        const muZ = T[`${p}.mu_z`].data;
        const scZ = item.sc_z;
        const W_sT = T[`${p}.W_sT`].data; // (2K, nc)

        // 1. Unfold + retinal divisive norm + project PW + split +/- ReLU -> h_lo (2K, 32, 32)
        const hLo = new Float32Array(K2 * 1024);
        const patch = new Float32Array(D);
        for (let y = 0; y < 32; y++) {
          for (let x = 0; x < 32; x++) {
            const pix = y * 32 + x;
            let mean = 0;
            let idx = 0;
            for (let c = 0; c < C; c++) {
              const cBase = c * 1024;
              for (let ky = 0; ky < ps; ky++) {
                const ry = reflectIdx(y + ky - padT, 32);
                const rBase = cBase + ry * 32;
                for (let kx = 0; kx < ps; kx++) {
                  const rx = reflectIdx(x + kx - padL, 32);
                  const val = xc[rBase + rx];
                  patch[idx++] = val;
                  mean += val;
                }
              }
            }
            mean /= D;
            let sq = 0;
            for (let i = 0; i < D; i++) {
              const d = patch[i] - mean;
              patch[i] = d;
              sq += d * d;
            }
            const invSd = 1.0 / Math.sqrt(sq / D + item.eps_d);
            for (let i = 0; i < D; i++) patch[i] = patch[i] * invSd - mu[i];

            // sim = patch @ PW (length K)
            for (let k = 0; k < K; k++) {
              let dot = 0;
              for (let i = 0; i < D; i++) dot += patch[i] * PW[i * K + k];
              const th = tlo[k];
              const pVal = dot - th;
              const nVal = -dot - th;
              hLo[k * 1024 + pix] = pVal > 0 ? pVal : 0;
              hLo[(K + k) * 1024 + pix] = nVal > 0 ? nVal : 0;
            }
          }
        }

        // 2. Local 5x5 avg_pool2d(h_lo^2) divisive norm + Sanger projection -> zp (1024, nc)
        const hG = new Float32Array(1024 * K2); // (1024, 2K)
        const sqBuf = new Float32Array(1024);
        const rowSum = new Float32Array(1024);
        for (let k = 0; k < K2; k++) {
          const base = k * 1024;
          for (let i = 0; i < 1024; i++) {
            const v = hLo[base + i];
            sqBuf[i] = v * v;
          }
          // Separable 5x5 box sum (zero-padded, /25)
          for (let y = 0; y < 32; y++) {
            const yBase = y * 32;
            for (let x = 0; x < 32; x++) {
              let s = 0;
              const x0 = Math.max(0, x - 2), x1 = Math.min(31, x + 2);
              for (let xx = x0; xx <= x1; xx++) s += sqBuf[yBase + xx];
              rowSum[yBase + x] = s;
            }
          }
          const s0k = s0[k], gk = gGain[k], mzk = muZ[k];
          for (let y = 0; y < 32; y++) {
            const y0 = Math.max(0, y - 2), y1 = Math.min(31, y + 2);
            for (let x = 0; x < 32; x++) {
              let s = 0;
              for (let yy = y0; yy <= y1; yy++) s += rowSum[yy * 32 + x];
              const pix = y * 32 + x;
              const norm = hLo[base + pix] / Math.sqrt(s0k + gk * (s / 25.0) + 1e-5);
              hG[pix * K2 + k] = (norm - mzk) / scZ;
            }
          }
        }

        // zp = hG @ W_sT -> (1024, nc)
        const zp = new Float32Array(1024 * nc);
        for (let pix = 0; pix < 1024; pix++) {
          const hBase = pix * K2;
          const zBase = pix * nc;
          for (let k = 0; k < K2; k++) {
            const hv = hG[hBase + k];
            if (hv === 0) continue;
            const wBase = k * nc;
            for (let c = 0; c < nc; c++) zp[zBase + c] += hv * W_sT[wBase + c];
          }
        }

        // 3. Spatial remapping via perm_32 & sparse K_32 -> grpMap[cOff..cOff+nc, 1024]
        for (let j = 0; j < 1024; j++) {
          const p0 = colPtr[j], p1 = colPtr[j + 1];
          for (let pp = p0; pp < p1; pp++) {
            const srcPix = perm[rowIdx[pp]];
            const kv = kVals[pp];
            const zBase = srcPix * nc;
            for (let c = 0; c < nc; c++) {
              grpMap[(cOff + c) * 1024 + j] += zp[zBase + c] * kv;
            }
          }
        }
        cOff += nc;
      }

      // local_divisive_norm_map across channels per pixel (eps=1e-2) * scale_out
      const scOut = grp.scale_out;
      for (let pix = 0; pix < 1024; pix++) {
        let sq = 0;
        for (let c = 0; c < grpC; c++) {
          const v = grpMap[c * 1024 + pix];
          sq += v * v;
        }
        const factor = scOut / Math.sqrt(sq / grpC + 1e-2);
        for (let c = 0; c < grpC; c++) grpMap[c * 1024 + pix] *= factor;
      }
      groupsOut.push({ data: grpMap, C: grpC });
      totalC += grpC;
    }

    // Concatenate into NHWC (32*32, 160) directly for fast1_fp32_forward_dn!
    const nhwc = new Float32Array(1024 * totalC);
    let cBase = 0;
    for (const g of groupsOut) {
      for (let c = 0; c < g.C; c++) {
        const src = c * 1024;
        for (let pix = 0; pix < 1024; pix++) {
          nhwc[pix * totalC + (cBase + c)] = g.data[src + pix];
        }
      }
      cBase += g.C;
    }
    return { data: nhwc, H: 32, W: 32, C: totalC };
  }

  function fast1ForwardDnNhwc(feat, W_fwd, b, topPool2x2) {
    const H = feat.H, W_sp = feat.W, C_in = feat.C;
    const C_out = b.length;
    const z = new Float32Array(H * W_sp * C_out);
    for (let pix = 0; pix < H * W_sp; pix++) {
      z.set(b, pix * C_out);
    }

    const y9 = new Float32Array(9 * C_out);
    const xPix = new Float32Array(C_in);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W_sp; x++) {
        const pOff = (y * W_sp + x) * C_in;
        for (let c = 0; c < C_in; c++) xPix[c] = feat.data[pOff + c];
        W.vecmat(xPix, W_fwd, y9, null, false);
        for (let k = 0; k < 9; k++) {
          const yd = y - OFFSETS[k][0];
          const xd = x - OFFSETS[k][1];
          if (yd < 0 || yd >= H || xd < 0 || xd >= W_sp) continue;
          const zOff = (yd * W_sp + xd) * C_out;
          const kOff = k * C_out;
          for (let c = 0; c < C_out; c++) z[zOff + c] += y9[kOff + c];
        }
      }
    }

    // ReLU + 2x2 MaxPool + Local Divisive Norm (eps=0.05)
    const H2 = H >> 1, W2 = W_sp >> 1;
    const out = new Float32Array(H2 * W2 * C_out);
    for (let y = 0; y < H2; y++) {
      for (let x = 0; x < W2; x++) {
        const dOff = (y * W2 + x) * C_out;
        const p00 = ((2 * y) * W_sp + (2 * x)) * C_out;
        const p01 = ((2 * y) * W_sp + (2 * x + 1)) * C_out;
        const p10 = ((2 * y + 1) * W_sp + (2 * x)) * C_out;
        const p11 = ((2 * y + 1) * W_sp + (2 * x + 1)) * C_out;
        let sq = 0;
        for (let c = 0; c < C_out; c++) {
          let m = z[p00 + c];
          const v1 = z[p01 + c]; if (v1 > m) m = v1;
          const v2 = z[p10 + c]; if (v2 > m) m = v2;
          const v3 = z[p11 + c]; if (v3 > m) m = v3;
          if (m < 0) m = 0;
          out[dOff + c] = m;
          sq += m * m;
        }
        const invS = 1.0 / Math.sqrt(sq / C_out + 0.05);
        for (let c = 0; c < C_out; c++) out[dOff + c] *= invS;
      }
    }

    if (topPool2x2) {
      // 2x2 -> 1x1 avg pool
      const vec = new Float32Array(C_out);
      for (let p = 0; p < 4; p++) {
        const off = p * C_out;
        for (let c = 0; c < C_out; c++) vec[c] += 0.25 * out[off + c];
      }
      return { data: vec, H: 1, W: 1, C: C_out };
    }
    return { data: out, H: H2, W: W2, C: C_out };
  }

  /** Extract raw 768-D IT feature (before mean-center / L2-norm). */
  function extractVisRaw(x3, pack) {
    let feat = extractMultiscaleV1(x3, pack);
    const layers = pack.meta.lb_layers;
    for (let l = 0; l < layers.length; l++) {
      feat = fast1ForwardDnNhwc(
        feat,
        pack.tensors[`lb.W${l}`],
        pack.tensors[`lb.b${l}`].data,
        layers[l].top_pool2x2
      );
    }
    return feat.data; // Float32Array(768)
  }

  /** Extract 768-D lateral-inhibited & L2-normalized IT feature (for multimodal / world). */
  function extractVisNorm(x3, pack) {
    const h = extractVisRaw(x3, pack);
    let mean = 0;
    for (let i = 0; i < h.length; i++) mean += h[i];
    mean /= h.length;
    const out = new Float32Array(h.length);
    let sq = 0;
    for (let i = 0; i < h.length; i++) {
      const v = h[i] - mean;
      out[i] = v;
      sq += v * v;
    }
    const inv = 1.0 / (Math.sqrt(sq) + 1e-12);
    for (let i = 0; i < h.length; i++) out[i] *= inv;
    return out;
  }

  // =========================================================================
  // 3. AUDITORY CORTEX: COCHLEA (512-FFT + 32-MEL) -> A1 -> A2 -> STG (768-D)
  // =========================================================================

  const HANN_512 = new Float32Array(512);
  for (let n = 0; n < 512; n++) HANN_512[n] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / 512));

  // Precomputed bit-reversal & twiddle tables for 512-point radix-2 FFT
  const BIT_REV_512 = new Int32Array(512);
  for (let i = 0; i < 512; i++) {
    let x = i, r = 0;
    for (let b = 0; b < 9; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV_512[i] = r;
  }

  function fft512Mag(frame, outMag) {
    const re = new Float32Array(512);
    const im = new Float32Array(512);
    for (let i = 0; i < 512; i++) re[BIT_REV_512[i]] = frame[i];
    for (let size = 2; size <= 512; size <<= 1) {
      const half = size >> 1;
      const ang = (-2.0 * Math.PI) / size;
      const wStepRe = Math.cos(ang);
      const wStepIm = Math.sin(ang);
      for (let i = 0; i < 512; i += size) {
        let wRe = 1.0, wIm = 0.0;
        for (let j = 0; j < half; j++) {
          const uRe = re[i + j], uIm = im[i + j];
          const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
          const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
          re[i + j] = uRe + vRe;
          im[i + j] = uIm + vIm;
          re[i + j + half] = uRe - vRe;
          im[i + j + half] = uIm - vIm;
          const nwRe = wRe * wStepRe - wIm * wStepIm;
          wIm = wRe * wStepIm + wIm * wStepRe;
          wRe = nwRe;
        }
      }
    }
    for (let k = 0; k <= 256; k++) outMag[k] = Math.hypot(re[k], im[k]);
  }

  function trimActiveVoice(wav, sr = 16000) {
    if (wav.length < Math.floor(sr * 0.08)) {
      const out = new Float32Array(Math.max(wav.length, Math.floor(sr * 0.2)));
      out.set(wav);
      return out;
    }
    let mean = 0;
    for (let i = 0; i < wav.length; i++) mean += wav[i];
    mean /= wav.length;
    const w = new Float32Array(wav.length);
    let peak = 0;
    for (let i = 0; i < wav.length; i++) {
      const v = wav[i] - mean;
      w[i] = v;
      const a = Math.abs(v);
      if (a > peak) peak = a;
    }
    if (peak < 1e-5) return w;
    for (let i = 0; i < w.length; i++) w[i] /= peak;

    const hop = Math.max(1, Math.floor(sr * 0.02));
    const nFr = Math.max(1, Math.floor(w.length / hop));
    const rms = new Float32Array(nFr);
    let maxRms = 0;
    for (let i = 0; i < nFr; i++) {
      let sq = 0;
      const base = i * hop;
      for (let j = 0; j < hop; j++) sq += w[base + j] * w[base + j];
      rms[i] = Math.sqrt(sq / hop);
      if (rms[i] > maxRms) maxRms = rms[i];
    }
    const thr = Math.max(0.06, maxRms * 0.14);
    let first = -1, last = -1;
    for (let i = 0; i < nFr; i++) {
      if (rms[i] >= thr) {
        if (first === -1) first = i;
        last = i;
      }
    }
    if (first === -1) return w;
    const pad = Math.floor(sr * 0.05);
    const s = Math.max(0, first * hop - pad);
    const e = Math.min(w.length, (last + 1) * hop + pad);
    if (e - s < Math.floor(sr * 0.12)) return w;
    return w.slice(s, e);
  }

  function extractAuditory(wav, audPack) {
    const T = audPack.tensors;
    const melFb = T["aud.mel_fb"].data; // (32, 257)
    const seg = trimActiveVoice(wav, 16000);
    const minLen = Math.max(seg.length, 512);
    const wPad = new Float32Array(minLen + 512); // reflect pad 256 on each side
    const segPadded = new Float32Array(minLen);
    segPadded.set(seg);
    for (let i = 0; i < minLen + 512; i++) {
      const idx = reflectIdx(i - 256, minLen);
      wPad[i] = segPadded[idx];
    }

    const nFrames = Math.floor((wPad.length - 512) / 160) + 1;
    const logMel = new Float32Array(32 * nFrames);
    const frame = new Float32Array(512);
    const mag = new Float32Array(257);

    for (let t = 0; t < nFrames; t++) {
      const base = t * 160;
      for (let i = 0; i < 512; i++) frame[i] = wPad[base + i] * HANN_512[i];
      fft512Mag(frame, mag);
      for (let m = 0; m < 32; m++) {
        let dot = 0;
        const fbBase = m * 257;
        for (let k = 0; k < 257; k++) dot += melFb[fbBase + k] * mag[k];
        logMel[m * nFrames + t] = Math.log1p(18.0 * dot);
      }
    }

    // Bilinear resize time axis nFrames -> 32 (align_corners=False)
    const m32 = new Float32Array(1024);
    let mn = Infinity, mx = -Infinity;
    for (let f = 0; f < 32; f++) {
      const fBase = f * nFrames;
      for (let t = 0; t < 32; t++) {
        let srcT = ((t + 0.5) * nFrames) / 32.0 - 0.5;
        if (srcT < 0) srcT = 0;
        if (srcT > nFrames - 1) srcT = nFrames - 1;
        const t0 = Math.floor(srcT);
        const t1 = Math.min(nFrames - 1, t0 + 1);
        const frac = srcT - t0;
        const v = logMel[fBase + t0] * (1.0 - frac) + logMel[fBase + t1] * frac;
        m32[f * 32 + t] = v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    const invRange = 1.0 / (mx - mn + 1e-6);
    for (let i = 0; i < 1024; i++) m32[i] = (m32[i] - mn) * invRange;

    // Display spectrogram (low freq at bottom -> flip rows)
    const visSpec = new Float32Array(1024);
    for (let f = 0; f < 32; f++) {
      visSpec.set(m32.subarray((31 - f) * 32, (32 - f) * 32), f * 32);
    }

    // 3-channel cochlea: [m32 - mean, dt*2, df*2]
    let mMean = 0;
    for (let i = 0; i < 1024; i++) mMean += m32[i];
    mMean /= 1024;
    const coch = new Float32Array(3 * 1024);
    for (let f = 0; f < 32; f++) {
      for (let t = 0; t < 32; t++) {
        const i = f * 32 + t;
        coch[i] = m32[i] - mMean;
        coch[1024 + i] = t > 0 ? (m32[i] - m32[i - 1]) * 2.0 : 0.0;
        coch[2048 + i] = f > 0 ? (m32[i] - m32[i - 32]) * 2.0 : 0.0;
      }
    }

    // Local column matvec helper for 3D tensor W (N_col, D_in, D_out) stored as i8_row along D_out
    function runLocalStage(inp, N_col, D_in, D_out, W_t, b_arr) {
      const out = new Float32Array(N_col * D_out);
      const q = W_t.q;
      const sc = W_t.scales;
      for (let n = 0; n < N_col; n++) {
        const outBase = n * D_out;
        for (let c = 0; c < D_out; c++) out[outBase + c] = b_arr[outBase + c];
        const inBase = n * D_in;
        for (let d = 0; d < D_in; d++) {
          const xv = inp[inBase + d];
          if (xv === 0) continue;
          const row = n * D_in + d;
          const s = xv * sc[row];
          const wBase = row * D_out;
          for (let c = 0; c < D_out; c++) out[outBase + c] += s * q[wBase + c];
        }
        // ReLU + local DN (eps=0.05)
        let sq = 0;
        for (let c = 0; c < D_out; c++) {
          const v = out[outBase + c] > 0 ? out[outBase + c] : 0;
          out[outBase + c] = v;
          sq += v * v;
        }
        const inv = 1.0 / Math.sqrt(sq / D_out + 0.05);
        for (let c = 0; c < D_out; c++) out[outBase + c] *= inv;
      }
      return out;
    }

    // A1: 16x16 grid of 3x3 patches (stride=2, pad=1) -> (256, 27)
    const pCol = new Float32Array(256 * 27);
    for (let gy = 0; gy < 16; gy++) {
      for (let gx = 0; gx < 16; gx++) {
        const n = gy * 16 + gx;
        const base = n * 27;
        let idx = 0;
        for (let ch = 0; ch < 3; ch++) {
          const chBase = ch * 1024;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = gy * 2 + dy;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = gx * 2 + dx;
              pCol[base + idx++] = (yy >= 0 && yy < 32 && xx >= 0 && xx < 32) ? coch[chBase + yy * 32 + xx] : 0.0;
            }
          }
        }
      }
    }
    const a1 = runLocalStage(pCol, 256, 27, 32, T["aud.W_a1"], T["aud.b_a1"].data);

    // A2: 8x8 local 2x2 pool -> (64, 128)
    const a1Pool = new Float32Array(64 * 128);
    for (let gy = 0; gy < 8; gy++) {
      for (let gx = 0; gx < 8; gx++) {
        const outBase = (gy * 8 + gx) * 128;
        let off = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const srcBase = ((gy * 2 + dy) * 16 + (gx * 2 + dx)) * 32;
            a1Pool.set(a1.subarray(srcBase, srcBase + 32), outBase + off);
            off += 32;
          }
        }
      }
    }
    const a2 = runLocalStage(a1Pool, 64, 128, 64, T["aud.W_a2"], T["aud.b_a2"].data);

    // STG: 4x4 local 2x2 pool -> (16, 256) -> (16, 48) -> 768-D
    const a2Pool = new Float32Array(16 * 256);
    for (let gy = 0; gy < 4; gy++) {
      for (let gx = 0; gx < 4; gx++) {
        const outBase = (gy * 4 + gx) * 256;
        let off = 0;
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const srcBase = ((gy * 2 + dy) * 8 + (gx * 2 + dx)) * 64;
            a2Pool.set(a2.subarray(srcBase, srcBase + 64), outBase + off);
            off += 64;
          }
        }
      }
    }
    const stg = runLocalStage(a2Pool, 16, 256, 48, T["aud.W_stg"], T["aud.b_stg"].data);

    if (audPack.meta.has_mu_stg && T["aud.mu_stg"]) {
      const mu = T["aud.mu_stg"].data;
      for (let i = 0; i < 768; i++) stg[i] -= mu[i];
    } else {
      let mean = 0;
      for (let i = 0; i < 768; i++) mean += stg[i];
      mean /= 768;
      for (let i = 0; i < 768; i++) stg[i] -= mean;
    }
    const invN = 1.0 / (W.l2norm(stg) + 1e-12);
    for (let i = 0; i < 768; i++) stg[i] *= invN;
    return { hAud: stg, visSpec };
  }

  global.LBVisionAudio = {
    centerSymbol32,
    dataUrlTo3chCentered,
    specToDataUrl,
    rgb32ToDataUrl,
    pcmToWavDataUrl,
    decodeBase64Pcm16,
    synthDemoSound,
    extractVisRaw,
    extractVisNorm,
    extractAuditory,
  };
})(typeof window !== "undefined" ? window : globalThis);
