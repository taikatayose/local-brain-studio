/**
 * Pure Local Brain vs PlainCNN (MNIST) — Unlimited Online Classes & Label Deletion Studio (100% browser JS).
 * Features:
 *   - Trained on official 60,000 MNIST digits (0-9)
 *   - LocalBrain (784 -> 512, ZERO BP/Conv2d/BN/Softmax): independent generative prototype rows (O(1) add/delete, zero forgetting!)
 *   - PlainCNN (3-layer Conv2d+BN+ReLU+Pool -> 256 -> dynamic linear head, BP+Softmax)
 *   - Delete ANY existing label (0-9 or custom), or clear all 0-9 to start Tabula Rasa
 *   - Add UNLIMITED new custom labels on the fly with 1-shot / few-shot hand drawings!
 */
(function () {
  "use strict";

  const W = window.LBWeights;
  const OFFSETS = [
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],  [0, 0],  [0, 1],
    [1, -1],  [1, 0],  [1, 1],
  ];

  let pack = null;
  let H_m10_f32 = null; // (1000, 512)
  let F_cnn_f32 = null; // (1000, 256)
  let m10IdxByDigit = null;

  // Dynamic class list: each entry = { id, name, is_base, base_digit, count, thumb, w_lb: Float32Array(512), fc_w: Float32Array(256), fc_b: number }
  let classes = [];
  let nextId = 10;
  let lbMnistAcc = 0;
  let cnnMnistAcc = 0;

  function randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  /** Center a 28x28 grayscale [0,1] drawing by center of mass (MNIST-style 20x20 box inside 28x28). */
  function centerMnist28(gray28) {
    let sy = 0, sx = 0, sum = 0;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const v = gray28[y * 28 + x];
        if (v > 0.1) {
          sy += y * v;
          sx += x * v;
          sum += v;
        }
      }
    }
    if (sum < 0.5) return gray28;
    const dy = Math.round(13.5 - sy / sum);
    const dx = Math.round(13.5 - sx / sum);
    const out = new Float32Array(784);
    for (let y = 0; y < 28; y++) {
      const ny = y + dy;
      if (ny < 0 || ny >= 28) continue;
      for (let x = 0; x < 28; x++) {
        const nx = x + dx;
        if (nx < 0 || nx >= 28) continue;
        out[ny * 28 + nx] = gray28[y * 28 + x];
      }
    }
    return out;
  }

  async function dataUrlToMnist28(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const cvs = document.createElement("canvas");
        cvs.width = 28;
        cvs.height = 28;
        const ctx = cvs.getContext("2d");
        ctx.drawImage(img, 0, 0, 28, 28);
        const rgba = ctx.getImageData(0, 0, 28, 28).data;
        const gray = new Float32Array(784);
        for (let i = 0; i < 784; i++) {
          gray[i] = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255.0;
        }
        resolve(centerMnist28(gray));
      };
      img.onerror = reject;
      img.src = dataUrl;
    });
  }

  function gray28ToDataUrl(u8Arr, size = 140) {
    if (typeof document === "undefined") return "";
    const small = document.createElement("canvas");
    small.width = 28;
    small.height = 28;
    const sctx = small.getContext("2d");
    const id = sctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = u8Arr[i];
      id.data[i * 4] = v;
      id.data[i * 4 + 1] = v;
      id.data[i * 4 + 2] = v;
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

  function roll28(x, dy, dx) {
    const out = new Float32Array(784);
    for (let y = 0; y < 28; y++) {
      const sy = (y - dy + 28) % 28;
      for (let x0 = 0; x0 < 28; x0++) {
        const sx = (x0 - dx + 28) % 28;
        out[y * 28 + x0] = x[sy * 28 + sx];
      }
    }
    return out;
  }

  /** LocalBrain 2-Layer MNIST forward: 784 -> 512 -> 512 (tanh + Divisive Norm x2 -> centered L2 norm) in <1ms! */
  function extractLbFeat(x784) {
    const u1 = W.matvec(pack.tensors["lb.W1"], x784, null, pack.tensors["lb.b1"].data);
    const H1 = u1.length;
    const h1 = new Float32Array(H1);
    let sq1 = 0;
    for (let i = 0; i < H1; i++) {
      const t = Math.tanh(u1[i]);
      h1[i] = t;
      sq1 += t * t;
    }
    const inv1 = 1.0 / Math.sqrt(sq1 / H1 + 0.10);
    for (let i = 0; i < H1; i++) h1[i] *= inv1;

    const u2 = W.matvec(pack.tensors["lb.W2"], h1, null, pack.tensors["lb.b2"].data);
    const mu = pack.tensors["lb.mu_h"].data;
    const H2 = u2.length;
    const h2 = new Float32Array(H2);
    let sq2 = 0;
    for (let i = 0; i < H2; i++) {
      const t = Math.tanh(u2[i]);
      h2[i] = t;
      sq2 += t * t;
    }
    const inv2 = 1.0 / Math.sqrt(sq2 / H2 + 0.10);
    let sqN = 0;
    for (let i = 0; i < H2; i++) {
      const v = h2[i] * inv2 - mu[i];
      h2[i] = v;
      sqN += v * v;
    }
    const invN = 1.0 / (Math.sqrt(sqN) + 1e-12);
    for (let i = 0; i < H2; i++) h2[i] *= invN;
    return h2;
  }

  /** PlainCNN MNIST forward: 28x28 -> 3 Conv+BN+ReLU+MaxPool -> GAP(128) -> ReLU(proj 256) in ~2ms! */
  function extractCnnFeat(x784) {
    let cur = x784; // NHWC (28*28, 1)
    let H = 28, W_sp = 28;
    const layers = pack.meta.cnn_layers;

    for (let li = 0; li < layers.length; li++) {
      const C_in = layers[li].c_in;
      const C_out = layers[li].c_out;
      const W_fwd = pack.tensors[`cnn.W${li}`];
      const b = pack.tensors[`cnn.b${li}`].data;

      const z = new Float32Array(H * W_sp * C_out);
      for (let pix = 0; pix < H * W_sp; pix++) z.set(b, pix * C_out);

      const y9 = new Float32Array(9 * C_out);
      const xPix = new Float32Array(C_in);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W_sp; x++) {
          const pOff = (y * W_sp + x) * C_in;
          for (let c = 0; c < C_in; c++) xPix[c] = cur[pOff + c];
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

      // ReLU + 2x2 MaxPool (floor(H/2), floor(W/2))
      const H2 = H >> 1, W2 = W_sp >> 1;
      const out = new Float32Array(H2 * W2 * C_out);
      for (let y = 0; y < H2; y++) {
        for (let x = 0; x < W2; x++) {
          const dOff = (y * W2 + x) * C_out;
          const p00 = ((2 * y) * W_sp + (2 * x)) * C_out;
          const p01 = ((2 * y) * W_sp + (2 * x + 1)) * C_out;
          const p10 = ((2 * y + 1) * W_sp + (2 * x)) * C_out;
          const p11 = ((2 * y + 1) * W_sp + (2 * x + 1)) * C_out;
          for (let c = 0; c < C_out; c++) {
            let m = z[p00 + c];
            const v1 = z[p01 + c]; if (v1 > m) m = v1;
            const v2 = z[p10 + c]; if (v2 > m) m = v2;
            const v3 = z[p11 + c]; if (v3 > m) m = v3;
            out[dOff + c] = m > 0 ? m : 0;
          }
        }
      }
      cur = out;
      H = H2;
      W_sp = W2;
    }

    // GAP (3x3 -> 1x1, 128-D)
    const gap = new Float32Array(128);
    const nPix = H * W_sp;
    const inv = 1.0 / nPix;
    for (let p = 0; p < nPix; p++) {
      const off = p * 128;
      for (let c = 0; c < 128; c++) gap[c] += cur[off + c] * inv;
    }
    const proj = W.matvec(pack.tensors["cnn.proj_w"], gap, null, pack.tensors["cnn.proj_b"].data);
    for (let i = 0; i < proj.length; i++) if (proj[i] < 0) proj[i] = 0;
    return proj;
  }

  function updateRetention() {
    const activeBaseDigits = new Set();
    for (const c of classes) {
      if (c.is_base) activeBaseDigits.add(c.base_digit);
    }
    if (activeBaseDigits.size === 0 || classes.length === 0) {
      lbMnistAcc = null;
      cnnMnistAcc = null;
      return;
    }

    const Y = pack.tensors["m10.Y"].data;
    const N = pack.meta.n_test;
    const K = classes.length;

    // Pre-normalize LB rows
    const lbNorms = classes.map((c) => {
      const nrm = W.l2norm(c.w_lb) + 1e-12;
      const out = new Float32Array(512);
      for (let d = 0; d < 512; d++) out[d] = c.w_lb[d] / nrm;
      return out;
    });

    let total = 0, okLb = 0, okCnn = 0;
    for (let i = 0; i < N; i++) {
      const y = Y[i];
      if (!activeBaseDigits.has(y)) continue;
      total++;
      const hBase = i * 512;
      const fBase = i * 256;

      let bestLbIdx = 0, bestLbS = -1e9;
      let bestCnnIdx = 0, bestCnnS = -1e9;
      for (let k = 0; k < K; k++) {
        let sLb = 0;
        const wk = lbNorms[k];
        for (let d = 0; d < 512; d++) sLb += H_m10_f32[hBase + d] * wk[d];
        if (sLb > bestLbS) { bestLbS = sLb; bestLbIdx = k; }

        let sCnn = classes[k].fc_b;
        const fk = classes[k].fc_w;
        for (let d = 0; d < 256; d++) sCnn += F_cnn_f32[fBase + d] * fk[d];
        if (sCnn > bestCnnS) { bestCnnS = sCnn; bestCnnIdx = k; }
      }
      if (classes[bestLbIdx].is_base && classes[bestLbIdx].base_digit === y) okLb++;
      if (classes[bestCnnIdx].is_base && classes[bestCnnIdx].base_digit === y) okCnn++;
    }
    lbMnistAcc = total > 0 ? Math.round((okLb / total) * 1000) / 10 : null;
    cnnMnistAcc = total > 0 ? Math.round((okCnn / total) * 1000) / 10 : null;
  }

  function resetAll() {
    const W_gen = pack.tensors["lb.W_gen"].data;
    const fc_w = pack.tensors["cnn.fc_w"].data;
    const fc_b = pack.tensors["cnn.fc_b"].data;

    classes = [];
    for (let d = 0; d < 10; d++) {
      classes.push({
        id: d,
        name: String(d),
        is_base: true,
        base_digit: d,
        count: 6000,
        thumb: null,
        w_lb: new Float32Array(W_gen.subarray(d * 512, (d + 1) * 512)),
        fc_w: new Float32Array(fc_w.subarray(d * 256, (d + 1) * 256)),
        fc_b: fc_b[d],
      });
    }
    nextId = 10;
    updateRetention();
  }

  function getState() {
    return {
      lb_mnist_acc: lbMnistAcc,
      cnn_mnist_acc: cnnMnistAcc,
      n_classes: classes.length,
      classes: classes.map((c) => ({
        id: c.id,
        name: c.name,
        is_base: c.is_base,
        base_digit: c.base_digit,
        count: c.count,
        thumb: c.thumb,
      })),
    };
  }

  function predictBoth(hVec, fCnn, imgB64, srcLabel) {
    if (classes.length === 0) {
      return {
        empty: true,
        msg: "現在クラスが 0 個です！左パネルから新しいラベルを描いて追加してください。",
        ...getState(),
      };
    }

    const K = classes.length;
    const lbRows = [];
    let lbBestIdx = 0, lbBestS = -1e9;
    const cnnLogits = new Float32Array(K);

    for (let k = 0; k < K; k++) {
      const c = classes[k];
      const nrm = W.l2norm(c.w_lb) + 1e-12;
      let dot = 0;
      for (let d = 0; d < 512; d++) dot += c.w_lb[d] * hVec[d];
      const sv = dot / nrm;
      lbRows.push({ id: c.id, name: c.name, is_new: !c.is_base, score: Math.round(Math.max(0, sv) * 1000) / 10 });
      if (sv > lbBestS) { lbBestS = sv; lbBestIdx = k; }

      let lg = c.fc_b;
      for (let d = 0; d < 256; d++) lg += c.fc_w[d] * fCnn[d];
      cnnLogits[k] = lg;
    }

    const probs = W.softmax(cnnLogits, 1.0);
    const cnnRows = [];
    let cnnBestIdx = 0, cnnBestP = -1.0;
    for (let k = 0; k < K; k++) {
      const c = classes[k];
      const pv = probs[k] * 100.0;
      cnnRows.push({ id: c.id, name: c.name, is_new: !c.is_base, score: Math.round(pv * 10) / 10 });
      if (pv > cnnBestP) { cnnBestP = pv; cnnBestIdx = k; }
    }

    return {
      empty: false,
      img: imgB64,
      source: srcLabel,
      lb_pred_id: classes[lbBestIdx].id,
      lb_pred_name: classes[lbBestIdx].name,
      lb_is_new: !classes[lbBestIdx].is_base,
      lb_energy: Math.round((1.0 - lbBestS) * 1000) / 1000,
      lb_rows: lbRows,
      cnn_pred_id: classes[cnnBestIdx].id,
      cnn_pred_name: classes[cnnBestIdx].name,
      cnn_is_new: !classes[cnnBestIdx].is_base,
      cnn_conf: Math.round(cnnBestP * 10) / 10,
      cnn_rows: cnnRows,
      lb_mnist_acc: lbMnistAcc,
      cnn_mnist_acc: cnnMnistAcc,
      n_classes: K,
    };
  }

  window.STUDIO_ENGINE = {
    async init(onProgress) {
      pack = await W.loadWeightPack(
        "../weights/mnist_studio.json",
        "../weights/mnist_studio.bin",
        (r, t) => {
          const pct = t > 0 ? Math.round((r / t) * 95) : 50;
          onProgress(`MNIST LocalBrain + PlainCNN 読み込み中... (${(r / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(1)} MB)`, pct);
        }
      );
      H_m10_f32 = W.toFloat32(pack.tensors["m10.H_lb"]);
      F_cnn_f32 = W.toFloat32(pack.tensors["m10.F_cnn"]);
      const Y = pack.tensors["m10.Y"].data;
      m10IdxByDigit = Array.from({ length: 10 }, () => []);
      for (let i = 0; i < Y.length; i++) m10IdxByDigit[Y[i]].push(i);

      resetAll();
      onProgress("準備完了！", 100);
    },

    async handle(path, method, body) {
      if (path === "/api/state") return getState();

      if (path === "/api/reset") {
        resetAll();
        return getState();
      }

      if (path === "/api/clear_base") {
        classes = classes.filter((c) => !c.is_base);
        updateRetention();
        return getState();
      }

      if (path === "/api/delete_class") {
        const targetId = parseInt(body.id, 10);
        classes = classes.filter((c) => c.id !== targetId);
        updateRetention();
        return getState();
      }

      if (path === "/api/teach") {
        const name = String(body.name || "").trim();
        const dataUrl = body.data_url;
        if (!name || !dataUrl) return getState();

        const x28 = await dataUrlToMnist28(dataUrl);
        const h1 = extractLbFeat(x28);

        // Find existing class by id (if provided) or by exact name, else create unlimited new class!
        let targetIdx = -1;
        if (body.id != null) {
          targetIdx = classes.findIndex((c) => c.id === parseInt(body.id, 10));
        }
        if (targetIdx === -1) {
          targetIdx = classes.findIndex((c) => c.name === name);
        }

        if (targetIdx === -1) {
          const fc_w = new Float32Array(256);
          for (let d = 0; d < 256; d++) fc_w[d] = randn() * 0.02;
          classes.push({
            id: nextId++,
            name,
            is_base: false,
            base_digit: -1,
            count: 1,
            thumb: dataUrl,
            w_lb: new Float32Array(h1),
            fc_w,
            fc_b: 0.0,
          });
          targetIdx = classes.length - 1;
        } else {
          const c = classes[targetIdx];
          c.count += 1;
          c.thumb = dataUrl;
          // Running prototype average (for base digits, use gentle online alpha=0.15 so user drawing adapts it)
          const alpha = c.is_base ? 0.15 : 1.0 / c.count;
          for (let d = 0; d < 512; d++) {
            c.w_lb[d] = c.w_lb[d] * (1.0 - alpha) + h1[d] * alpha;
          }
        }

        // PlainCNN online BP+Softmax SGD on frozen backbone + ONLY updating targetIdx's own final-layer row (fairest possible baseline!)
        const shifts = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]];
        const viewFeats = shifts.map(([dy, dx]) => extractCnnFeat(dy === 0 && dx === 0 ? x28 : roll28(x28, dy, dx)));
        const K = classes.length;
        const lr = 0.025;
        for (let step = 0; step < 4; step++) {
          const gradW = new Float32Array(256);
          let gradB = 0.0;
          for (const f of viewFeats) {
            const lg = new Float32Array(K);
            for (let k = 0; k < K; k++) {
              let s = classes[k].fc_b;
              const fk = classes[k].fc_w;
              for (let d = 0; d < 256; d++) s += fk[d] * f[d];
              lg[k] = s;
            }
            const probs = W.softmax(lg, 1.0);
            const err = (probs[targetIdx] - 1.0) / viewFeats.length;
            gradB += err;
            for (let d = 0; d < 256; d++) gradW[d] += err * f[d];
          }
          classes[targetIdx].fc_b -= lr * gradB;
          for (let d = 0; d < 256; d++) classes[targetIdx].fc_w[d] -= lr * gradW[d];
        }

        updateRetention();
        return getState();
      }

      if (path === "/api/test_draw") {
        const dataUrl = body.data_url;
        const x28 = await dataUrlToMnist28(dataUrl);
        const h1 = extractLbFeat(x28);
        const fCnn = extractCnnFeat(x28);
        return predictBoth(h1, fCnn, dataUrl, "手描きテスト入力");
      }

      if (path === "/api/test_mnist") {
        const digit = parseInt(body.digit, 10);
        const list = m10IdxByDigit[digit];
        const idx = list[Math.floor(Math.random() * list.length)];
        const h1 = H_m10_f32.subarray(idx * 512, (idx + 1) * 512);
        const fCnn = F_cnn_f32.subarray(idx * 256, (idx + 1) * 256);
        const X_u8 = pack.tensors["m10.X_u8"].data;
        const imgSlice = X_u8.subarray(idx * 784, (idx + 1) * 784);
        const b64 = gray28ToDataUrl(imgSlice, 140);
        return predictBoth(h1, fCnn, b64, `未見MNISTテスト数字：「${digit}」`);
      }

      throw new Error(`Unknown path: ${path}`);
    },
  };
})();
