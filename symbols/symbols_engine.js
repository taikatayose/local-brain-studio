/**
 * Pure Local Brain vs PlainCNN5 — Unified 13-Class Online Learning Studio (100% browser JS).
 * Faithfully ports UnifiedStudio:
 *   - LocalBrain 50K 5.8M (ZERO BP/Conv2d/BN/Softmax, generative prototype update)
 *   - PlainCNN5 50K 5.8M (5-layer Conv2d+BN folded, SGD cross-entropy on frozen backbone)
 *   - Instant 1,000-photo CIFAR-10 retention tracking on every teach step!
 */
(function () {
  "use strict";

  const W = window.LBWeights;
  const VA = window.LBVisionAudio;
  const CIFAR10_JA = ["飛行機", "自動車", "鳥", "猫", "鹿", "犬", "カエル", "馬", "船", "トラック"];
  const OFFSETS = [
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],  [0, 0],  [0, 1],
    [1, -1],  [1, 0],  [1, 1],
  ];

  let visPack = null;
  let symPack = null;
  let H_c10_f32 = null;
  let F_cnn_f32 = null;
  let c10IdxByCls = null;
  let sess = null;

  function randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function roll32(x3, dy, dx) {
    const out = new Float32Array(3 * 1024);
    for (let c = 0; c < 3; c++) {
      const cBase = c * 1024;
      for (let y = 0; y < 32; y++) {
        const sy = (y - dy + 32) & 31;
        for (let x = 0; x < 32; x++) {
          const sx = (x - dx + 32) & 31;
          out[cBase + y * 32 + x] = x3[cBase + sy * 32 + sx];
        }
      }
    }
    return out;
  }

  /** Run folded PlainCNN5 backbone on a single 3x32x32 float [0,1] CHW image -> 768-D GAP feature. */
  function extractCnnFeat(x3) {
    const mean = symPack.meta.cifar_mean;
    const std = symPack.meta.cifar_std;
    // Convert CHW -> NHWC (32*32, 3) normalized
    let cur = new Float32Array(1024 * 3);
    for (let pix = 0; pix < 1024; pix++) {
      cur[pix * 3] = (x3[pix] - mean[0]) / std[0];
      cur[pix * 3 + 1] = (x3[1024 + pix] - mean[1]) / std[1];
      cur[pix * 3 + 2] = (x3[2048 + pix] - mean[2]) / std[2];
    }
    let H = 32, W_sp = 32;
    const layers = symPack.meta.cnn_layers;

    for (let li = 0; li < layers.length; li++) {
      const lay = layers[li];
      const C_in = lay.c_in;
      const C_out = lay.c_out;
      const W_fwd = symPack.tensors[`cnn.W${li}`];
      const b = symPack.tensors[`cnn.b${li}`].data;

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

      if (lay.pool) {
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
      } else {
        for (let i = 0; i < z.length; i++) if (z[i] < 0) z[i] = 0;
        cur = z;
      }
    }

    // Global Average Pool (2x2 -> 1x1, 768-D)
    const feat = new Float32Array(768);
    const nPix = H * W_sp;
    const inv = 1.0 / nPix;
    for (let p = 0; p < nPix; p++) {
      const off = p * 768;
      for (let c = 0; c < 768; c++) feat[c] += cur[off + c] * inv;
    }
    return feat;
  }

  function extractLbH(x3) {
    const raw = VA.extractVisRaw(x3, visPack);
    const nrm = W.l2norm(raw) + 1e-12;
    const out = new Float32Array(768);
    for (let i = 0; i < 768; i++) out[i] = raw[i] / nrm;
    return out;
  }

  function updateRetention() {
    const N = symPack.meta.n_test;
    const Y = symPack.tensors["c10.Y"].data;

    // Normalize active rows of W_gen
    const Wn = new Float32Array(13 * 768);
    for (let c = 0; c < 13; c++) {
      if (!sess.seen[c]) continue;
      const base = c * 768;
      let sq = 0;
      for (let d = 0; d < 768; d++) sq += sess.W_gen[base + d] * sess.W_gen[base + d];
      const inv = 1.0 / (Math.sqrt(sq) + 1e-12);
      for (let d = 0; d < 768; d++) Wn[base + d] = sess.W_gen[base + d] * inv;
    }

    let okLb = 0, okCnn = 0;
    for (let i = 0; i < N; i++) {
      const fBase = i * 768;
      let bestLb = -1, bestLbS = -1e9;
      let bestCnn = -1, bestCnnS = -1e9;
      for (let c = 0; c < 13; c++) {
        if (!sess.seen[c]) continue;
        const wBase = c * 768;
        let sLb = 0;
        let sCnn = sess.fc_b[c];
        for (let d = 0; d < 768; d++) {
          sLb += H_c10_f32[fBase + d] * Wn[wBase + d];
          sCnn += F_cnn_f32[fBase + d] * sess.fc_w[wBase + d];
        }
        if (sLb > bestLbS) { bestLbS = sLb; bestLb = c; }
        if (sCnn > bestCnnS) { bestCnnS = sCnn; bestCnn = c; }
      }
      if (bestLb === Y[i]) okLb++;
      if (bestCnn === Y[i]) okCnn++;
    }
    sess.lb_c10_acc = Math.round((okLb / N) * 1000) / 10;
    sess.cnn_c10_acc = Math.round((okCnn / N) * 1000) / 10;
  }

  function createFreshSession() {
    const W_gen_base = visPack.tensors["v1.W_gen_base"].data;
    const W_gen = new Float32Array(13 * 768);
    W_gen.set(W_gen_base.subarray(0, Math.min(W_gen_base.length, 13 * 768)));

    const fc_w = new Float32Array(13 * 768);
    const fc_b = new Float32Array(13);
    fc_w.set(symPack.tensors["cnn.fc_w"].data, 0);
    fc_b.set(symPack.tensors["cnn.fc_b"].data, 0);
    for (let i = 10 * 768; i < 13 * 768; i++) fc_w[i] = randn() * 0.02;

    const seen = new Uint8Array(13);
    for (let c = 0; c < 10; c++) seen[c] = 1;

    sess = {
      W_gen,
      fc_w,
      fc_b,
      seen,
      counts: new Float32Array(13),
      new_classes: {},
      lb_c10_acc: 0,
      cnn_c10_acc: 0,
    };
    updateRetention();
  }

  function getState() {
    let nClasses = 0;
    for (let c = 0; c < 13; c++) if (sess.seen[c]) nClasses++;
    const keys = Object.keys(sess.new_classes).map(Number).sort((a, b) => a - b);
    return {
      lb_c10_acc: sess.lb_c10_acc,
      cnn_c10_acc: sess.cnn_c10_acc,
      n_classes: nClasses,
      new_classes: keys.map((k) => sess.new_classes[k]),
    };
  }

  function predictBoth(hVec, fCnn, imgB64, srcLabel) {
    const lbRows = [];
    let lbBestC = -1, lbBestS = -1e9;
    const cnnLogits = new Float32Array(13);
    cnnLogits.fill(-1e9);

    for (let c = 0; c < 13; c++) {
      if (!sess.seen[c]) continue;
      const base = c * 768;
      let sq = 0, dot = 0, lg = sess.fc_b[c];
      for (let d = 0; d < 768; d++) {
        const w = sess.W_gen[base + d];
        sq += w * w;
        dot += w * hVec[d];
        lg += sess.fc_w[base + d] * fCnn[d];
      }
      const sv = dot / (Math.sqrt(sq) + 1e-12);
      const nm = c < 10 ? CIFAR10_JA[c] : sess.new_classes[c].name;
      lbRows.push({ id: c, name: nm, is_new: c >= 10, score: Math.round(Math.max(0, sv) * 1000) / 10 });
      if (sv > lbBestS) { lbBestS = sv; lbBestC = c; }
      cnnLogits[c] = lg;
    }

    const probs = W.softmax(cnnLogits, 1.0);
    const cnnRows = [];
    let cnnBestC = -1, cnnBestP = -1.0;
    for (let c = 0; c < 13; c++) {
      if (!sess.seen[c]) continue;
      const pv = probs[c] * 100.0;
      const nm = c < 10 ? CIFAR10_JA[c] : sess.new_classes[c].name;
      cnnRows.push({ id: c, name: nm, is_new: c >= 10, score: Math.round(pv * 10) / 10 });
      if (pv > cnnBestP) { cnnBestP = pv; cnnBestC = c; }
    }

    let nClasses = 0;
    for (let c = 0; c < 13; c++) if (sess.seen[c]) nClasses++;

    return {
      img: imgB64,
      source: srcLabel,
      lb_pred_id: lbBestC,
      lb_pred_name: lbBestC < 10 ? CIFAR10_JA[lbBestC] : sess.new_classes[lbBestC].name,
      lb_is_new: lbBestC >= 10,
      lb_energy: Math.round((1.0 - lbBestS) * 1000) / 1000,
      lb_rows: lbRows,
      cnn_pred_id: cnnBestC,
      cnn_pred_name: cnnBestC < 10 ? CIFAR10_JA[cnnBestC] : sess.new_classes[cnnBestC].name,
      cnn_is_new: cnnBestC >= 10,
      cnn_conf: Math.round(cnnBestP * 10) / 10,
      cnn_rows: cnnRows,
      lb_c10_acc: sess.lb_c10_acc,
      cnn_c10_acc: sess.cnn_c10_acc,
      n_classes: nClasses,
    };
  }

  window.STUDIO_ENGINE = {
    async init(onProgress) {
      visPack = await W.loadWeightPack(
        "../weights/vision_v1_lb.json",
        "../weights/vision_v1_lb.bin",
        (r, t) => {
          const pct = t > 0 ? Math.round((r / t) * 40) : 20;
          onProgress(`Local Brain 50K 読み込み中... (${(r / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(1)} MB)`, pct);
        }
      );
      symPack = await W.loadWeightPack(
        "../weights/symbols_cnn.json",
        "../weights/symbols_cnn.bin",
        (r, t) => {
          const pct = 40 + (t > 0 ? Math.round((r / t) * 55) : 45);
          onProgress(`PlainCNN5 + 未見CIFAR-10 1,000枚読み込み中... (${(r / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(1)} MB)`, pct);
        }
      );
      H_c10_f32 = W.toFloat32(symPack.tensors["c10.H_lb"]);
      F_cnn_f32 = W.toFloat32(symPack.tensors["c10.F_cnn"]);
      const Y = symPack.tensors["c10.Y"].data;
      c10IdxByCls = Array.from({ length: 10 }, () => []);
      for (let i = 0; i < Y.length; i++) c10IdxByCls[Y[i]].push(i);

      createFreshSession();
      onProgress("準備完了！", 100);
    },

    async handle(path, method, body) {
      if (path === "/api/state") return getState();
      if (path === "/api/reset") {
        createFreshSession();
        return getState();
      }
      if (path === "/api/teach") {
        const slot = parseInt(body.slot, 10);
        const name = String(body.name || `新記号${slot + 1}`);
        const dataUrl = body.data_url;
        const cId = 10 + slot;

        const x3 = await VA.dataUrlTo3chCentered(dataUrl);
        const h1 = extractLbH(x3);
        sess.counts[cId] += 1.0;
        const alpha = 1.0 / sess.counts[cId];
        const wBase = cId * 768;
        for (let d = 0; d < 768; d++) {
          sess.W_gen[wBase + d] = sess.W_gen[wBase + d] * (1.0 - alpha) + h1[d] * alpha;
        }
        sess.seen[cId] = 1;

        // PlainCNN5 online SGD on frozen backbone features (3 micro-saccade views for responsive browser speed!)
        const shifts = [[0, 0], [-2, 0], [2, 0]];
        const viewFeats = shifts.map(([dy, dx]) => extractCnnFeat(dy === 0 && dx === 0 ? x3 : roll32(x3, dy, dx)));
        const lr = 0.05;
        for (let step = 0; step < 4; step++) {
          const gradW = new Float32Array(768);
          let gradB = 0.0;
          for (const f of viewFeats) {
            const lg = new Float32Array(13);
            lg.fill(-1e9);
            for (let c = 0; c < 13; c++) {
              if (!sess.seen[c]) continue;
              let s = sess.fc_b[c];
              const cb = c * 768;
              for (let d = 0; d < 768; d++) s += sess.fc_w[cb + d] * f[d];
              lg[c] = s;
            }
            const probs = W.softmax(lg, 1.0);
            const err = (probs[cId] - 1.0) / viewFeats.length;
            gradB += err;
            for (let d = 0; d < 768; d++) gradW[d] += err * f[d];
          }
          sess.fc_b[cId] -= lr * gradB;
          for (let d = 0; d < 768; d++) sess.fc_w[wBase + d] -= lr * gradW[d];
        }

        if (!sess.new_classes[cId]) {
          sess.new_classes[cId] = { id: cId, name, count: 1, thumb: dataUrl };
        } else {
          sess.new_classes[cId].count += 1;
          sess.new_classes[cId].name = name;
          sess.new_classes[cId].thumb = dataUrl;
        }

        updateRetention();
        return getState();
      }

      if (path === "/api/test_draw") {
        const dataUrl = body.data_url;
        const x3 = await VA.dataUrlTo3chCentered(dataUrl);
        const h1 = extractLbH(x3);
        const fCnn = extractCnnFeat(x3);
        return predictBoth(h1, fCnn, dataUrl, "手描きテスト入力");
      }

      if (path === "/api/test_cifar") {
        const clsId = parseInt(body.cls, 10);
        const list = c10IdxByCls[clsId];
        const idx = list[Math.floor(Math.random() * list.length)];
        const h1 = H_c10_f32.subarray(idx * 768, (idx + 1) * 768);
        const fCnn = F_cnn_f32.subarray(idx * 768, (idx + 1) * 768);
        const X_u8 = symPack.tensors["c10.X_u8"].data;
        const imgSlice = X_u8.subarray(idx * 3072, (idx + 1) * 3072);
        const b64 = VA.rgb32ToDataUrl(imgSlice, true, 140);
        return predictBoth(h1, fCnn, b64, `未見CIFAR-10実写：${CIFAR10_JA[clsId]}`);
      }

      throw new Error(`Unknown path: ${path}`);
    },
  };
})();
