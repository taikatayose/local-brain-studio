/**
 * Pure Local Brain — Compositional Zero-Shot Feature Grounding Studio (100% browser JS).
 * Faithfully ports BiologicalVisualCortex (V4 Color + Scale + IPS Numerosity + 50K LocalBrain IT 768-D)
 * + CompositionalLocalBrain (strictly local dendritic branch plasticity, ZERO BP / ZERO Softmax).
 */
(function () {
  "use strict";

  const W = window.LBWeights;
  const VA = window.LBVisionAudio;

  const BG_RGB = [10 / 255.0, 16 / 255.0, 30 / 255.0];
  const GROUPS = [
    { name: "色 (V4)", start: 0, end: 18, color: "#f472b6" },
    { name: "大きさ (Scale)", start: 18, end: 30, color: "#38bdf8" },
    { name: "個数・位置 (IPS)", start: 30, end: 44, color: "#34d399" },
    { name: "形・模様 (IT)", start: 44, end: 812, color: "#a78bfa" },
  ];
  const D = 812;

  let visPack = null;
  let examples = [];
  let tagList = [];
  let W_attr = null; // Float32Array(K * D)
  let b_attr = null; // Float32Array(K)
  let u_g = null;    // Float32Array(K * 4)

  async function decodeCanvasRgb64(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const cvs = document.createElement("canvas");
        cvs.width = 64;
        cvs.height = 64;
        const ctx = cvs.getContext("2d");
        ctx.drawImage(img, 0, 0, 64, 64);
        const rgba = ctx.getImageData(0, 0, 64, 64).data;
        const rgb = new Float32Array(64 * 64 * 3);
        for (let i = 0; i < 4096; i++) {
          rgb[i * 3] = rgba[i * 4] / 255.0;
          rgb[i * 3 + 1] = rgba[i * 4 + 1] / 255.0;
          rgb[i * 3 + 2] = rgba[i * 4 + 2] / 255.0;
        }
        resolve(rgb);
      };
      img.onerror = reject;
      img.src = dataUrl;
    });
  }

  function countConnectedBlobs(mask) {
    const visited = new Uint8Array(4096);
    const areas = [];
    let bestPixels = [];
    const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [-1, 1], [1, -1], [1, 1]];
    const q = new Int32Array(4096);

    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const idx0 = y * 64 + x;
        if (mask[idx0] && !visited[idx0]) {
          let head = 0, tail = 0;
          q[tail++] = idx0;
          visited[idx0] = 1;
          const pix = [];
          while (head < tail) {
            const cur = q[head++];
            pix.push(cur);
            const cy = cur >> 6, cx = cur & 63;
            for (const [dy, dx] of dirs) {
              const ny = cy + dy, nx = cx + dx;
              if (ny >= 0 && ny < 64 && nx >= 0 && nx < 64) {
                const ni = ny * 64 + nx;
                if (mask[ni] && !visited[ni]) {
                  visited[ni] = 1;
                  q[tail++] = ni;
                }
              }
            }
          }
          if (pix.length >= 10) {
            areas.push(pix.length);
            if (pix.length > bestPixels.length) bestPixels = pix;
          }
        }
      }
    }
    const blobMask = new Uint8Array(4096);
    for (const p of bestPixels) blobMask[p] = 1;
    return { count: areas.length, areas, blobMask };
  }

  function cropBlobTo32(blobMask, by0, by1, bx0, bx1) {
    const cw = bx1 - bx0;
    const ch = by1 - by0;
    const side = Math.max(cw, ch);
    const sq = document.createElement("canvas");
    sq.width = side;
    sq.height = side;
    const sctx = sq.getContext("2d");
    const id = sctx.createImageData(side, side);
    const ox = Math.floor((side - cw) / 2);
    const oy = Math.floor((side - ch) / 2);
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const v = blobMask[(by0 + y) * 64 + (bx0 + x)] ? 255 : 0;
        const p = ((oy + y) * side + (ox + x)) * 4;
        id.data[p] = v; id.data[p + 1] = v; id.data[p + 2] = v; id.data[p + 3] = 255;
      }
    }
    sctx.putImageData(id, 0, 0);

    const pad32 = document.createElement("canvas");
    pad32.width = 32;
    pad32.height = 32;
    const pctx = pad32.getContext("2d");
    pctx.fillStyle = "#000000";
    pctx.fillRect(0, 0, 32, 32);
    pctx.drawImage(sq, 4, 4, 24, 24);
    const rgba = pctx.getImageData(0, 0, 32, 32).data;
    const x3 = new Float32Array(3 * 1024);
    for (let i = 0; i < 1024; i++) {
      const v = rgba[i * 4] / 255.0;
      x3[i] = v;
      x3[1024 + i] = v;
      x3[2048 + i] = v;
    }
    return x3;
  }

  function encodeImage64(arr64) {
    const mask = new Uint8Array(4096);
    let nInk = 0;
    for (let i = 0; i < 4096; i++) {
      const d = Math.max(
        Math.abs(arr64[i * 3] - BG_RGB[0]),
        Math.abs(arr64[i * 3 + 1] - BG_RGB[1]),
        Math.abs(arr64[i * 3 + 2] - BG_RGB[2])
      );
      if (d > 0.14) {
        mask[i] = 1;
        nInk++;
      }
    }
    if (nInk < 8) return new Float32Array(D);

    // 1. V4 Color Opponency (18 dims)
    const cProtos = [
      [1.0, 0.15, 0.2],
      [1.0, 0.85, 0.15],
      [0.2, 0.9, 0.45],
      [0.2, 0.7, 1.0],
      [0.75, 0.35, 1.0],
      [0.95, 0.95, 0.95],
    ];
    const pNorm = cProtos.map((p) => {
      const n = Math.hypot(p[0], p[1], p[2]) + 1e-5;
      return [p[0] / n, p[1] / n, p[2] / n];
    });
    let rSum = 0, gSum = 0, bSum = 0, satSum = 0;
    let rSq = 0, gSq = 0, bSq = 0;
    const hueSum = new Float32Array(6);
    const hueMax = new Float32Array(6);

    let y0 = 64, y1 = 0, x0 = 64, x1 = 0;
    let xsSum = 0, ysSum = 0, xsSq = 0;

    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const i = y * 64 + x;
        if (!mask[i]) continue;
        if (y < y0) y0 = y;
        if (y + 1 > y1) y1 = y + 1;
        if (x < x0) x0 = x;
        if (x + 1 > x1) x1 = x + 1;
        xsSum += x; ysSum += y; xsSq += x * x;

        const r = arr64[i * 3], g = arr64[i * 3 + 1], b = arr64[i * 3 + 2];
        rSum += r; gSum += g; bSum += b;
        rSq += r * r; gSq += g * g; bSq += b * b;
        satSum += Math.max(r, g, b) - Math.min(r, g, b);
        const cn = Math.hypot(r, g, b) + 1e-5;
        const rn = r / cn, gn = g / cn, bn = b / cn;
        for (let k = 0; k < 6; k++) {
          const dr = rn - pNorm[k][0], dg = gn - pNorm[k][1], db = bn - pNorm[k][2];
          const v = Math.exp(-(dr * dr + dg * dg + db * db) / 0.08);
          hueSum[k] += v;
          if (v > hueMax[k]) hueMax[k] = v;
        }
      }
    }
    const rM = rSum / nInk, gM = gSum / nInk, bM = bSum / nInk;
    const sat = satSum / nInk;
    const colorVar = (
      Math.sqrt(Math.max(0, rSq / nInk - rM * rM)) +
      Math.sqrt(Math.max(0, gSq / nInk - gM * gM)) +
      Math.sqrt(Math.max(0, bSq / nInk - bM * bM))
    ) / 3.0;
    const fColor = new Float32Array(18);
    for (let k = 0; k < 6; k++) {
      fColor[k] = (hueSum[k] / nInk) * 3.0;
      fColor[6 + k] = hueMax[k] * 0.8;
    }
    fColor[12] = rM - 0.5;
    fColor[13] = gM - 0.5;
    fColor[14] = bM - 0.5;
    fColor[15] = (rM - gM) * 2.0;
    fColor[16] = (bM - 0.5 * (rM + gM)) * 2.0;
    fColor[17] = sat + colorVar * 2.0;
    const cNrm = W.l2norm(fColor) + 1e-5;
    for (let i = 0; i < 18; i++) fColor[i] /= cNrm;

    // 2. Scale / Size / Aspect (12 dims)
    const bw = (x1 - x0) / 64.0;
    const bh = (y1 - y0) / 64.0;
    const fillRatio = nInk / Math.max(1.0, (x1 - x0) * (y1 - y0));
    let { count: nBlobs, blobMask } = countConnectedBlobs(mask);
    let hasBlob = false;
    let by0 = 64, by1 = 0, bx0 = 64, bx1 = 0;
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        if (blobMask[y * 64 + x]) {
          hasBlob = true;
          if (y < by0) by0 = y;
          if (y + 1 > by1) by1 = y + 1;
          if (x < bx0) bx0 = x;
          if (x + 1 > bx1) bx1 = x + 1;
        }
      }
    }
    if (!hasBlob) {
      blobMask = mask;
      by0 = y0; by1 = y1; bx0 = x0; bx1 = x1;
    }
    const blobBw = (bx1 - bx0) / 64.0;
    const blobBh = (by1 - by0) / 64.0;
    const blobSpan = Math.max(blobBw, blobBh);
    const szCenters = [0.14, 0.28, 0.44, 0.62, 0.82];
    const totCenters = [0.15, 0.35, 0.60, 0.85];
    const fScale = new Float32Array(12);
    for (let i = 0; i < 5; i++) {
      const z = (blobSpan - szCenters[i]) / 0.12;
      fScale[i] = Math.exp(-0.5 * z * z) * 2.0;
    }
    const maxB = Math.max(bw, bh);
    for (let i = 0; i < 4; i++) {
      const z = (maxB - totCenters[i]) / 0.16;
      fScale[5 + i] = Math.exp(-0.5 * z * z) * 0.6;
    }
    fScale[9] = Math.log((blobBw + 0.05) / (blobBh + 0.05));
    fScale[10] = fillRatio;
    fScale[11] = blobSpan * 2.0;
    const sNrm = W.l2norm(fScale) + 1e-5;
    for (let i = 0; i < 12; i++) fScale[i] /= sNrm;

    // 3. IPS Numerosity & Position (14 dims)
    const fNum = new Float32Array(14);
    const nb = Math.min(nBlobs, 6);
    for (let i = 0; i < 5; i++) {
      const z = (nb - (i + 1)) / 0.48;
      fNum[i] = Math.exp(-0.5 * z * z) * 2.2;
    }
    fNum[5] = nBlobs === 1 ? 1.5 : 0.0;
    fNum[6] = nBlobs >= 2 ? 1.5 : 0.0;
    const xsMean = xsSum / nInk;
    const spreadX = Math.sqrt(Math.max(0, xsSq / nInk - xsMean * xsMean)) / 32.0;
    fNum[7] = spreadX;
    const cxNorm = xsMean / 64.0;
    const cyNorm = (ysSum / nInk) / 64.0;
    const posC = [0.22, 0.50, 0.78];
    for (let i = 0; i < 3; i++) {
      const zx = (cxNorm - posC[i]) / 0.18;
      const zy = (cyNorm - posC[i]) / 0.18;
      fNum[8 + i] = Math.exp(-0.5 * zx * zx) * 0.9;
      fNum[11 + i] = Math.exp(-0.5 * zy * zy) * 0.9;
    }
    const nNrm = W.l2norm(fNum) + 1e-5;
    for (let i = 0; i < 14; i++) fNum[i] /= nNrm;

    // 4. 50K Local Brain IT Visual Cortex (768 dims)
    const x3 = cropBlobTo32(blobMask, by0, by1, bx0, bx1);
    const rawIt = VA.extractVisRaw(x3, visPack);
    const itNrm = W.l2norm(rawIt) + 1e-12;

    const feat = new Float32Array(D);
    for (let i = 0; i < 18; i++) feat[i] = fColor[i] * 1.25;
    for (let i = 0; i < 12; i++) feat[18 + i] = fScale[i] * 1.25;
    for (let i = 0; i < 14; i++) feat[30 + i] = fNum[i] * 1.35;
    for (let i = 0; i < 768; i++) feat[44 + i] = (rawIt[i] / itNrm) * 1.35;

    const totNrm = W.l2norm(feat) + 1e-6;
    for (let i = 0; i < D; i++) feat[i] /= totNrm;
    return feat;
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function localRebalance() {
    const K = tagList.length;
    const N = examples.length;
    const G = GROUPS.length;
    if (K === 0 || N === 0) {
      W_attr = null; b_attr = null; u_g = null;
      return;
    }
    const Wm = new Float32Array(K * D);
    const bm = new Float32Array(K);
    const ug = new Float32Array(K * G);
    const yBar = new Float32Array(K);
    yBar.fill(0.5);

    const nSweeps = 220;
    const rand = mulberry32(2026 + N * 17 + K * 31);
    const order = Array.from({ length: N }, (_, i) => i);
    const cBuf = new Float32Array(K * G);
    const gBuf = new Float32Array(K * G);

    for (let sw = 0; sw < nSweeps; sw++) {
      const cosF = 0.08 + 0.92 * 0.5 * (1.0 + Math.cos((Math.PI * sw) / nSweeps));
      const lrW = 0.75 * cosF;
      const lrB = 0.22 * cosF;
      const lrU = 2.40 * cosF;
      const wdW = 0.006 * cosF;
      const decU = 0.14 * cosF;

      for (let i = N - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }

      for (let oi = 0; oi < N; oi++) {
        const ex = examples[order[oi]];
        const x = ex.feat;
        for (let k = 0; k < K; k++) {
          const yk = ex.tagSet.has(tagList[k]) ? 1.0 : 0.0;
          yBar[k] = 0.95 * yBar[k] + 0.05 * yk;
          const ybc = Math.max(0.08, Math.min(0.92, yBar[k]));
          const hw = Math.max(0.25, Math.min(3.5, yk > 0.5 ? 0.5 / ybc : 0.5 / (1.0 - ybc)));

          let z = bm[k];
          const wBase = k * D;
          for (let gi = 0; gi < G; gi++) {
            const s0 = GROUPS[gi].start, s1 = GROUPS[gi].end;
            let dot = 0;
            for (let d = s0; d < s1; d++) dot += Wm[wBase + d] * x[d];
            const gain = 1.0 / (1.0 + Math.exp(-ug[k * G + gi]));
            cBuf[k * G + gi] = dot;
            gBuf[k * G + gi] = gain;
            z += dot * gain;
          }
          const p = 1.0 / (1.0 + Math.exp(-z));
          const err = (yk - p) * hw;

          for (let gi = 0; gi < G; gi++) {
            const s0 = GROUPS[gi].start, s1 = GROUPS[gi].end;
            const gain = gBuf[k * G + gi];
            const step = lrW * err * gain;
            for (let d = s0; d < s1; d++) {
              Wm[wBase + d] += step * x[d] - wdW * Wm[wBase + d];
            }
            let nu = ug[k * G + gi] + lrU * (err * cBuf[k * G + gi]) * gain * (1.0 - gain) - decU * gain;
            if (nu < -5.5) nu = -5.5;
            else if (nu > 5.5) nu = 5.5;
            ug[k * G + gi] = nu;
          }
          bm[k] += lrB * err;
        }
      }
    }

    W_attr = Wm;
    b_attr = bm;
    u_g = ug;
  }

  function statePayload() {
    return {
      n_examples: examples.length,
      tag_list: tagList.slice(),
      examples: examples.map((e) => ({ id: e.id, img: e.img, tags: e.tags })),
    };
  }

  window.STUDIO_ENGINE = {
    async init(onProgress) {
      visPack = await W.loadWeightPack(
        "../weights/vision_v1_lb.json",
        "../weights/vision_v1_lb.bin",
        (r, t) => {
          const pct = t > 0 ? Math.round((r / t) * 95) : 50;
          onProgress(`視覚野モデル読み込み中... (${(r / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(1)} MB)`, pct);
        }
      );
      examples = [];
      tagList = [];
      W_attr = null; b_attr = null; u_g = null;
      onProgress("準備完了！", 100);
    },

    async handle(path, method, body) {
      if (path === "/api/state") return statePayload();
      if (path === "/api/reset") {
        examples = [];
        tagList = [];
        W_attr = null; b_attr = null; u_g = null;
        return statePayload();
      }
      if (path === "/api/teach") {
        const rawTags = body.tags || [];
        const cleanTags = [];
        for (const t of rawTags) {
          const s = String(t).trim();
          if (s && !cleanTags.includes(s)) cleanTags.push(s);
        }
        if (cleanTags.length === 0) return statePayload();
        const arr64 = await decodeCanvasRgb64(body.data_url || "");
        const feat = encodeImage64(arr64);
        for (const t of cleanTags) {
          if (!tagList.includes(t)) tagList.push(t);
        }
        examples.push({
          id: examples.length + 1,
          img: body.data_url || "",
          tags: cleanTags,
          tagSet: new Set(cleanTags),
          feat,
        });
        localRebalance();
        return statePayload();
      }
      if (path === "/api/predict") {
        if (tagList.length === 0 || !W_attr) {
          return {
            ready: false,
            msg: "脳は完全白紙（学習データ0件）です！まず左パネルで2〜4枚の絵と特徴タグを教えてください。",
          };
        }
        const arr64 = await decodeCanvasRgb64(body.data_url || "");
        const feat = encodeImage64(arr64);
        if (W.l2norm(feat) < 1e-4) {
          return { ready: false, msg: "テストキャンバスに絵を描いてからボタンを押してください！" };
        }
        const K = tagList.length;
        const G = GROUPS.length;
        const preds = [];
        const detectedTags = [];

        for (let k = 0; k < K; k++) {
          let z = b_attr[k];
          const wBase = k * D;
          const gains = [];
          let totG = 1e-6;
          for (let gi = 0; gi < G; gi++) {
            const s0 = GROUPS[gi].start, s1 = GROUPS[gi].end;
            let dot = 0;
            for (let d = s0; d < s1; d++) dot += W_attr[wBase + d] * feat[d];
            const gain = 1.0 / (1.0 + Math.exp(-u_g[k * G + gi]));
            gains.push(gain);
            totG += gain;
            z += dot * gain;
          }
          const p = 1.0 / (1.0 + Math.exp(-z));
          const groupPcts = GROUPS.map((g, gi) => ({
            name: g.name,
            color: g.color,
            pct: Math.round((gains[gi] / totG) * 1000) / 10,
          }));
          let topGroup = groupPcts[0];
          for (const gp of groupPcts) if (gp.pct > topGroup.pct) topGroup = gp;
          const isOn = p >= 0.50;
          if (isOn) detectedTags.push(tagList[k]);
          preds.push({
            tag: tagList[k],
            prob: Math.round(p * 1000) / 10,
            active: isOn,
            top_group: topGroup.name,
            groups: groupPcts,
          });
        }
        preds.sort((a, b) => b.prob - a.prob);

        const detSet = new Set(detectedTags);
        let isNovel = detSet.size >= 2;
        if (isNovel) {
          for (const ex of examples) {
            if (ex.tagSet.size === detSet.size && [...detSet].every((t) => ex.tagSet.has(t))) {
              isNovel = false;
              break;
            }
          }
        }
        return {
          ready: true,
          detected_tags: detectedTags,
          is_novel_combo: isNovel,
          predictions: preds,
        };
      }
      throw new Error(`Unknown path: ${path}`);
    },
  };
})();
