/**
 * Pure Local Brain — English 2-Column Neocortex Character LM Engine (100% browser JS).
 * Faithfully ports ColumnSpec + Fast-Weight Hebbian Assoc + gated_fwd_dn_res.
 */
(function () {
  "use strict";

  const W = window.LBWeights;
  let pack = null;
  let state = null;

  function dispChar(ch) {
    if (ch === " ") return "␣";
    if (ch === "\n") return "↵";
    return ch;
  }

  function normalizeText(txt) {
    return txt
      .replace(/\u2018|\u2019/g, "'")
      .replace(/\u201c|\u201d/g, '"')
      .replace(/\u2013|\u2014/g, "-")
      .replace(/\u2026/g, "...")
      .replace(/\r\n/g, "\n")
      .replace(/\r/g, "\n")
      .replace(/\t|\xa0/g, " ");
  }

  function gatedFwdDnRes(x, Wa, ba, Wg, bg, skip, resScale) {
    const H = Wa.shape[0];
    const u = W.matvec(Wa, x, null, ba);
    const v = W.matvec(Wg, x, null, bg);
    const raw = new Float32Array(H);
    let sq = 0.0;
    for (let i = 0; i < H; i++) {
      const g = 1.0 / (1.0 + Math.exp(-v[i]));
      const r = u[i] * g;
      raw[i] = r;
      sq += r * r;
    }
    const invRms = 1.0 / Math.sqrt(sq / H + 0.10);
    const out = new Float32Array(H);
    if (skip) {
      for (let i = 0; i < H; i++) out[i] = skip[i] + resScale * (raw[i] * invRms);
    } else {
      for (let i = 0; i < H; i++) out[i] = raw[i] * invRms;
    }
    return out;
  }

  function concatArrays(arrs) {
    let total = 0;
    for (const a of arrs) total += a.length;
    const out = new Float32Array(total);
    let off = 0;
    for (const a of arrs) {
      out.set(a, off);
      off += a.length;
    }
    return out;
  }

  function topKIndices(arr, k) {
    const idx = Array.from({ length: arr.length }, (_, i) => i);
    idx.sort((a, b) => arr[b] - arr[a]);
    return idx.slice(0, k);
  }

  function resetState() {
    const meta = pack.meta;
    const colStates = [];
    for (const col of meta.cols) {
      const s_st = [];
      const p_in = [];
      const bufs = [];
      for (let l = 0; l < col.L_num; l++) {
        s_st.push(new Float32Array(col.H_head * col.d_head));
        const dim = l === 0 ? col.D_e : col.H_dim;
        p_in.push(new Float32Array(dim));
        const nShift = l === 0 ? col.l0_shifts : 2;
        const b = [];
        for (let s = 0; s < nShift; s++) b.push(new Float32Array(dim));
        bufs.push(b);
      }
      let M_st = null;
      if (col.assoc) {
        M_st = new Float32Array(col.assoc.H_q * col.assoc.d_v * col.assoc.d_q);
      }
      colStates.push({ s_st, p_in, bufs, M_st });
    }
    state = {
      colStates,
      totalChars: 0,
      lastLogits: null,
      lastTelemetry: null,
    };
  }

  function stepChar(ch, recordTelemetry) {
    const meta = pack.meta;
    const T = pack.tensors;
    const V = meta.V;
    const defaultId = meta.stoi[" "] !== undefined ? meta.stoi[" "] : 0;
    const cid = meta.stoi[ch] !== undefined ? meta.stoi[ch] : defaultId;

    const zTotal = new Float32Array(V);
    const tierZ = [null, null, null, null];
    const tierNeurons = [null, null, null, null];
    const tierEnergies = [null, null, null, null];
    const tierAlphas = [null, null, null, null];
    const tierDz = [0, 0, 0, 0];

    for (let cIdx = 0; cIdx < meta.cols.length; cIdx++) {
      const col = meta.cols[cIdx];
      const st = state.colStates[cIdx];
      const cp = `c${cIdx}`;
      const E_tok = T[`${cp}.E_tok`].data;
      let h = E_tok.slice(cid * col.D_e, (cid + 1) * col.D_e);
      const zC = new Float32Array(V);

      for (let l = 0; l < col.L_num; l++) {
        const lp = `${cp}.l${l}`;
        const uA = W.matvec(T[`${lp}.W_alpha`], h, null, T[`${lp}.b_alpha`].data);
        if (col.has_onset) {
          const prev = st.p_in[l];
          const dx = new Float32Array(h.length);
          for (let i = 0; i < h.length; i++) dx[i] = h[i] - prev[i];
          st.p_in[l] = h;
          W.matvec(T[`${lp}.W_dalpha`], dx, uA, null, true);
        }
        const H_head = col.H_head;
        const d_head = col.d_head;
        const alpha = new Float32Array(H_head);
        for (let hi = 0; hi < H_head; hi++) {
          let a = 1.0 / (1.0 + Math.exp(-uA[hi]));
          if (a < 0.02) a = 0.02;
          else if (a > 0.996) a = 0.996;
          alpha[hi] = a;
        }

        const vFlat = W.matvec(T[`${lp}.W_val`], h);
        const sPrev = st.s_st[l];
        const sNew = new Float32Array(H_head * d_head);
        let sqS = 0.0;
        for (let hi = 0; hi < H_head; hi++) {
          const a = alpha[hi];
          const oma = 1.0 - a;
          const base = hi * d_head;
          for (let di = 0; di < d_head; di++) {
            const val = a * sPrev[base + di] + oma * vFlat[base + di];
            sNew[base + di] = val;
            sqS += val * val;
          }
        }
        st.s_st[l] = sNew;

        const invRmsS = 1.0 / Math.sqrt(sqS / (H_head * d_head) + 0.10);
        const sDn = new Float32Array(H_head * d_head);
        for (let i = 0; i < sDn.length; i++) sDn[i] = sNew[i] * invRmsS;

        let hNext;
        if (l === 0) {
          const inL = concatArrays([h, ...st.bufs[l], sDn]);
          st.bufs[l] = [h, ...st.bufs[l].slice(0, st.bufs[l].length - 1)];
          hNext = gatedFwdDnRes(inL, T[`${lp}.Wa`], T[`${lp}.ba`].data, T[`${lp}.Wg`], T[`${lp}.bg`].data, null, 1.0);
        } else {
          const inL = concatArrays([h, st.bufs[l][0], st.bufs[l][1], sDn]);
          st.bufs[l] = [h, st.bufs[l][0]];
          hNext = gatedFwdDnRes(inL, T[`${lp}.Wa`], T[`${lp}.ba`].data, T[`${lp}.Wg`], T[`${lp}.bg`].data, h, 0.55);
        }
        h = hNext;

        const dz = W.matvec(T[`${lp}.Wy`], h, null, T[`${lp}.by`].data);
        const bs = col.boost_scales[l];
        let dzAbs = 0.0;
        for (let i = 0; i < V; i++) {
          dz[i] *= bs;
          zC[i] += dz[i];
          dzAbs += Math.abs(dz[i]);
        }

        if (recordTelemetry) {
          const tier = col.L_num === 4 ? Math.min(3, l) : (l === 0 ? 0 : l === 1 ? 1 : l <= 3 ? 2 : 3);
          if (!(l === col.L_num - 1 && col.assoc)) {
            if (tier < 3 || !col.assoc) {
              if (!tierZ[tier]) tierZ[tier] = new Float32Array(V);
              for (let i = 0; i < V; i++) tierZ[tier][i] += col.weight * zC[i];
            }
          }
          // 32 neuron groups
          const grpSize = h.length / 32;
          const nAct = new Float32Array(32);
          let nMax = 0.0;
          for (let g = 0; g < 32; g++) {
            let s = 0.0;
            const base = g * grpSize;
            for (let j = 0; j < grpSize; j++) s += Math.abs(h[base + j]);
            const v = s / grpSize;
            nAct[g] = v;
            if (v > nMax) nMax = v;
          }
          if (!tierNeurons[tier]) tierNeurons[tier] = new Float32Array(32);
          for (let g = 0; g < 32; g++) {
            tierNeurons[tier][g] += col.weight * Math.min(1.0, nAct[g] / (nMax + 1e-6));
          }

          const headE = new Float32Array(H_head);
          let eMax = 0.0;
          for (let hi = 0; hi < H_head; hi++) {
            let sq = 0.0;
            const base = hi * d_head;
            for (let di = 0; di < d_head; di++) sq += sNew[base + di] * sNew[base + di];
            const e = Math.sqrt(sq / d_head + 1e-6);
            headE[hi] = e;
            if (e > eMax) eMax = e;
          }
          if (!tierEnergies[tier]) tierEnergies[tier] = new Float32Array(H_head);
          if (!tierAlphas[tier]) tierAlphas[tier] = new Float32Array(H_head);
          for (let hi = 0; hi < H_head; hi++) {
            tierEnergies[tier][hi] += col.weight * Math.min(1.0, headE[hi] / (eMax + 1e-6));
            tierAlphas[tier][hi] += col.weight * alpha[hi];
          }
          tierDz[tier] += col.weight * (dzAbs / V);
        }
      }

      if (col.assoc) {
        const ap = `${cp}.assoc`;
        const H_q = col.assoc.H_q;
        const d_q = col.assoc.d_q;
        const d_v = col.assoc.d_v;

        const qRaw = W.matvec(T[`${ap}.W_Q`], h);
        const kRaw = W.matvec(T[`${ap}.W_K`], h);
        const vA = W.matvec(T[`${ap}.W_V`], h);
        const gRaw = W.matvec(T[`${ap}.W_g`], h, null, T[`${ap}.b_g`].data);
        const lams = T[`${ap}.lams`].data;

        const q = new Float32Array(H_q * d_q);
        const k = new Float32Array(H_q * d_q);
        for (let hi = 0; hi < H_q; hi++) {
          const base = hi * d_q;
          let sqQ = 1e-4;
          let sqK = 1e-4;
          for (let di = 0; di < d_q; di++) {
            const qv = qRaw[base + di] > 0 ? qRaw[base + di] : 0;
            const kv = kRaw[base + di] > 0 ? kRaw[base + di] : 0;
            q[base + di] = qv;
            k[base + di] = kv;
            sqQ += qv * qv;
            sqK += kv * kv;
          }
          const invQ = 1.0 / Math.sqrt(sqQ);
          const invK = 1.0 / Math.sqrt(sqK);
          for (let di = 0; di < d_q; di++) {
            q[base + di] *= invQ;
            k[base + di] *= invK;
          }
        }

        const M = st.M_st;
        const rFlat = new Float32Array(H_q * d_v);
        let sqR = 0.0;
        for (let hi = 0; hi < H_q; hi++) {
          const mBase = hi * d_v * d_q;
          const qBase = hi * d_q;
          const vBase = hi * d_v;
          const lam = lams[hi];
          const gam = 1.0 / (1.0 + Math.exp(-gRaw[hi]));
          for (let vi = 0; vi < d_v; vi++) {
            const row = mBase + vi * d_q;
            let dot = 0.0;
            const vv = vA[vBase + vi] * gam;
            for (let qi = 0; qi < d_q; qi++) {
              const mVal = M[row + qi];
              dot += mVal * q[qBase + qi];
              M[row + qi] = lam * mVal + vv * k[qBase + qi];
            }
            rFlat[vBase + vi] = dot;
            sqR += dot * dot;
          }
        }
        const invRmsR = 1.0 / Math.sqrt(sqR / rFlat.length + 0.10);
        for (let i = 0; i < rFlat.length; i++) rFlat[i] *= invRmsR;

        const inA = concatArrays([h, rFlat]);
        const hA = gatedFwdDnRes(inA, T[`${ap}.Wa`], T[`${ap}.ba`].data, T[`${ap}.Wg`], T[`${ap}.bg`].data, h, 0.55);
        const dzA = W.matvec(T[`${ap}.Wy`], hA, null, T[`${ap}.by`].data);
        const bsA = col.assoc.boost_scale;
        let dzAbs = 0.0;
        for (let i = 0; i < V; i++) {
          dzA[i] *= bsA;
          zC[i] += dzA[i];
          dzAbs += Math.abs(dzA[i]);
        }
        if (recordTelemetry) {
          if (!tierZ[3]) tierZ[3] = new Float32Array(V);
          for (let i = 0; i < V; i++) tierZ[3][i] += col.weight * zC[i];
          tierDz[3] += col.weight * (dzAbs / V);
        }
      }

      for (let i = 0; i < V; i++) zTotal[i] += col.weight * zC[i];
    }

    state.totalChars += 1;
    state.lastLogits = zTotal;

    if (recordTelemetry) {
      const layerViews = [];
      for (let t = 0; t < 4; t++) {
        const zt = tierZ[t] || zTotal;
        const pt = W.softmax(zt, 1.0);
        const top3Idx = topKIndices(pt, 3);
        const top3 = top3Idx.map((i) => ({
          char: meta.itos[i],
          disp: dispChar(meta.itos[i]),
          prob: Math.round(pt[i] * 1000) / 10,
        }));
        const nArr = tierNeurons[t];
        let nMax = 0.0;
        for (let i = 0; i < nArr.length; i++) if (nArr[i] > nMax) nMax = nArr[i];
        const eArr = tierEnergies[t];
        let eMax = 0.0;
        for (let i = 0; i < eArr.length; i++) if (eArr[i] > eMax) eMax = eArr[i];
        const aArr = tierAlphas[t];

        layerViews.push({
          ...meta.layers_meta[t],
          top3,
          dz_energy: Math.round(Math.min(1.0, tierDz[t] / 3.5) * 1000) / 1000,
          alphas: Array.from(aArr, (x) => Math.round(Math.max(0, Math.min(1, x)) * 1000) / 1000),
          energies: Array.from(eArr, (x) => Math.round(Math.min(1, x / (eMax + 1e-6)) * 1000) / 1000),
          neurons: Array.from(nArr, (x) => Math.round(Math.min(1, x / (nMax + 1e-6)) * 1000) / 1000),
        });
      }

      const probs = W.softmax(zTotal, 1.0);
      const top8 = topKIndices(probs, 8).map((i) => ({
        char: meta.itos[i],
        disp: dispChar(meta.itos[i]),
        prob: Math.round(probs[i] * 1000) / 10,
      }));

      state.lastTelemetry = {
        lang: "en2",
        input_char: dispChar(ch),
        vocab_size: V,
        n_cols: meta.cols.length,
        kpi: meta.kpi,
        total_chars: state.totalChars,
        state_bytes: meta.state_bytes,
        top_candidates: top8,
        layer_views: layerViews,
      };
    }
  }

  function sampleNext(temp, topK) {
    const meta = pack.meta;
    if (!state.lastLogits) return { ch: " ", prob: 100.0 };
    const t = Math.max(Number(temp) || 0.58, 0.05);
    const k = Math.max(1, Math.min(Number(topK) || 12, meta.V));
    const probsFull = W.softmax(state.lastLogits, t);
    const topIdx = topKIndices(state.lastLogits, k);
    let sum = 0.0;
    const pk = topIdx.map((i) => {
      sum += probsFull[i];
      return probsFull[i];
    });
    let r = Math.random() * sum;
    let pick = topIdx[0];
    for (let j = 0; j < topIdx.length; j++) {
      r -= pk[j];
      if (r <= 0) {
        pick = topIdx[j];
        break;
      }
    }
    return { ch: meta.itos[pick], prob: Math.round(probsFull[pick] * 1000) / 10 };
  }

  window.STUDIO_ENGINE = {
    async init(onProgress) {
      pack = await W.loadWeightPack(
        "../weights/charlm_en2.json",
        "../weights/charlm_en2.bin",
        (recv, tot) => {
          const pct = tot > 0 ? Math.round((recv / tot) * 95) : 50;
          const mb = (recv / 1e6).toFixed(1);
          const totMb = tot > 0 ? (tot / 1e6).toFixed(1) : "?";
          onProgress(`英語 2コラム言語モデル読み込み中... (${mb} / ${totMb} MB)`, pct);
        }
      );
      resetState();
      onProgress("準備完了！", 100);
    },

    async handle(path, method, body) {
      const t0 = performance.now();
      const meta = pack.meta;

      if (path === "/api/reset") {
        let prompt = normalizeText(body.prompt || "");
        if (!prompt) prompt = meta.presets[0].text;
        resetState();
        for (let i = 0; i < prompt.length; i++) {
          stepChar(prompt[i], i === prompt.length - 1);
        }
        return {
          session_id: "local-browser",
          lang: "en2",
          prompt,
          telemetry: state.lastTelemetry,
          elapsed_ms: Math.round((performance.now() - t0) * 10) / 10,
        };
      }

      if (path === "/api/step") {
        let ch, prob;
        if (body.force_char && body.force_char.length > 0) {
          ch = normalizeText(body.force_char)[0];
          prob = 100.0;
          if (state.lastLogits && meta.stoi[ch] !== undefined) {
            const p = W.softmax(state.lastLogits, 1.0);
            prob = Math.round(p[meta.stoi[ch]] * 1000) / 10;
          }
        } else {
          const s = sampleNext(body.temp, body.top_k);
          ch = s.ch;
          prob = s.prob;
        }
        stepChar(ch, true);
        return {
          session_id: "local-browser",
          lang: "en2",
          char: ch,
          disp: dispChar(ch),
          prob,
          telemetry: state.lastTelemetry,
          elapsed_ms: Math.round((performance.now() - t0) * 10) / 10,
        };
      }

      throw new Error(`Unknown path: ${path}`);
    },
  };
})();
