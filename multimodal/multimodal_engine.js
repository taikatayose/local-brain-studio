/**
 * Pure Local Brain — Bidirectional Vision <-> Audio Association Studio (100% browser JS).
 * Faithfully ports MultimodalLocalBrainStudio (M_ASSOC=32 spontaneous Hebbian association cortex).
 */
(function () {
  "use strict";

  const W = window.LBWeights;
  const VA = window.LBVisionAudio;
  const M_ASSOC = 32;
  const SR = 16000;

  let visPack = null;
  let audPack = null;
  let sess = null;

  function randn() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function normalizeRows(mat, rows, cols) {
    for (let r = 0; r < rows; r++) {
      const base = r * cols;
      let sq = 0;
      for (let c = 0; c < cols; c++) sq += mat[base + c] * mat[base + c];
      const inv = 1.0 / (Math.sqrt(sq) + 1e-12);
      for (let c = 0; c < cols; c++) mat[base + c] *= inv;
    }
  }

  function createSession() {
    const W_vis = new Float32Array(M_ASSOC * 768);
    const W_aud = new Float32Array(M_ASSOC * 768);
    for (let i = 0; i < W_vis.length; i++) {
      W_vis[i] = randn();
      W_aud[i] = randn();
    }
    normalizeRows(W_vis, M_ASSOC, 768);
    normalizeRows(W_aud, M_ASSOC, 768);
    return {
      W_vis,
      W_aud,
      age: new Float32Array(M_ASSOC),
      last_z: new Float32Array(M_ASSOC),
      memories: [],
    };
  }

  function matvecDense(mat, rows, cols, x) {
    const out = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let s = 0;
      const base = r * cols;
      for (let c = 0; c < cols; c++) s += mat[base + c] * x[c];
      out[r] = s;
    }
    return out;
  }

  function fireAssoc(raw) {
    let mean = 0;
    for (let i = 0; i < M_ASSOC; i++) mean += raw[i];
    mean /= M_ASSOC;
    let varSum = 0;
    for (let i = 0; i < M_ASSOC; i++) {
      const d = raw[i] - mean;
      varSum += d * d;
    }
    // PyTorch std() uses Bessel correction (N - 1)
    const std = Math.sqrt(varSum / (M_ASSOC - 1));
    const thr = mean + 0.80 * std;
    const out = new Float32Array(M_ASSOC);
    let mx = 0;
    for (let i = 0; i < M_ASSOC; i++) {
      const v = raw[i] - thr;
      out[i] = v > 0 ? v : 0;
      if (out[i] > mx) mx = out[i];
    }
    const inv = 1.0 / (mx + 1e-6);
    for (let i = 0; i < M_ASSOC; i++) out[i] *= inv;
    return out;
  }

  function decodeAudioPayload(body) {
    if (body && body.pcm16_b64) {
      return VA.decodeBase64Pcm16(body.pcm16_b64);
    }
    const demoK = parseInt(body && body.demo_kind != null ? body.demo_kind : 0, 10);
    return VA.synthDemoSound(demoK, SR);
  }

  function getState() {
    const pool = [];
    for (let j = 0; j < M_ASSOC; j++) {
      pool.push({
        id: j,
        age: Math.round(sess.age[j] * 100) / 100,
        z: Math.round(sess.last_z[j] * 1000) / 1000,
      });
    }
    const engrams = sess.memories.map((m) => ({
      id: m.id,
      name: m.name,
      img: m.img,
      spec: m.spec,
      wav: m.wav,
      active_n: m.active_n,
    }));
    return { pool, engrams };
  }

  function matchByAssocZ(zQuery) {
    const nrm = W.l2norm(zQuery) + 1e-12;
    const zQn = new Float32Array(M_ASSOC);
    for (let i = 0; i < M_ASSOC; i++) zQn[i] = zQuery[i] / nrm;

    let bestM = null;
    let bestS = -1e9;
    const rows = [];
    for (const m of sess.memories) {
      let s = 0;
      for (let i = 0; i < M_ASSOC; i++) s += m.z_vec[i] * zQn[i];
      if (s > bestS) {
        bestS = s;
        bestM = m;
      }
      rows.push({
        id: m.id,
        name: m.name,
        score: Math.round(Math.max(0, s) * 1000) / 10,
      });
    }
    rows.sort((a, b) => b.score - a.score);
    return { bestM, rows };
  }

  window.STUDIO_ENGINE = {
    async init(onProgress) {
      visPack = await W.loadWeightPack(
        "../weights/vision_v1_lb.json",
        "../weights/vision_v1_lb.bin",
        (r, t) => {
          const pct = t > 0 ? Math.round((r / t) * 78) : 40;
          onProgress(`視覚野モデル読み込み中... (${(r / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(1)} MB)`, pct);
        }
      );
      audPack = await W.loadWeightPack(
        "../weights/auditory.json",
        "../weights/auditory.bin",
        (r, t) => {
          const pct = 78 + (t > 0 ? Math.round((r / t) * 20) : 15);
          onProgress(`聴覚野モデル読み込み中... (${(r / 1e6).toFixed(1)} / ${(t / 1e6).toFixed(1)} MB)`, pct);
        }
      );
      sess = createSession();
      onProgress("準備完了！", 100);
    },

    async handle(path, method, body) {
      if (path === "/api/state") {
        return getState();
      }
      if (path === "/api/reset") {
        sess = createSession();
        return getState();
      }
      if (path === "/api/experience_pair") {
        const imgDataUrl = body.img_data_url || body.image;
        const x3 = await VA.dataUrlTo3chCentered(imgDataUrl);
        const hVis = VA.extractVisNorm(x3, visPack);

        const wav = decodeAudioPayload(body);
        const { hAud, visSpec } = VA.extractAuditory(wav, audPack);
        const specB64 = VA.specToDataUrl(visSpec);
        const wavB64 = VA.pcmToWavDataUrl(wav, SR);

        const dotV = matvecDense(sess.W_vis, M_ASSOC, 768, hVis);
        const dotA = matvecDense(sess.W_aud, M_ASSOC, 768, hAud);
        const raw = new Float32Array(M_ASSOC);
        for (let j = 0; j < M_ASSOC; j++) {
          const exc = 0.68 * Math.exp(-2.5 * sess.age[j]);
          raw[j] = 0.5 * (dotV[j] + dotA[j]) + exc;
        }
        const z = fireAssoc(raw);

        for (let j = 0; j < M_ASSOC; j++) {
          const lr = (0.90 / (1.0 + 3.0 * sess.age[j])) * z[j];
          if (lr > 0) {
            const base = j * 768;
            for (let c = 0; c < 768; c++) {
              sess.W_vis[base + c] += lr * (hVis[c] - sess.W_vis[base + c]);
              sess.W_aud[base + c] += lr * (hAud[c] - sess.W_aud[base + c]);
            }
          }
          sess.age[j] += z[j];
        }
        normalizeRows(sess.W_vis, M_ASSOC, 768);
        normalizeRows(sess.W_aud, M_ASSOC, 768);

        const dotV2 = matvecDense(sess.W_vis, M_ASSOC, 768, hVis);
        const dotA2 = matvecDense(sess.W_aud, M_ASSOC, 768, hAud);
        const raw2 = new Float32Array(M_ASSOC);
        for (let j = 0; j < M_ASSOC; j++) raw2[j] = 0.5 * (dotV2[j] + dotA2[j]);
        const zPost = fireAssoc(raw2);
        sess.last_z = zPost;

        const nrm = W.l2norm(zPost) + 1e-12;
        const zNorm = new Float32Array(M_ASSOC);
        let activeN = 0;
        for (let j = 0; j < M_ASSOC; j++) {
          zNorm[j] = zPost[j] / nrm;
          if (zPost[j] > 0.12) activeN++;
        }

        const mid = sess.memories.length + 1;
        sess.memories.push({
          id: mid,
          name: `体験${mid}`,
          z_vec: zNorm,
          img: imgDataUrl,
          spec: specB64,
          wav: wavB64,
          active_n: activeN,
        });

        const st = getState();
        st.active_n = activeN;
        st.engram_name = `体験${mid}`;
        st.last_img = imgDataUrl;
        st.last_spec = specB64;
        return st;
      }

      if (path === "/api/recall_audio") {
        const wav = decodeAudioPayload(body);
        const { hAud, visSpec } = VA.extractAuditory(wav, audPack);
        const specB64 = VA.specToDataUrl(visSpec);
        if (sess.memories.length === 0) {
          return { empty: true, input_spec: specB64 };
        }
        const zA = fireAssoc(matvecDense(sess.W_aud, M_ASSOC, 768, hAud));
        sess.last_z = zA;
        const { bestM, rows } = matchByAssocZ(zA);
        const pool = [];
        let activeN = 0;
        for (let j = 0; j < M_ASSOC; j++) {
          if (zA[j] > 0.12) activeN++;
          pool.push({ id: j, age: Math.round(sess.age[j] * 100) / 100, z: Math.round(zA[j] * 1000) / 1000 });
        }
        return {
          empty: false,
          direction: "a2v",
          pred_id: bestM.id,
          pred_name: bestM.name,
          pool,
          active_n: activeN,
          input_spec: specB64,
          recalled_img: bestM.img,
          recalled_wav: bestM.wav,
          rows,
        };
      }

      if (path === "/api/recall_vision") {
        const imgDataUrl = body.img_data_url || body.image;
        const x3 = await VA.dataUrlTo3chCentered(imgDataUrl);
        const hVis = VA.extractVisNorm(x3, visPack);
        if (sess.memories.length === 0) {
          return { empty: true, input_img: imgDataUrl };
        }
        const zV = fireAssoc(matvecDense(sess.W_vis, M_ASSOC, 768, hVis));
        sess.last_z = zV;
        const { bestM, rows } = matchByAssocZ(zV);
        const pool = [];
        let activeN = 0;
        for (let j = 0; j < M_ASSOC; j++) {
          if (zV[j] > 0.12) activeN++;
          pool.push({ id: j, age: Math.round(sess.age[j] * 100) / 100, z: Math.round(zV[j] * 1000) / 1000 });
        }
        return {
          empty: false,
          direction: "v2a",
          pred_id: bestM.id,
          pred_name: bestM.name,
          pool,
          active_n: activeN,
          input_img: imgDataUrl,
          recalled_spec: bestM.spec,
          recalled_wav: bestM.wav,
          recalled_img: bestM.img,
          rows,
        };
      }

      throw new Error(`Unknown path: ${path}`);
    },
  };
})();
