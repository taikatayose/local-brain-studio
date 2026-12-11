/**
 * Drop-in fetch('/api/...') interceptor for static browser-only studios.
 * Each studio registers window.STUDIO_ENGINE = { init(onProgress), handle(path, method, body) }.
 */
(function () {
  "use strict";

  const origFetch = window.fetch.bind(window);
  let initPromise = null;
  let overlayEl = null;
  let barEl = null;
  let textEl = null;

  function showOverlay(msg, pct) {
    if (!overlayEl) {
      overlayEl = document.createElement("div");
      overlayEl.id = "lb-loading-overlay";
      overlayEl.style.cssText =
        "position:fixed;inset:0;z-index:99999;background:rgba(248,250,252,0.92);backdrop-filter:blur(8px);" +
        "display:flex;flex-direction:column;align-items:center;justify-content:center;gap:14px;" +
        "color:#0f172a;font-family:'Hiragino Kaku Gothic ProN','Yu Gothic UI',system-ui,sans-serif;";
      overlayEl.innerHTML =
        '<div style="font-size:1.05rem;font-weight:900;letter-spacing:0.02em;background:linear-gradient(90deg,#e11d48,#6366f1,#0284c7);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">Pure Local Brain — ブラウザ推論モデル読み込み中</div>' +
        '<div style="width:min(360px,82vw);height:10px;background:#e2e8f0;border-radius:999px;overflow:hidden;">' +
        '<div id="lb-load-bar" style="width:4%;height:100%;background:linear-gradient(90deg,#f43f5e,#6366f1);transition:width 0.15s;"></div>' +
        "</div>" +
        '<div id="lb-load-text" style="font-size:0.82rem;color:#475569;font-weight:700;">重みをダウンロードしています...</div>';
      document.body.appendChild(overlayEl);
      barEl = document.getElementById("lb-load-bar");
      textEl = document.getElementById("lb-load-text");
    }
    if (textEl && msg) textEl.textContent = msg;
    if (barEl && typeof pct === "number") barEl.style.width = Math.max(4, Math.min(100, pct)) + "%";
  }

  function hideOverlay() {
    if (overlayEl) {
      overlayEl.style.opacity = "0";
      overlayEl.style.transition = "opacity 0.25s";
      setTimeout(() => {
        if (overlayEl && overlayEl.parentNode) overlayEl.parentNode.removeChild(overlayEl);
        overlayEl = null;
      }, 260);
    }
  }

  function ensureInit() {
    if (!initPromise) {
      initPromise = (async () => {
        if (!window.STUDIO_ENGINE) {
          throw new Error("STUDIO_ENGINE not registered");
        }
        showOverlay("モデル重みを読み込み中...", 6);
        try {
          await window.STUDIO_ENGINE.init((msg, pct) => showOverlay(msg, pct));
        } finally {
          hideOverlay();
        }
      })();
    }
    return initPromise;
  }

  window.fetch = async function (input, init) {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    // Intercept relative or root-relative /api/... calls
    const apiIdx = url.indexOf("/api/");
    if (apiIdx !== -1 && (url.startsWith("/api/") || url.startsWith("./api/") || url.startsWith(window.location.origin))) {
      const path = url.slice(apiIdx).split("?")[0];
      const method = ((init && init.method) || "GET").toUpperCase();
      let body = {};
      if (init && init.body) {
        try {
          body = typeof init.body === "string" ? JSON.parse(init.body) : init.body;
        } catch (e) {
          body = {};
        }
      }
      try {
        await ensureInit();
        const result = await window.STUDIO_ENGINE.handle(path, method, body);
        return new Response(JSON.stringify(result), {
          status: 200,
          headers: { "Content-Type": "application/json; charset=utf-8" },
        });
      } catch (err) {
        console.error("[STUDIO_ENGINE error]", path, err);
        return new Response(JSON.stringify({ error: String(err && err.message ? err.message : err) }), {
          status: 500,
          headers: { "Content-Type": "application/json; charset=utf-8" },
        });
      }
    }
    return origFetch(input, init);
  };
})();
