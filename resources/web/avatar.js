/**
 * resources/web/avatar.js
 * ============================================================================
 * Renderer Avatar Live2D VTuber (Jian / 简) + Python-JS Bridge
 * Menggunakan PixiJS + pixi-live2d-display (Cubism 4) tanpa mode fallback 2D.
 *
 * Fungsi global yang dipanggil oleh Python (core/avatar.py):
 *   - window.setEmotion(emotion)
 *   - window.setMouthOpen(value)        // 0.0 - 1.0
 *   - window.setLipSync(value)          // 0.0 - 1.0
 *   - window.setVBridgerParam(name, val)
 *   - window.setVBridgerMouth(mouthX, tongueOut, cheekPuff)
 *   - window.resetAvatar()
 *   - window.updateSubtitle(speaker, text)
 *   - window.setStatus(statusText)
 *   - window.setMutedState(muted)
 *   - window.loadAvatarModel(modelUrl)
 */

(() => {
  "use strict";

  const VALID_EMOTIONS = new Set([
    "netral",
    "senang",
    "malu",
    "cinta",
    "sapa",
    "pikir",
    "sombong",
    "melet",
    "cemberut",
    "kesal",
    "marah",
    "suram",
    "nangis",
    "kaget",
    "mimisan",
  ]);

  const EMOTION_ALIASES = {
    berpikir: "pikir",
    sedih: "nangis",
    bahagia: "senang",
    gembira: "senang",
    terkejut: "kaget",
    bingung: "pikir",
    // Alias netral
    neutral: "netral",
    netral: "netral",
    reset: "netral",
    normal: "netral",
    // Alias 14 preset ekspresi & gesture model 简
    happy: "senang",
    blush: "malu",
    love: "cinta",
    angry: "marah",
    gloomy: "suram",
    annoyed: "kesal",
    cry: "nangis",
    nosebleed: "mimisan",
    hand_right: "sapa",
    hand_left: "pikir",
    shock: "kaget",
    smug: "sombong",
    playful: "melet",
    pout: "cemberut",
    // Alias nama `.exp3.json` model 简 (Chinese)
    星星眼: "senang",
    脸红: "malu",
    爱心眼: "cinta",
    生气: "marah",
    脸黑: "suram",
    白眼: "kesal",
    泪: "nangis",
    血: "mimisan",
    右手: "sapa",
    左手: "pikir",
  };

  // Pemetaan kunci kanonik -> kandidat nama ekspresi `.exp3.json` pada model 简.
  const EXPRESSION_NAME_CANDIDATES = {
    senang: ["senang", "星星眼", "happy"],
    malu: ["malu", "脸红", "blush"],
    cinta: ["cinta", "爱心眼", "love"],
    marah: ["marah", "生气", "angry"],
    suram: ["suram", "脸黑", "gloomy"],
    kesal: ["kesal", "白眼", "annoyed"],
    nangis: ["nangis", "泪", "cry"],
    mimisan: ["mimisan", "血", "nosebleed"],
    sapa: ["sapa", "右手", "hand_right"],
    pikir: ["pikir", "左手", "hand_left"],
    sombong: ["sombong", "smug"],
    melet: ["melet", "playful"],
    cemberut: ["cemberut", "pout"],
    kaget: ["kaget", "shock"],
    netral: ["netral", "neutral"],
  };

  // Preset parameter VBridger untuk kombinasi ekspresi model 简
  const VBRIDGER_EMOTION_PRESETS = {
    netral:   { mouthForm: 0.2,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    senang:   { mouthForm: 1.0,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    malu:     { mouthForm: 0.6,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    cinta:    { mouthForm: 0.9,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    sapa:     { mouthForm: 0.5,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    pikir:    { mouthForm: 0.1,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    sombong:  { mouthForm: 0.8,  mouthX: 0.85, tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    melet:    { mouthForm: 0.8,  mouthX: 0.3,  tongueOut: 1.0, cheekPuff: 0.0, switch21: 0.0 },
    cemberut: { mouthForm: -0.6, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 1.0, switch21: 0.0 },
    kesal:    { mouthForm: -0.5, mouthX: -0.4, tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    marah:    { mouthForm: -1.2, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    suram:    { mouthForm: -0.8, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    nangis:   { mouthForm: -1.5, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
    kaget:    { mouthForm: -0.6, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 1.0 },
    mimisan:  { mouthForm: 0.3,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, switch21: 0.0 },
  };

  const liveParamState = {
    mouthForm: 0.2,
    mouthX: 0.0,
    tongueOut: 0.0,
    cheekPuff: 0.0,
    switch21: 0.0,
  };

  // Parameter VBridger (Live2D Cubism) yang didukung
  const VBRIDGER_MOUTH_X = "ParamMouthX";
  const VBRIDGER_TONGUE_OUT = "ParamTongueOut";
  const VBRIDGER_CHEEK_PUFF = "ParamCheekPuff";
  const VBRIDGER_SWITCH_21 = "ParamSwitch21";
  const VBRIDGER_MOUTH_OPEN_Y = "ParamMouthOpenY";

  const state = {
    emotion: "netral",
    targetMouth: 0.0,
    smoothMouth: 0.0,
    muted: false,
    useLive2D: false,
    live2dApp: null,
    live2dModel: null,
    cursorX: 0.0,
    cursorY: 0.0,
    targetCursorX: 0.0,
    targetCursorY: 0.0,
  };

  // Elemen DOM
  const live2dCanvas = document.getElementById("live2d-canvas");
  const statusDotEl = document.getElementById("status-dot");
  const statusTextEl = document.getElementById("status-text");
  const emotionBadgeEl = document.getElementById("emotion-badge");
  const subtitleSpeakerEl = document.getElementById("subtitle-speaker");
  const subtitleTextEl = document.getElementById("subtitle-text");
  const subtitleBoxEl = document.getElementById("subtitle-box");
  const btnMute = document.getElementById("btn-mute");
  const muteIconEl = document.getElementById("mute-icon");
  const muteLabelEl = document.getElementById("mute-label");
  const btnStop = document.getElementById("btn-stop");
  const btnClose = document.getElementById("btn-close");

  // --------------------------------------------------------------------------
  // Helper UI
  // --------------------------------------------------------------------------

  function clamp01(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return 0.0;
    return Math.max(0.0, Math.min(1.0, n));
  }

  function clampSigned(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return 0.0;
    return Math.max(-1.0, Math.min(1.0, n));
  }

  function applyEmotionBadge(emotion) {
    if (emotionBadgeEl) {
      emotionBadgeEl.textContent = emotion;
    }
  }

  function updateStatusStyle(statusText) {
    if (!statusDotEl) return;
    const lower = String(statusText || "").toLowerCase();
    statusDotEl.className = "status-dot";
    if (state.muted || lower.includes("mute") || lower.includes("bisu")) {
      statusDotEl.classList.add("muted");
    } else if (lower.includes("dengar") || lower.includes("listen") || lower.includes("rekam")) {
      statusDotEl.classList.add("listening");
    } else if (lower.includes("pikir") || lower.includes("think") || lower.includes("muat") || lower.includes("proses")) {
      statusDotEl.classList.add("thinking");
    } else if (lower.includes("bicara") || lower.includes("speak")) {
      statusDotEl.classList.add("speaking");
    }
  }

  // --------------------------------------------------------------------------
  // Live2D Loader (PixiJS + pixi-live2d-display)
  // --------------------------------------------------------------------------

  async function tryCreateLive2DModel(url) {
    const safeUrl = encodeURI(url);
    return await window.PIXI.live2d.Live2DModel.from(safeUrl, {
      autoInteract: false,
    });
  }

  async function loadAvatarModel(modelUrl) {
    if (typeof window.PIXI === "undefined" || !window.PIXI.live2d) {
      console.error("[Live2D] PIXI.live2d tidak tersedia (cek koneksi CDN / live2dcubismcore).");
      state.useLive2D = false;
      return false;
    }

    // Normalisasi URL agar mengarah ke folder ./model/ di root HTTP resources/web/
    let resolvedUrl = String(modelUrl || "./model/jian.model3.json").trim();
    if (
      resolvedUrl.includes("avatar/model") ||
      /^[a-zA-Z]:[\\/]/.test(resolvedUrl) ||
      resolvedUrl.includes("简.model3.json")
    ) {
      resolvedUrl = "./model/jian.model3.json";
    }

    try {
      const stageEl = document.getElementById("avatar-stage");
      const w = stageEl.clientWidth || 380;
      const h = stageEl.clientHeight || 360;

      if (!state.live2dApp) {
        state.live2dApp = new window.PIXI.Application({
          view: live2dCanvas,
          width: w,
          height: h,
          backgroundAlpha: 0,
          antialias: true,
          autoDensity: true,
          resolution: window.devicePixelRatio || 1,
        });
      }

      if (state.live2dModel) {
        state.live2dApp.stage.removeChild(state.live2dModel);
        state.live2dModel.destroy();
        state.live2dModel = null;
      }

      let model = null;
      try {
        model = await tryCreateLive2DModel(resolvedUrl);
      } catch (primaryErr) {
        if (resolvedUrl !== "./model/简.model3.json") {
          model = await tryCreateLive2DModel("./model/简.model3.json");
        } else {
          throw primaryErr;
        }
      }

      // Konfigurasi zoom & posisi vertikal model (ubah angka ini sesuai selera)
      const MODEL_ZOOM = 2.5;      // 1.08 = full body | 1.9 - 2.2 = half body | 2.6 = close-up
      const MODEL_Y_RATIO = 1.23;  // Semakin besar zoom, naikkan nilai ini agar kepala tidak terpotong

      const fitModel = () => {
        const currentW = stageEl.clientWidth || 380;
        const currentH = stageEl.clientHeight || 360;
        const baseW = model.internalModel ? model.internalModel.width : model.width;
        const baseH = model.internalModel ? model.internalModel.height : model.height;
        const scale = Math.min(currentW / baseW, currentH / baseH) * MODEL_ZOOM;

        model.scale.set(scale);
        model.anchor.set(0.5, 0.5);
        model.x = currentW * 0.5;
        model.y = currentH * MODEL_Y_RATIO;
      };

      fitModel();
      window.addEventListener("resize", fitModel);

      // Injeksi parameter setiap frame sebelum physics/render agar tidak tertimpa idle motion
      if (model.internalModel && typeof model.internalModel.on === "function") {
        model.internalModel.on("beforeModelUpdate", () => {
          const core = model.internalModel.coreModel;
          if (!core) return;
          try {
            _setParam(core, VBRIDGER_MOUTH_OPEN_Y, state.smoothMouth);
            _setParam(core, "ParamMouthForm", liveParamState.mouthForm);
            _setParam(core, VBRIDGER_MOUTH_X, liveParamState.mouthX);
            _setParam(core, VBRIDGER_TONGUE_OUT, liveParamState.tongueOut);
            _setParam(core, VBRIDGER_CHEEK_PUFF, liveParamState.cheekPuff);
            _setParam(core, VBRIDGER_SWITCH_21, liveParamState.switch21);
            // Cursor eye & subtle head tracking (Tahap 7): mata + kepala mengikuti kursor.
            _setParam(core, "ParamEyeBallX", state.cursorX * 1.0);
            _setParam(core, "ParamEyeBallY", state.cursorY * 1.0);
            _setParam(core, "ParamAngleX", state.cursorX * 12.0);
            _setParam(core, "ParamAngleY", state.cursorY * 8.0);
          } catch (_) { /* jangan ganggu rendering bila parameter tak tersedia */ }
        });
      }

      state.live2dApp.stage.addChild(model);
      state.live2dModel = model;
      state.useLive2D = true;

      if (live2dCanvas) {
        live2dCanvas.style.display = "block";
      }
      console.log("[Live2D] Model berhasil dimuat:", resolvedUrl);
      return true;
    } catch (err) {
      console.error("[Live2D] Gagal memuat model:", err);
      state.useLive2D = false;
      return false;
    }
  }

  // --------------------------------------------------------------------------
  // Global JS API (dipanggil dari Python)
  // --------------------------------------------------------------------------

  async function applyLive2DExpression(model, emotion) {
    if (!model || typeof model.expression !== "function") return false;
    const candidates = EXPRESSION_NAME_CANDIDATES[emotion] || [emotion];
    for (const name of candidates) {
      try {
        const ok = await model.expression(name);
        if (ok !== false) return true;
      } catch (_) {}
    }
    return false;
  }

  window.setEmotion = async function (emotion) {
    let normalized = String(emotion || "netral").trim().toLowerCase();
    if (EMOTION_ALIASES[normalized]) {
      normalized = EMOTION_ALIASES[normalized];
    }
    const nextEmotion = VALID_EMOTIONS.has(normalized) ? normalized : "netral";
    state.emotion = nextEmotion;
    applyEmotionBadge(nextEmotion);

    // Terapkan kombinasi parameter VBridger (untuk sombong, melet, cemberut, kaget)
    const preset = VBRIDGER_EMOTION_PRESETS[nextEmotion] || VBRIDGER_EMOTION_PRESETS.netral;
    liveParamState.mouthForm = preset.mouthForm;
    liveParamState.mouthX = preset.mouthX;
    liveParamState.tongueOut = preset.tongueOut;
    liveParamState.cheekPuff = preset.cheekPuff;
    liveParamState.switch21 = preset.switch21;

    if (state.useLive2D && state.live2dModel) {
      if (nextEmotion === "netral" || nextEmotion === "sombong" || nextEmotion === "kaget") {
        const expMgr = state.live2dModel.internalModel?.motionManager?.expressionManager;
        if (expMgr && typeof expMgr.resetExpression === "function") {
          expMgr.resetExpression();
        }
      } else {
        await applyLive2DExpression(state.live2dModel, nextEmotion);
      }
    }
  };

  // --------------------------------------------------------------------------
  // Parameter VBridger (Live2D Cubism) — kontrol langsung dari Python
  // --------------------------------------------------------------------------

  function getCoreModel() {
    if (!state.useLive2D || !state.live2dModel) return null;
    const internal = state.live2dModel.internalModel;
    if (!internal) return null;
    return internal.coreModel || null;
  }

  function setVBridgerParam(name, value) {
    const key = String(name);
    const num = Number(value);
    if (!Number.isFinite(num)) return false;

    if (key === "ParamMouthForm") liveParamState.mouthForm = num;
    else if (key === VBRIDGER_MOUTH_X) liveParamState.mouthX = num;
    else if (key === VBRIDGER_TONGUE_OUT) liveParamState.tongueOut = num;
    else if (key === VBRIDGER_CHEEK_PUFF) liveParamState.cheekPuff = num;
    else if (key === VBRIDGER_SWITCH_21) liveParamState.switch21 = num;

    const core = getCoreModel();
    if (!core || typeof core.setParameterValueById !== "function") return false;
    try {
      core.setParameterValueById(key, num);
      return true;
    } catch (_) {
      return false;
    }
  }

  function setVBridgerMouth(mouthX, tongueOut, cheekPuff) {
    const mx = clampSigned(mouthX);
    const ton = clamp01(tongueOut);
    const cp = clamp01(cheekPuff);
    liveParamState.mouthX = mx;
    liveParamState.tongueOut = ton;
    liveParamState.cheekPuff = cp;
    const okX = setVBridgerParam(VBRIDGER_MOUTH_X, mx);
    const okT = setVBridgerParam(VBRIDGER_TONGUE_OUT, ton);
    const okC = setVBridgerParam(VBRIDGER_CHEEK_PUFF, cp);
    return okX || okT || okC;
  }

  window.setVBridgerParam = setVBridgerParam;
  window.setVBridgerMouth = setVBridgerMouth;

  window.setLipSync = function (value) {
    const v = clamp01(value);
    window.setMouthOpen(v);
    setVBridgerParam(VBRIDGER_MOUTH_OPEN_Y, v);
  };

  window.resetAvatar = function () {
    window.setEmotion("netral");
    window.setMouthOpen(0.0);
    setVBridgerParam(VBRIDGER_MOUTH_OPEN_Y, 0.0);
    setVBridgerParam(VBRIDGER_MOUTH_X, 0.0);
    setVBridgerParam(VBRIDGER_TONGUE_OUT, 0.0);
    setVBridgerParam(VBRIDGER_CHEEK_PUFF, 0.0);
    setVBridgerParam(VBRIDGER_SWITCH_21, 0.0);
  };

  function _setParam(core, name, value) {
  try {
    if (!core || typeof core.setParameterValueById !== "function") return;
    // Cek keberadaan parameter agar aman untuk semua model Live2D.
    if (typeof core.getParameterIndex === "function") {
      const idx = core.getParameterIndex(name);
      if (idx === -1 || idx === undefined || idx === null) return;
    }
    core.setParameterValueById(name, value);
  } catch (_) { /* parameter tidak ada di model ini: abaikan */ }
}

// ---- Cursor eye & subtle head tracking (Tahap 7) ----
window.setCursorTarget = function (x, y) {
  state.targetCursorX = clampSigned(x);
  state.targetCursorY = clampSigned(y);
};

window.setMouthOpen = function (value) {
    state.targetMouth = clamp01(value);
  };

  window.updateSubtitle = function (speaker, text) {
    if (subtitleSpeakerEl) {
      subtitleSpeakerEl.textContent = speaker ? `${speaker}:` : "";
    }
    if (subtitleTextEl) {
      subtitleTextEl.textContent = text || "";
    }
    if (subtitleBoxEl) {
      subtitleBoxEl.scrollTop = subtitleBoxEl.scrollHeight;
    }
  };

  window.setStatus = function (statusText) {
    const label = String(statusText || "Siap");
    if (statusTextEl) {
      statusTextEl.textContent = label;
    }
    updateStatusStyle(label);
  };

  window.setMutedState = function (muted) {
    state.muted = Boolean(muted);
    if (btnMute) {
      btnMute.classList.toggle("muted", state.muted);
    }
    if (muteIconEl) {
      muteIconEl.textContent = state.muted ? "🔇" : "🎙️";
    }
    if (muteLabelEl) {
      muteLabelEl.textContent = state.muted ? "Mic Muted" : "Mic Aktif";
    }
    updateStatusStyle(statusTextEl ? statusTextEl.textContent : "");
  };

  window.loadAvatarModel = loadAvatarModel;

  // --------------------------------------------------------------------------
  // Animation Loop (60 FPS Lip-Sync Smoothing)
  // --------------------------------------------------------------------------

  function tick() {
    // Interpolasi halus (lerp ~0.15/frame) untuk mata & kepala mengikuti kursor.
    state.cursorX += (state.targetCursorX - state.cursorX) * 0.15;
    state.cursorY += (state.targetCursorY - state.cursorY) * 0.15;
    if (Math.abs(state.cursorX - state.targetCursorX) < 0.0005) state.cursorX = state.targetCursorX;
    if (Math.abs(state.cursorY - state.targetCursorY) < 0.0005) state.cursorY = state.targetCursorY;

    state.smoothMouth += (state.targetMouth - state.smoothMouth) * 0.42;
    if (state.smoothMouth < 0.004 && state.targetMouth === 0) {
      state.smoothMouth = 0;
    }

    if (state.useLive2D && state.live2dModel) {
      try {
        const coreModel = state.live2dModel.internalModel && state.live2dModel.internalModel.coreModel;
        if (coreModel && typeof coreModel.setParameterValueById === "function") {
          coreModel.setParameterValueById(VBRIDGER_MOUTH_OPEN_Y, state.smoothMouth);
        }
      } catch (_) {}
    }

    requestAnimationFrame(tick);
  }

  // --------------------------------------------------------------------------
  // Event Listeners HUD & PyWebView Bridge
  // --------------------------------------------------------------------------

  if (btnMute) {
    btnMute.addEventListener("click", async () => {
      if (window.pywebview && window.pywebview.api) {
        try {
          const res = await window.pywebview.api.toggle_mute();
          if (res && typeof res.muted === "boolean") {
            window.setMutedState(res.muted);
          }
        } catch (err) {
          console.error("toggle_mute error:", err);
        }
      } else {
        window.setMutedState(!state.muted);
      }
    });
  }

  if (btnStop) {
    btnStop.addEventListener("click", async () => {
      window.setMouthOpen(0.0);
      if (window.pywebview && window.pywebview.api) {
        try {
          await window.pywebview.api.stop_speaking();
        } catch (err) {
          console.error("stop_speaking error:", err);
        }
      }
    });
  }

  if (btnClose) {
    btnClose.addEventListener("click", async () => {
      if (window.pywebview && window.pywebview.api) {
        try {
          await window.pywebview.api.close_app();
        } catch (err) {
          console.error("close_app error:", err);
        }
      } else {
        window.close();
      }
    });
  }

  let bridgeInitialized = false;

  async function initPyWebViewBridge() {
    if (bridgeInitialized) return;
    if (!window.pywebview || !window.pywebview.api) return;
    bridgeInitialized = true;

    let modelUrl = "./model/jian.model3.json";
    try {
      if (typeof window.pywebview.api.get_initial_config === "function") {
        const cfg = await window.pywebview.api.get_initial_config();
        if (cfg) {
          if (typeof cfg.muted === "boolean") {
            window.setMutedState(cfg.muted);
          }
          if (
            cfg.model_url &&
            !/^[a-zA-Z]:[\\/]/.test(cfg.model_url) &&
            !cfg.model_url.includes("avatar/model")
          ) {
            modelUrl = cfg.model_url;
          }
        }
      }
    } catch (err) {
      console.warn("get_initial_config gagal:", err);
    }

    const loaded = await loadAvatarModel(modelUrl);

    if (typeof window.pywebview.api.on_avatar_ready === "function") {
      try {
        await window.pywebview.api.on_avatar_ready({ useLive2D: loaded });
      } catch (_) {
        try {
          await window.pywebview.api.on_avatar_ready();
        } catch (err2) {
          console.error("on_avatar_ready gagal total:", err2);
        }
      }
    }
  }

  window.addEventListener("pywebviewready", initPyWebViewBridge);

  if (window.pywebview && window.pywebview.api) {
    initPyWebViewBridge();
  } else {
    const bridgePoller = setInterval(() => {
      if (window.pywebview && window.pywebview.api) {
        clearInterval(bridgePoller);
        initPyWebViewBridge();
      }
    }, 100);
    setTimeout(() => clearInterval(bridgePoller), 15000);
  }

  requestAnimationFrame(tick);
})();