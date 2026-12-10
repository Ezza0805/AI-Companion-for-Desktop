/**
 * resources/web/avatar.js
 * ============================================================================
 * Live2D VTuber Renderer (Single Persistent Stage) + Dual-Mode Studio/Overlay UI
 * Uses PixiJS + pixi-live2d-display (Cubism 4) with a single WebGL canvas
 * resized dynamically via ResizeObserver without reloading the Live2D model.
 *
 * Global functions invoked from Python (core/avatar.py):
 *   - window.setEmotion(emotion)
 *   - window.setMouthOpen(value)        // 0.0 - 1.0
 *   - window.setLipSync(value)          // 0.0 - 1.0
 *   - window.setVBridgerParam(name, val)
 *   - window.setVBridgerMouth(mouthX, tongueOut, cheekPuff)
 *   - window.resetAvatar()
 *   - window.updateSubtitle(speaker, text)
 *   - window.setStatus(statusText)
 *   - window.setMutedState(muted)
 *   - window.setCursorTarget(x, y)
 *   - window.setUiMode(mode)            // "window" | "overlay"
 *   - window.addChatEntry(role, speaker, text, jpText, emotion)
 *   - window.syncSettings(settings)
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
    neutral: "netral",
    netral: "netral",
    reset: "netral",
    normal: "netral",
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

  const STATUS_DISPLAY_MAP = {
    "siap": "Ready",
    "ready": "Ready",
    "memuat model...": "Loading model...",
    "memuat stt...": "Loading STT...",
    "mendengarkan...": "Listening...",
    "merekam suara...": "Recording...",
    "berpikir...": "Thinking...",
    "bicara...": "Speaking...",
    "berbicara...": "Speaking...",
    "mic muted": "Mic Muted",
    "menunggu ketikan...": "Text Ready",
    "error stt": "STT Error",
  };

  const liveParamState = {
    mouthForm: 0.2,
    mouthX: 0.0,
    tongueOut: 0.0,
    cheekPuff: 0.0,
    switch21: 0.0,
  };

  const VBRIDGER_MOUTH_X = "ParamMouthX";
  const VBRIDGER_TONGUE_OUT = "ParamTongueOut";
  const VBRIDGER_CHEEK_PUFF = "ParamCheekPuff";
  const VBRIDGER_SWITCH_21 = "ParamSwitch21";
  const VBRIDGER_MOUTH_OPEN_Y = "ParamMouthOpenY";

  const MODEL_ZOOM = 2.5;
  const MODEL_Y_RATIO = 1.23;

  const state = {
    uiMode: "window",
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
    isSpeakingStatus: false,
    subtitleHideTimer: null,
    stageObserver: null,
    resizeRafId: null,
  };

  // DOM Elements
  const stagePanelEl = document.getElementById("stage-panel");
  const avatarStageEl = document.getElementById("avatar-stage");
  const live2dCanvas = document.getElementById("live2d-canvas");

  const statusDotEl = document.getElementById("status-dot");
  const statusTextEl = document.getElementById("status-text");
  const emotionBadgeEl = document.getElementById("emotion-badge");
  const companionTitleEl = document.getElementById("companion-title");

  // Overlay elements
  const floatingSubtitlePillEl = document.getElementById("floating-subtitle-pill");
  const subtitleSpeakerEl = document.getElementById("subtitle-speaker");
  const subtitleTextEl = document.getElementById("subtitle-text");
  const btnOverlayMute = document.getElementById("btn-overlay-mute");
  const overlayMicOn = document.getElementById("overlay-mic-on");
  const overlayMicOff = document.getElementById("overlay-mic-off");
  const btnToWindow = document.getElementById("btn-to-window");
  const btnToOverlay = document.getElementById("btn-to-overlay");

  // Windowed settings controls
  const toggleMicEl = document.getElementById("toggle-mic");
  const micStatusHintEl = document.getElementById("mic-status-hint");
  const btnLlmHybrid = document.getElementById("btn-llm-hybrid");
  const btnLlmOllama = document.getElementById("btn-llm-ollama");
  const llmStatusHintEl = document.getElementById("llm-status-hint");
  const btnTtsActive = document.getElementById("btn-tts-active");
  const btnTtsSubtitle = document.getElementById("btn-tts-subtitle");
  const ttsStatusHintEl = document.getElementById("tts-status-hint");
  const toggleVisionEl = document.getElementById("toggle-vision");
  const visionStatusHintEl = document.getElementById("vision-status-hint");
  const sliderSpeedEl = document.getElementById("slider-speed");
  const speedValueEl = document.getElementById("speed-value");
  const btnStopWindow = document.getElementById("btn-stop-window");

  // Chat log elements
  const chatLogEl = document.getElementById("chat-log");
  const chatEmptyEl = document.getElementById("chat-empty");
  const btnClearChat = document.getElementById("btn-clear-chat");
  const chatComposerEl = document.getElementById("chat-composer");
  const chatInputEl = document.getElementById("chat-input");

  // --------------------------------------------------------------------------
  // UI Helpers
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
      emotionBadgeEl.textContent = `[${emotion}]`;
    }
  }

  function formatStatusLabel(rawStatus) {
    const raw = String(rawStatus || "Ready").trim();
    const mapped = STATUS_DISPLAY_MAP[raw.toLowerCase()];
    return mapped || raw;
  }

  function updateStatusStyle(statusText) {
    if (!statusDotEl) return;
    const lower = String(statusText || "").toLowerCase();
    statusDotEl.className = "status-dot";
    if (state.muted || lower.includes("mute") || lower.includes("bisu")) {
      statusDotEl.classList.add("muted");
      state.isSpeakingStatus = false;
    } else if (lower.includes("dengar") || lower.includes("listen") || lower.includes("rekam") || lower.includes("record")) {
      statusDotEl.classList.add("listening");
      state.isSpeakingStatus = false;
    } else if (lower.includes("pikir") || lower.includes("think") || lower.includes("muat") || lower.includes("load") || lower.includes("proses")) {
      statusDotEl.classList.add("thinking");
      state.isSpeakingStatus = false;
    } else if (lower.includes("bicara") || lower.includes("speak")) {
      statusDotEl.classList.add("speaking");
      state.isSpeakingStatus = true;
    } else {
      state.isSpeakingStatus = false;
    }
  }

  function showOverlaySubtitleTemporarily(autoHideDelayMs) {
    if (!floatingSubtitlePillEl) return;
    if (state.subtitleHideTimer) {
      clearTimeout(state.subtitleHideTimer);
      state.subtitleHideTimer = null;
    }
    const hasText = Boolean((subtitleTextEl && subtitleTextEl.textContent.trim()) || "");
    if (!hasText) {
      floatingSubtitlePillEl.classList.remove("visible");
      return;
    }
    floatingSubtitlePillEl.classList.add("visible");
    if (autoHideDelayMs > 0 && !state.isSpeakingStatus) {
      state.subtitleHideTimer = setTimeout(() => {
        if (!state.isSpeakingStatus && floatingSubtitlePillEl) {
          floatingSubtitlePillEl.classList.remove("visible");
        }
      }, autoHideDelayMs);
    }
  }

  function scheduleOverlaySubtitleFadeOut(delayMs = 3200) {
    if (!floatingSubtitlePillEl) return;
    if (state.subtitleHideTimer) {
      clearTimeout(state.subtitleHideTimer);
    }
    state.subtitleHideTimer = setTimeout(() => {
      if (!state.isSpeakingStatus && floatingSubtitlePillEl) {
        floatingSubtitlePillEl.classList.remove("visible");
      }
    }, delayMs);
  }

  // --------------------------------------------------------------------------
  // Single Live2D ResizeObserver & Model Framing (Zero Reload)
  // --------------------------------------------------------------------------

  function resizeStageAndModel() {
    if (!avatarStageEl) return;
    const currentW = Math.max(1, Math.round(avatarStageEl.clientWidth));
    const currentH = Math.max(1, Math.round(avatarStageEl.clientHeight));

    if (state.live2dApp && state.live2dApp.renderer) {
      try {
        state.live2dApp.renderer.resize(currentW, currentH);
      } catch (err) {
        console.debug("[Live2D] renderer resize warning:", err);
      }
    }

    const model = state.live2dModel;
    if (model) {
      const baseW = model.internalModel ? model.internalModel.width : model.width;
      const baseH = model.internalModel ? model.internalModel.height : model.height;
      if (baseW > 0 && baseH > 0) {
        const scale = Math.min(currentW / baseW, currentH / baseH) * MODEL_ZOOM;
        const scaledH = baseH * scale;
        model.scale.set(scale);
        model.anchor.set(0.5, 0.5);
        model.x = currentW * 0.5;
        // Keep head framing consistent across portrait overlay and studio aspect ratios
        model.y = Math.max(
          currentH - scaledH * 0.5,
          scaledH * (MODEL_Y_RATIO / MODEL_ZOOM)
        );
      }
    }
  }

  function scheduleStageResize() {
    if (state.resizeRafId !== null) {
      cancelAnimationFrame(state.resizeRafId);
    }
    state.resizeRafId = requestAnimationFrame(() => {
      state.resizeRafId = null;
      resizeStageAndModel();
    });
  }

  function attachStageResizeObserver() {
    if (state.stageObserver || !avatarStageEl) return;
    if (typeof ResizeObserver !== "undefined") {
      state.stageObserver = new ResizeObserver(() => {
        scheduleStageResize();
      });
      state.stageObserver.observe(avatarStageEl);
    }
    window.addEventListener("resize", scheduleStageResize);
  }

  // --------------------------------------------------------------------------
  // Live2D Loader (PixiJS + pixi-live2d-display) — Initialized Once
  // --------------------------------------------------------------------------

  async function tryCreateLive2DModel(url) {
    const safeUrl = encodeURI(url);
    return await window.PIXI.live2d.Live2DModel.from(safeUrl, {
      autoInteract: false,
    });
  }

  async function loadAvatarModel(modelUrl) {
    if (typeof window.PIXI === "undefined" || !window.PIXI.live2d) {
      console.error("[Live2D] PIXI.live2d is not available.");
      state.useLive2D = false;
      return false;
    }

    let resolvedUrl = String(modelUrl || "./model/jian.model3.json").trim();
    if (
      resolvedUrl.includes("avatar/model") ||
      /^[a-zA-Z]:[\\/]/.test(resolvedUrl) ||
      resolvedUrl.includes("简.model3.json")
    ) {
      resolvedUrl = "./model/jian.model3.json";
    }

    try {
      const w = Math.max(1, avatarStageEl ? avatarStageEl.clientWidth : 380);
      const h = Math.max(1, avatarStageEl ? avatarStageEl.clientHeight : 360);

      if (!state.live2dApp) {
        state.live2dApp = new window.PIXI.Application({
          view: live2dCanvas,
          width: w,
          height: h,
          transparent: true,
          backgroundAlpha: 0,
          clearBeforeRender: true,
          antialias: true,
          autoDensity: true,
          resolution: window.devicePixelRatio || 1,
        });
        if (state.live2dApp.renderer) {
          state.live2dApp.renderer.backgroundAlpha = 0;
        }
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
            // Cursor eye & subtle head tracking
            _setParam(core, "ParamEyeBallX", state.cursorX * 1.0);
            _setParam(core, "ParamEyeBallY", state.cursorY * 1.0);
            _setParam(core, "ParamAngleX", state.cursorX * 12.0);
            _setParam(core, "ParamAngleY", state.cursorY * 8.0);
          } catch (_) { /* ignore missing parameters */ }
        });
      }

      state.live2dApp.stage.addChild(model);
      state.live2dModel = model;
      state.useLive2D = true;

      if (live2dCanvas) {
        live2dCanvas.style.display = "block";
      }

      attachStageResizeObserver();
      resizeStageAndModel();
      console.log("[Live2D] Model loaded:", resolvedUrl);
      return true;
    } catch (err) {
      console.error("[Live2D] Failed to load model:", err);
      state.useLive2D = false;
      return false;
    }
  }

  // --------------------------------------------------------------------------
  // Global JS API (Invoked from Python)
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
      if (typeof core.getParameterIndex === "function") {
        const idx = core.getParameterIndex(name);
        if (idx === -1 || idx === undefined || idx === null) return;
      }
      core.setParameterValueById(name, value);
    } catch (_) { /* ignore missing parameters */ }
  }

  // Cursor eye & subtle head tracking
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
    if (floatingSubtitlePillEl) {
      floatingSubtitlePillEl.scrollTop = floatingSubtitlePillEl.scrollHeight;
    }
    showOverlaySubtitleTemporarily(state.isSpeakingStatus ? 0 : 3400);
  };

  window.setStatus = function (statusText) {
    const label = formatStatusLabel(statusText);
    if (statusTextEl) {
      statusTextEl.textContent = label;
    }
    updateStatusStyle(statusText);
    if (state.isSpeakingStatus) {
      showOverlaySubtitleTemporarily(0);
    } else if (
      floatingSubtitlePillEl &&
      floatingSubtitlePillEl.classList.contains("visible") &&
      (label === "Ready" || label === "Mic Muted")
    ) {
      scheduleOverlaySubtitleFadeOut(3200);
    }
  };

  window.setMutedState = function (muted) {
    state.muted = Boolean(muted);
    if (toggleMicEl) {
      toggleMicEl.checked = !state.muted;
    }
    if (micStatusHintEl) {
      micStatusHintEl.textContent = state.muted ? "Muted" : "Mic listening";
    }
    if (btnOverlayMute) {
      btnOverlayMute.classList.toggle("muted", state.muted);
    }
    if (overlayMicOn && overlayMicOff) {
      overlayMicOn.style.display = state.muted ? "none" : "block";
      overlayMicOff.style.display = state.muted ? "block" : "none";
    }
    updateStatusStyle(statusTextEl ? statusTextEl.textContent : "");
  };

  window.setUiMode = function (mode) {
    const normalized = String(mode || "window").trim().toLowerCase() === "overlay" ? "overlay" : "window";
    state.uiMode = normalized;

    document.body.classList.toggle("mode-window", normalized === "window");
    document.body.classList.toggle("mode-overlay", normalized === "overlay");
    if (normalized === "window") {
      document.body.classList.remove("overlay-hovered");
    } else {
      document.body.classList.add("overlay-hovered");
      setTimeout(() => {
        if (stagePanelEl && !stagePanelEl.matches(":hover")) {
          document.body.classList.remove("overlay-hovered");
        }
      }, 1800);
    }

    if (avatarStageEl) {
      avatarStageEl.classList.toggle("pywebview-drag-region", normalized === "overlay");
    }

    // Trigger immediate & post-layout ResizeObserver refit without reloading WebGL
    scheduleStageResize();
    setTimeout(scheduleStageResize, 60);
  };

  window.addChatEntry = function (role, speaker, text, jpText, emotion) {
    if (!chatLogEl) return;
    if (chatEmptyEl) {
      chatEmptyEl.style.display = "none";
    }

    const kind = role === "user" ? "user" : "assistant";
    const card = document.createElement("div");
    card.className = `chat-item ${kind}`;

    const meta = document.createElement("div");
    meta.className = "chat-meta";

    const speakerSpan = document.createElement("span");
    speakerSpan.className = `chat-speaker ${kind}`;
    speakerSpan.textContent = speaker || (kind === "user" ? "You" : "Jane");
    meta.appendChild(speakerSpan);

    if (kind === "assistant" && emotion) {
      const emoSpan = document.createElement("span");
      emoSpan.className = "chat-emotion";
      emoSpan.textContent = `[${emotion}]`;
      meta.appendChild(emoSpan);
    }

    card.appendChild(meta);

    if (kind === "assistant" && jpText && jpText.trim() && jpText.trim() !== String(text || "").trim()) {
      const jpDiv = document.createElement("div");
      jpDiv.className = "chat-jp";
      jpDiv.textContent = jpText.trim();
      card.appendChild(jpDiv);
    }

    const subDiv = document.createElement("div");
    subDiv.className = "chat-translation";
    subDiv.textContent = String(text || "").trim();
    card.appendChild(subDiv);

    chatLogEl.appendChild(card);
    chatLogEl.scrollTop = chatLogEl.scrollHeight;
  };

  window.syncSettings = function (settings) {
    if (!settings || typeof settings !== "object") return;

    if (typeof settings.character_name === "string" && settings.character_name.trim() && companionTitleEl) {
      companionTitleEl.textContent = `${settings.character_name.trim()} Companion`;
    }

    if (typeof settings.muted === "boolean") {
      window.setMutedState(settings.muted);
    }

    if (settings.text_only && toggleMicEl && micStatusHintEl) {
      micStatusHintEl.textContent = settings.muted ? "Muted (Text-Only)" : "Text-Only Mode";
    }

    const provider = String(settings.llm_provider || "hybrid").toLowerCase();
    const isOllama = provider === "ollama";
    if (btnLlmHybrid && btnLlmOllama) {
      btnLlmHybrid.classList.toggle("active", !isOllama);
      btnLlmOllama.classList.toggle("active", isOllama);
    }
    if (llmStatusHintEl) {
      llmStatusHintEl.textContent = settings.llm_label || (isOllama ? "Local Ollama" : "Hybrid Gemini");
    }

    const ttsEnabled = settings.tts_enabled !== false;
    const ttsEngine = String(settings.tts_engine || "gpt-sovits").toLowerCase();
    const engineLabel =
      ttsEngine === "voicevox" ? "VOICEVOX" : ttsEngine === "piper" ? "Piper TTS" : "GPT-SoVITS";
    if (btnTtsActive && btnTtsSubtitle) {
      btnTtsActive.textContent = engineLabel;
      btnTtsActive.dataset.tts = ttsEngine;
      btnTtsActive.classList.toggle("active", ttsEnabled);
      btnTtsSubtitle.classList.toggle("active", !ttsEnabled);
    }
    if (ttsStatusHintEl) {
      ttsStatusHintEl.textContent = ttsEnabled ? `${engineLabel} active` : "Subtitle-Only (muted audio)";
    }

    const visionOn = Boolean(settings.screen_vision);
    if (toggleVisionEl) {
      toggleVisionEl.checked = visionOn;
    }
    if (visionStatusHintEl) {
      visionStatusHintEl.textContent = visionOn ? "Enabled on demand" : "Disabled";
    }

    if (typeof settings.speech_speed === "number" && Number.isFinite(settings.speech_speed)) {
      const clamped = Math.max(0.8, Math.min(1.2, settings.speech_speed));
      if (sliderSpeedEl) {
        sliderSpeedEl.value = clamped.toFixed(2);
      }
      if (speedValueEl) {
        speedValueEl.textContent = `${clamped.toFixed(2)}x`;
      }
    }

    if (typeof settings.ui_mode === "string") {
      window.setUiMode(settings.ui_mode);
    }
  };

  window.loadAvatarModel = loadAvatarModel;

  // --------------------------------------------------------------------------
  // Animation Loop (60 FPS Lip-Sync & Cursor Smoothing)
  // --------------------------------------------------------------------------

  function tick() {
    // Smooth interpolation (lerp ~0.15/frame) for cursor eye & head tracking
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
  // DOM Event Bindings & PyWebView Bridge
  // --------------------------------------------------------------------------

  async function handleToggleMute() {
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
  }

  async function handleSwitchMode(targetMode) {
    if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.set_ui_mode === "function") {
      try {
        const res = await window.pywebview.api.set_ui_mode(targetMode);
        if (res && res.mode) {
          window.setUiMode(res.mode);
        }
      } catch (err) {
        console.error("set_ui_mode error:", err);
      }
    } else {
      window.setUiMode(targetMode);
    }
  }

  if (toggleMicEl) {
    toggleMicEl.addEventListener("change", () => {
      handleToggleMute();
    });
  }

  if (btnOverlayMute) {
    btnOverlayMute.addEventListener("mousedown", (e) => e.stopPropagation());
    btnOverlayMute.addEventListener("click", () => {
      handleToggleMute();
    });
  }

  if (btnToOverlay) {
    btnToOverlay.addEventListener("click", () => {
      handleSwitchMode("overlay");
    });
  }

  if (btnToWindow) {
    btnToWindow.addEventListener("mousedown", (e) => e.stopPropagation());
    btnToWindow.addEventListener("click", () => {
      handleSwitchMode("window");
    });
  }

  if (btnStopWindow) {
    btnStopWindow.addEventListener("click", async () => {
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

  [btnLlmHybrid, btnLlmOllama].forEach((btn) => {
    if (!btn) return;
    btn.addEventListener("click", async () => {
      const provider = btn.dataset.provider || "hybrid";
      if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.set_llm_provider === "function") {
        try {
          const updated = await window.pywebview.api.set_llm_provider(provider);
          window.syncSettings(updated);
        } catch (err) {
          console.error("set_llm_provider error:", err);
        }
      } else {
        window.syncSettings({ llm_provider: provider });
      }
    });
  });

  [btnTtsActive, btnTtsSubtitle].forEach((btn) => {
    if (!btn) return;
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.tts || "gpt-sovits";
      if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.set_tts_mode === "function") {
        try {
          const updated = await window.pywebview.api.set_tts_mode(mode);
          window.syncSettings(updated);
        } catch (err) {
          console.error("set_tts_mode error:", err);
        }
      } else {
        window.syncSettings({ tts_enabled: mode !== "subtitle-only" });
      }
    });
  });

  if (toggleVisionEl) {
    toggleVisionEl.addEventListener("change", async () => {
      const enabled = Boolean(toggleVisionEl.checked);
      if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.set_screen_vision === "function") {
        try {
          const updated = await window.pywebview.api.set_screen_vision(enabled);
          window.syncSettings(updated);
        } catch (err) {
          console.error("set_screen_vision error:", err);
        }
      } else {
        window.syncSettings({ screen_vision: enabled });
      }
    });
  }

  if (sliderSpeedEl) {
    sliderSpeedEl.addEventListener("input", () => {
      const val = Number(sliderSpeedEl.value);
      if (speedValueEl && Number.isFinite(val)) {
        speedValueEl.textContent = `${val.toFixed(2)}x`;
      }
    });
    sliderSpeedEl.addEventListener("change", async () => {
      const val = Number(sliderSpeedEl.value);
      if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.set_speech_speed === "function") {
        try {
          const updated = await window.pywebview.api.set_speech_speed(val);
          window.syncSettings(updated);
        } catch (err) {
          console.error("set_speech_speed error:", err);
        }
      }
    });
  }

  if (btnClearChat && chatLogEl) {
    btnClearChat.addEventListener("click", () => {
      const items = chatLogEl.querySelectorAll(".chat-item");
      items.forEach((el) => el.remove());
      if (chatEmptyEl) {
        chatEmptyEl.style.display = "block";
      }
    });
  }

  if (chatComposerEl && chatInputEl) {
    chatComposerEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = chatInputEl.value.trim();
      if (!text) return;
      chatInputEl.value = "";
      chatInputEl.focus();

      if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.send_chat_message === "function") {
        try {
          await window.pywebview.api.send_chat_message(text);
        } catch (err) {
          console.error("send_chat_message error:", err);
        }
      } else {
        window.addChatEntry("user", "You", text, "", "");
      }
    });
  }

  // Hover tracking for Overlay Mode micro-controls
  if (stagePanelEl) {
    stagePanelEl.addEventListener("mouseenter", () => {
      if (state.uiMode === "overlay") {
        document.body.classList.add("overlay-hovered");
      }
    });
    stagePanelEl.addEventListener("mouseleave", () => {
      document.body.classList.remove("overlay-hovered");
    });
  }
  window.addEventListener("blur", () => {
    document.body.classList.remove("overlay-hovered");
  });

  // --------------------------------------------------------------------------
  // PyWebView Bridge Bootstrap
  // --------------------------------------------------------------------------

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
          if (typeof cfg.ui_mode === "string") {
            window.setUiMode(cfg.ui_mode);
          }
          if (cfg.settings) {
            window.syncSettings(cfg.settings);
          }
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
      console.warn("get_initial_config failed:", err);
    }

    const loaded = await loadAvatarModel(modelUrl);

    if (typeof window.pywebview.api.on_avatar_ready === "function") {
      try {
        await window.pywebview.api.on_avatar_ready({ useLive2D: loaded });
      } catch (_) {
        try {
          await window.pywebview.api.on_avatar_ready();
        } catch (err2) {
          console.error("on_avatar_ready failed:", err2);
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

  attachStageResizeObserver();
  requestAnimationFrame(tick);
})();
