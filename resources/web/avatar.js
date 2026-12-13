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
 *   - window.setCharacterProfile(profile)   // Live2D + expression mode + title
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

  // Midori ships without .exp3/.motion3 files, so emotions are driven by
  // smoothly blending Cubism face parameters. ParamMouthOpenY is intentionally
  // excluded so lip-sync stays authoritative.
  const PARAMETER_BLEND_KEYS = [
    "ParamMouthForm",
    "ParamEyeLSmile",
    "ParamEyeRSmile",
    "ParamBrowLY",
    "ParamBrowRY",
    "ParamBrowLAngle",
    "ParamBrowRAngle",
    "ParamCheek",
  ];

  const DEFAULT_PARAMETER_BLEND_PRESETS = {
    netral:   { ParamMouthForm: 0.2,  ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: 0.0,  ParamBrowRY: 0.0,  ParamBrowLAngle: 0.0,  ParamBrowRAngle: 0.0,  ParamCheek: 0.0 },
    senang:   { ParamMouthForm: 0.9,  ParamEyeLSmile: 1.0, ParamEyeRSmile: 1.0, ParamBrowLY: 0.4,  ParamBrowRY: 0.4,  ParamBrowLAngle: 0.3,  ParamBrowRAngle: 0.3,  ParamCheek: 0.3 },
    malu:     { ParamMouthForm: 0.5,  ParamEyeLSmile: 0.5, ParamEyeRSmile: 0.5, ParamBrowLY: 0.2,  ParamBrowRY: 0.2,  ParamBrowLAngle: -0.2, ParamBrowRAngle: -0.2, ParamCheek: 0.8 },
    cinta:    { ParamMouthForm: 0.8,  ParamEyeLSmile: 0.8, ParamEyeRSmile: 0.8, ParamBrowLY: 0.3,  ParamBrowRY: 0.3,  ParamBrowLAngle: 0.1,  ParamBrowRAngle: 0.1,  ParamCheek: 0.7 },
    sapa:     { ParamMouthForm: 0.6,  ParamEyeLSmile: 0.4, ParamEyeRSmile: 0.4, ParamBrowLY: 0.4,  ParamBrowRY: 0.4,  ParamBrowLAngle: 0.2,  ParamBrowRAngle: 0.2,  ParamCheek: 0.2 },
    pikir:    { ParamMouthForm: 0.0,  ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: 0.1,  ParamBrowRY: -0.2, ParamBrowLAngle: -0.3, ParamBrowRAngle: 0.3,  ParamCheek: 0.0 },
    sombong:  { ParamMouthForm: 0.7,  ParamEyeLSmile: 0.3, ParamEyeRSmile: 0.6, ParamBrowLY: 0.5,  ParamBrowRY: 0.2,  ParamBrowLAngle: 0.4,  ParamBrowRAngle: -0.2, ParamCheek: 0.1 },
    melet:    { ParamMouthForm: 0.6,  ParamEyeLSmile: 0.7, ParamEyeRSmile: 0.3, ParamBrowLY: 0.2,  ParamBrowRY: 0.3,  ParamBrowLAngle: 0.2,  ParamBrowRAngle: 0.1,  ParamCheek: 0.4 },
    cemberut: { ParamMouthForm: -0.6, ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: -0.5, ParamBrowRY: -0.5, ParamBrowLAngle: -0.4, ParamBrowRAngle: -0.4, ParamCheek: 0.9 },
    kesal:    { ParamMouthForm: -0.5, ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: -0.3, ParamBrowRY: -0.3, ParamBrowLAngle: -0.5, ParamBrowRAngle: -0.5, ParamCheek: 0.1 },
    marah:    { ParamMouthForm: -1.0, ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: -0.8, ParamBrowRY: -0.8, ParamBrowLAngle: -0.7, ParamBrowRAngle: -0.7, ParamCheek: 0.3 },
    suram:    { ParamMouthForm: -0.7, ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: -0.4, ParamBrowRY: -0.4, ParamBrowLAngle: -0.2, ParamBrowRAngle: -0.2, ParamCheek: 0.0 },
    nangis:   { ParamMouthForm: -1.0, ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: -0.6, ParamBrowRY: -0.6, ParamBrowLAngle: -0.5, ParamBrowRAngle: -0.5, ParamCheek: 0.2 },
    kaget:    { ParamMouthForm: -0.3, ParamEyeLSmile: 0.0, ParamEyeRSmile: 0.0, ParamBrowLY: 0.8,  ParamBrowRY: 0.8,  ParamBrowLAngle: 0.5,  ParamBrowRAngle: 0.5,  ParamCheek: 0.0 },
    mimisan:  { ParamMouthForm: 0.3,  ParamEyeLSmile: 0.3, ParamEyeRSmile: 0.3, ParamBrowLY: 0.2,  ParamBrowRY: 0.2,  ParamBrowLAngle: 0.0,  ParamBrowRAngle: 0.0,  ParamCheek: 0.6 },
  };

  const DEFAULT_MODEL_URL = "./models/Jane-Doe/jian.model3.json";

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

  // Framing default; nilai per karakter berasal dari config/character_profiles.json
  // (lihat `framing.scale_multiplier`, `offset_x`, `offset_y`, `fit_mode`).
  const DEFAULT_FRAMING = {
    scale_multiplier: 1.0,
    offset_x: 0.0,
    offset_y: 0.0,
    anchor_x: 0.5,
    anchor_y: 0.5,
    fit_mode: "contain",
  };
  // Sisa ruang di tepi stage agar model tidak menyentuh/terpotong border.
  const FRAMING_PADDING = 0.94;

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
    activeCharacter: "",
    expressionMode: "model_expressions",
    expressionMap: {},
    framing: { ...DEFAULT_FRAMING },
    modelBounds: null,
    parameterBlendPresets: DEFAULT_PARAMETER_BLEND_PRESETS,
    paramCurrent: { ...DEFAULT_PARAMETER_BLEND_PRESETS.netral },
    paramTarget: { ...DEFAULT_PARAMETER_BLEND_PRESETS.netral },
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

  // Character selector
  const characterStatusHintEl = document.getElementById("character-status-hint");
  const characterButtons = Array.from(document.querySelectorAll("[data-character]"));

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

  function normalizeFraming(rawFraming) {
    const source = rawFraming && typeof rawFraming === "object" ? rawFraming : {};
    const num = (value, fallback) => {
      const n = Number(value);
      return Number.isFinite(n) ? n : fallback;
    };
    let fitMode = String(source.fit_mode || "contain").toLowerCase();
    if (!["contain", "height", "width"].includes(fitMode)) fitMode = "contain";
    const clamp01 = (value, fallback) => {
      const n = num(value, fallback);
      return Math.min(1, Math.max(0, n));
    };
    return {
      scale_multiplier: Math.max(0.05, num(source.scale_multiplier, 1.0)),
      offset_x: num(source.offset_x, 0.0),
      offset_y: num(source.offset_y, 0.0),
      anchor_x: clamp01(source.anchor_x, 0.5),
      anchor_y: clamp01(source.anchor_y, 0.5),
      fit_mode: fitMode,
    };
  }

  function mergeParameterBlendPresets(rawPresets) {
    const merged = {};
    const source = rawPresets && typeof rawPresets === "object" ? rawPresets : {};
    for (const emotion of Object.keys(DEFAULT_PARAMETER_BLEND_PRESETS)) {
      const base = DEFAULT_PARAMETER_BLEND_PRESETS[emotion];
      const override = source[emotion] && typeof source[emotion] === "object" ? source[emotion] : {};
      merged[emotion] = { ...base, ...override };
    }
    return merged;
  }

  function applyParameterBlendTargets(emotion, immediate = false) {
    const preset =
      state.parameterBlendPresets[emotion] ||
      state.parameterBlendPresets.netral ||
      DEFAULT_PARAMETER_BLEND_PRESETS.netral;
    for (const key of PARAMETER_BLEND_KEYS) {
      const value = clampSigned(preset[key]);
      state.paramTarget[key] = value;
      if (immediate) state.paramCurrent[key] = value;
    }
  }

  function stepParameterBlend(alpha = 0.16) {
    for (const key of PARAMETER_BLEND_KEYS) {
      const target = Number.isFinite(state.paramTarget[key]) ? state.paramTarget[key] : 0.0;
      const current = Number.isFinite(state.paramCurrent[key]) ? state.paramCurrent[key] : 0.0;
      state.paramCurrent[key] = current + (target - current) * alpha;
    }
  }

  function applyParameterBlendToCore(core) {
    if (!core) return;
    for (const key of PARAMETER_BLEND_KEYS) {
      _setParam(core, key, state.paramCurrent[key]);
    }
  }

  function updateCharacterControls() {
    for (const btn of characterButtons) {
      const id = String(btn.dataset.character || "").toLowerCase();
      btn.classList.toggle("active", id === state.activeCharacter);
    }
  }

  function applyCharacterProfileState(profile) {
    if (!profile || typeof profile !== "object") return DEFAULT_MODEL_URL;
    state.activeCharacter = String(profile.id || "").toLowerCase();
    state.expressionMode =
      String(profile.expression_mode || "").toLowerCase() === "parameter_blend"
        ? "parameter_blend"
        : "model_expressions";
    state.expressionMap =
      profile.expressions && typeof profile.expressions === "object"
        ? { ...profile.expressions }
        : {};
    state.framing = normalizeFraming(profile.framing || profile.model_framing);
    state.parameterBlendPresets = mergeParameterBlendPresets(profile.parameter_blend);

    const name = String(profile.character_name || profile.display_name || "").trim();
    if (name && companionTitleEl) {
      companionTitleEl.textContent = `${name} Companion`;
    }
    if (characterStatusHintEl) {
      const modeLabel =
        state.expressionMode === "parameter_blend" ? "Parameter Blend" : "Model Expressions";
      characterStatusHintEl.textContent = `${
        profile.display_name || name || "Character"
      } · ${modeLabel}`;
    }
    updateCharacterControls();
    applyParameterBlendTargets(state.emotion, true);
    if (state.live2dModel) scheduleStageResize();
    return String(profile.model_url || profile.model_server_url || DEFAULT_MODEL_URL);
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

  function transformBoundsToLocal(bounds, internal) {
    const lt = internal && internal.localTransform;
    if (
      !lt ||
      (lt.a === 1 && lt.b === 0 && lt.c === 0 && lt.d === 1 && !lt.tx && !lt.ty)
    ) {
      return bounds;
    }
    const xs = [];
    const ys = [];
    const corners = [
      [bounds.x, bounds.y],
      [bounds.x + bounds.width, bounds.y],
      [bounds.x, bounds.y + bounds.height],
      [bounds.x + bounds.width, bounds.y + bounds.height],
    ];
    for (const [x, y] of corners) {
      xs.push(lt.a * x + lt.c * y + lt.tx);
      ys.push(lt.b * x + lt.d * y + lt.ty);
    }
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
  }

  function computeModelLocalBounds(model) {
    const internal = model && model.internalModel;
    if (!internal) return null;

    const core = internal.coreModel;
    const drawableCount =
      core && typeof core.getDrawableCount === "function"
        ? core.getDrawableCount()
        : 0;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (let i = 0; i < drawableCount; i += 1) {
      // Lewati drawable transparan/tersembunyi: beberapa model menaruh bagian
      // tak terlihat jauh di samping kanvas sehingga bisa menggeser framing.
      try {
        const opacity = Number(core.getDrawableOpacity(i));
        if (Number.isFinite(opacity) && opacity <= 0.001) continue;
      } catch (_) { /* abaikan model tanpa API opacity */ }
      let vertices = null;
      try {
        vertices = internal.getDrawableVertices(i);
      } catch (_) {
        vertices = null;
      }
      if (!vertices || vertices.length < 2) continue;
      for (let j = 0; j < vertices.length; j += 2) {
        const vx = Number(vertices[j]);
        const vy = Number(vertices[j + 1]);
        if (!Number.isFinite(vx) || !Number.isFinite(vy)) continue;
        if (vx < minX) minX = vx;
        if (vx > maxX) maxX = vx;
        if (vy < minY) minY = vy;
        if (vy > maxY) maxY = vy;
      }
    }

    if (!(maxX > minX) || !(maxY > minY)) {
      // Fallback: bounding box kanvas model.
      const w = Number(internal.width) || Number(model.width) || 0;
      const h = Number(internal.height) || Number(model.height) || 0;
      if (!(w > 0) || !(h > 0)) return null;
      return { x: 0, y: 0, width: w, height: h };
    }

    return transformBoundsToLocal(
      { x: minX, y: minY, width: maxX - minX, height: maxY - minY },
      internal
    );
  }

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
    if (!model) return;

    // Bounds dihitung SEKALI per model (setelah core update saat load) lalu
    // di-cache. Menghitung ulang dari vertices setiap resize membuat framing
    // berosilasi mengikuti animasi/physics (mis. ribbon Jane Doe), sehingga
    // scale/posisi berubah-ubah dan bagian model bisa terpotong.
    if (!state.modelBounds) {
      state.modelBounds = computeModelLocalBounds(model);
    }
    const bounds = state.modelBounds;
    if (!bounds || !(bounds.width > 0) || !(bounds.height > 0)) return;

    const internal = model.internalModel;
    const canvasW =
      Number(internal && internal.width) || Number(model.width) || bounds.width;
    const canvasH =
      Number(internal && internal.height) || Number(model.height) || bounds.height;

    const framing = state.framing || DEFAULT_FRAMING;
    let fitScale;
    if (framing.fit_mode === "height") {
      fitScale = currentH / bounds.height;
    } else if (framing.fit_mode === "width") {
      fitScale = currentW / bounds.width;
    } else {
      fitScale = Math.min(currentW / bounds.width, currentH / bounds.height);
    }

    const scale = fitScale * FRAMING_PADDING * framing.scale_multiplier;
    if (!Number.isFinite(scale) || scale <= 0) return;

    model.scale.set(scale);
    model.anchor.set(0.5, 0.5);

    // Tempatkan bounding box asli model pada stage memakai anchor per profil
    // (0 = tepi atas/kiri, 0.5 = tengah, 1 = tepi bawah/kanan), lalu geser
    // sebesar offset_x/offset_y (fraksi ukuran stage). Tidak ada rasio Y
    // hardcoded, sehingga model apa pun tidak lagi terpotong/terlalu zoom.
    const pivotX = canvasW * 0.5;
    const pivotY = canvasH * 0.5;
    const boundsCenterX = bounds.x + bounds.width * 0.5;
    const boundsCenterY = bounds.y + bounds.height * 0.5;
    const scaledW = bounds.width * scale;
    const scaledH = bounds.height * scale;
    const originX =
      (currentW - scaledW) * framing.anchor_x + currentW * framing.offset_x;
    const originY =
      (currentH - scaledH) * framing.anchor_y + currentH * framing.offset_y;
    const targetX = originX + scaledW * 0.5;
    const targetY = originY + scaledH * 0.5;

    model.x = targetX - (boundsCenterX - pivotX) * scale;
    model.y = targetY - (boundsCenterY - pivotY) * scale;
    model.visible = true;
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

    let resolvedUrl = String(modelUrl || DEFAULT_MODEL_URL).trim();
    if (
      resolvedUrl.includes("avatar/model") ||
      /^[a-zA-Z]:[\\/]/.test(resolvedUrl)
    ) {
      resolvedUrl = DEFAULT_MODEL_URL;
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
        state.modelBounds = null;
      }

      let model = null;
      model = await tryCreateLive2DModel(resolvedUrl);

      if (model.internalModel && typeof model.internalModel.on === "function") {
        model.internalModel.on("beforeModelUpdate", () => {
          const core = model.internalModel.coreModel;
          if (!core) return;
          try {
            _setParam(core, VBRIDGER_MOUTH_OPEN_Y, state.smoothMouth);
            if (state.expressionMode === "parameter_blend") {
              applyParameterBlendToCore(core);
            } else {
              _setParam(core, "ParamMouthForm", liveParamState.mouthForm);
            }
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
      state.modelBounds = null;
      state.useLive2D = true;

      // Paksa core model update SEKALI agar vertex mesh terisi pose awal
      // (Live2DModel.update hanya mengakumulasi waktu; update sesungguhnya
      // terjadi di internalModel.update saat render). Bounding box lalu
      // di-cache di state.modelBounds dan dipakai stabil untuk semua resize
      // maupun pergantian karakter.
      try {
        if (model.internalModel && typeof model.internalModel.update === "function") {
          model.internalModel.update(16, performance.now());
        }
        model.update(16);
        if (state.live2dApp && typeof state.live2dApp.render === "function") {
          state.live2dApp.render();
        }
      } catch (err) {
        console.debug("[Live2D] initial update warning:", err);
      }
      state.modelBounds = computeModelLocalBounds(model);

      if (live2dCanvas) {
        live2dCanvas.style.display = "block";
      }

      attachStageResizeObserver();
      resizeStageAndModel();
      setTimeout(scheduleStageResize, 1200);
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
    const candidates = [];
    const mapped = state.expressionMap ? state.expressionMap[emotion] : "";
    if (typeof mapped === "string" && mapped.trim()) {
      candidates.push(mapped.trim());
    }
    for (const name of EXPRESSION_NAME_CANDIDATES[emotion] || [emotion]) {
      if (!candidates.includes(name)) candidates.push(name);
    }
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
      if (state.expressionMode === "parameter_blend") {
        applyParameterBlendTargets(nextEmotion);
        const expMgr = state.live2dModel.internalModel?.motionManager?.expressionManager;
        if (expMgr && typeof expMgr.resetExpression === "function") {
          expMgr.resetExpression();
        }
      } else if (nextEmotion === "netral" || nextEmotion === "sombong" || nextEmotion === "kaget") {
        const expMgr = state.live2dModel.internalModel?.motionManager?.expressionManager;
        if (expMgr && typeof expMgr.resetExpression === "function") {
          expMgr.resetExpression();
        }
      } else {
        await applyLive2DExpression(state.live2dModel, nextEmotion);
      }
    } else if (state.expressionMode === "parameter_blend") {
      applyParameterBlendTargets(nextEmotion);
    }
  };

  window.setCharacterProfile = async function (profile) {
    if (!profile || typeof profile !== "object") return false;
    const modelUrl = applyCharacterProfileState(profile);
    if (!modelUrl) return false;
    return await loadAvatarModel(modelUrl);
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

    if (typeof settings.active_character === "string" && settings.active_character.trim()) {
      state.activeCharacter = settings.active_character.trim().toLowerCase();
    }
    if (typeof settings.expression_mode === "string" && settings.expression_mode.trim()) {
      state.expressionMode =
        settings.expression_mode.trim().toLowerCase() === "parameter_blend"
          ? "parameter_blend"
          : "model_expressions";
    }
    updateCharacterControls();
    if (characterStatusHintEl && (settings.active_character_name || settings.expression_mode)) {
      const modeLabel =
        state.expressionMode === "parameter_blend" ? "Parameter Blend" : "Model Expressions";
      const display = settings.active_character_name || settings.character_name || "Character";
      characterStatusHintEl.textContent = `${display} · ${modeLabel}`;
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

    if (state.expressionMode === "parameter_blend") {
      stepParameterBlend(0.16);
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

  characterButtons.forEach((btn) => {
    btn.addEventListener("click", async () => {
      const characterId = btn.dataset.character || "";
      if (!characterId) return;
      if (
        window.pywebview &&
        window.pywebview.api &&
        typeof window.pywebview.api.set_character === "function"
      ) {
        try {
          const result = await window.pywebview.api.set_character(characterId);
          if (result && result.character) {
            // Backend already pushed window.setCharacterProfile(...) to swap the
            // Live2D model; only mirror UI state here to avoid a double load.
            applyCharacterProfileState(result.character);
          }
          if (result && result.settings) {
            window.syncSettings(result.settings);
          }
        } catch (err) {
          console.error("set_character error:", err);
        }
      } else {
        window.syncSettings({ active_character: characterId });
      }
    });
  });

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

    let modelUrl = DEFAULT_MODEL_URL;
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
          if (cfg.character && typeof cfg.character === "object") {
            modelUrl = applyCharacterProfileState(cfg.character);
          } else if (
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
