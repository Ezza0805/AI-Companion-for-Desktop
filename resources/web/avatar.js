/**
 * resources/web/avatar.js
 * ============================================================================
 * Renderer Avatar 2D VTuber (Jian) + Python-JS Bridge
 * - Mode Utama   : PixiJS + pixi-live2d-display (jika model .model3.json ada)
 * - Mode Fallback: Avatar 2D animasi Canvas bawaan dengan 15 ekspresi Jian
 *                  (mata berkedip, pose tangan sapa/pikir, melet, nangis,
 *                   cinta, mimisan, suram, blush, dan lip-sync mulus 60 FPS)
 *
 * Fungsi global yang dipanggil oleh Python (core/avatar.py):
 *   - window.setEmotion(emotion)
 *   - window.setMouthOpen(value)        // 0.0 - 1.0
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
  // Live2D `model.expression(name)` membutuhkan `Name` yang cocok; kita coba
  // beberapa kandidat (kunci kanonik, nama file Chinese, preset English).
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

  // Parameter VBridger (Live2D Cubism) yang didukung.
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
    blinkProgress: 0.0,
    isBlinking: false,
    nextBlinkAt: performance.now() + 2600,
    emotionPulse: 0.0,
  };

  // Elemen DOM
  const live2dCanvas = document.getElementById("live2d-canvas");
  const fallbackCanvas = document.getElementById("fallback-canvas");
  const ctx = fallbackCanvas.getContext("2d");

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

  function activateFallbackMode() {
    state.useLive2D = false;
    if (live2dCanvas) live2dCanvas.style.display = "none";
    if (fallbackCanvas) fallbackCanvas.style.display = "block";
  }

  async function loadAvatarModel(modelUrl) {
    if (!modelUrl || typeof window.PIXI === "undefined" || !window.PIXI.live2d) {
      activateFallbackMode();
      return false;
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

      const model = await window.PIXI.live2d.Live2DModel.from(modelUrl, {
        autoInteract: false,
      });

      const scale = Math.min(w / model.width, h / model.height) * 0.92;
      model.scale.set(scale);
      model.anchor.set(0.5, 0.5);
      model.x = w * 0.5;
      model.y = h * 0.52;

      state.live2dApp.stage.addChild(model);
      state.live2dModel = model;
      state.useLive2D = true;

      live2dCanvas.style.display = "block";
      fallbackCanvas.style.display = "none";
      return true;
    } catch (err) {
      console.warn("Live2D load gagal, kembali ke avatar fallback:", err);
      activateFallbackMode();
      return false;
    }
  }

  // --------------------------------------------------------------------------
  // Global JS API (dipanggil dari Python)
  // --------------------------------------------------------------------------

  window.setEmotion = async function (emotion) {
    let normalized = String(emotion || "netral").trim().toLowerCase();
    if (EMOTION_ALIASES[normalized]) {
      normalized = EMOTION_ALIASES[normalized];
    }
    const nextEmotion = VALID_EMOTIONS.has(normalized) ? normalized : "netral";
    if (state.emotion !== nextEmotion) {
      state.emotion = nextEmotion;
      state.emotionPulse = 1.0;
    }
    applyEmotionBadge(nextEmotion);

    if (state.useLive2D && state.live2dModel) {
      await applyLive2DExpression(state.live2dModel, nextEmotion);
    }
  };

  // Terapkan ekspresi `.exp3.json` pada model Live2D `简`, mencoba beberapa
  // kandidat nama. `model.expression()` mengembalikan Promise<boolean>; kita
  // `await` dan lanjut ke kandidat berikutnya bila tidak cocok.
  // Error dibungkam karena tidak semua model punya ekspresi itu.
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
    const core = getCoreModel();
    if (!core || typeof core.setParameterValueById !== "function") return false;
    const num = Number(value);
    if (!Number.isFinite(num)) return false;
    try {
      core.setParameterValueById(String(name), num);
      return true;
    } catch (_) {
      return false;
    }
  }

  function setVBridgerMouth(mouthX, tongueOut, cheekPuff) {
    const mx = clamp01(mouthX);
    const ton = clamp01(tongueOut);
    const cp = clamp01(cheekPuff);
    const okX = setVBridgerParam(VBRIDGER_MOUTH_X, mx);
    const okT = setVBridgerParam(VBRIDGER_TONGUE_OUT, ton);
    const okC = setVBridgerParam(VBRIDGER_CHEEK_PUFF, cp);
    return okX || okT || okC;
  }

  window.setVBridgerParam = setVBridgerParam;
  window.setVBridgerMouth = setVBridgerMouth;

  // Alias lip-sync eksplisit (setara dengan setMouthOpen -> ParamMouthOpenY).
  window.setLipSync = function (value) {
    window.setMouthOpen(clamp01(value));
    setVBridgerParam(VBRIDGER_MOUTH_OPEN_Y, clamp01(value));
  };

  // Reset penuh ke kondisi netral.
  window.resetAvatar = function () {
    window.setEmotion("netral");
    window.setMouthOpen(0.0);
    setVBridgerParam(VBRIDGER_MOUTH_OPEN_Y, 0.0);
    setVBridgerParam(VBRIDGER_MOUTH_X, 0.0);
    setVBridgerParam(VBRIDGER_TONGUE_OUT, 0.0);
    setVBridgerParam(VBRIDGER_CHEEK_PUFF, 0.0);
    setVBridgerParam(VBRIDGER_SWITCH_21, 0.0);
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
  // Fallback Avatar 2D Anime Canvas Renderer (60 FPS, 15 Ekspresi Jian)
  // --------------------------------------------------------------------------

  function resizeFallbackCanvas() {
    const parent = fallbackCanvas.parentElement;
    if (!parent) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(200, parent.clientWidth);
    const h = Math.max(200, parent.clientHeight);
    if (fallbackCanvas.width !== Math.round(w * dpr) || fallbackCanvas.height !== Math.round(h * dpr)) {
      fallbackCanvas.width = Math.round(w * dpr);
      fallbackCanvas.height = Math.round(h * dpr);
    }
  }

  function updateBlink(now) {
    if (!state.isBlinking && now >= state.nextBlinkAt) {
      state.isBlinking = true;
      state.blinkStart = now;
    }
    if (state.isBlinking) {
      const elapsed = now - state.blinkStart;
      const dur = 160;
      if (elapsed >= dur) {
        state.isBlinking = false;
        state.blinkProgress = 0.0;
        state.nextBlinkAt = now + 2200 + Math.random() * 2400;
      } else {
        state.blinkProgress = Math.sin((elapsed / dur) * Math.PI);
      }
    }
  }

  function drawFallbackAvatar(now) {
    resizeFallbackCanvas();

    const dpr = window.devicePixelRatio || 1;
    const w = fallbackCanvas.width / dpr;
    const h = fallbackCanvas.height / dpr;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const t = now * 0.001;
    const emo = state.emotion;
    const breathY = Math.sin(t * 2.1) * 3.0;
    const headTilt =
      emo === "pikir"
        ? -0.07
        : emo === "sapa"
        ? 0.05 + Math.sin(t * 3) * 0.02
        : emo === "suram"
        ? -0.03
        : Math.sin(t * 1.15) * 0.025;
    const hairSway = Math.sin(t * 2.3 + 0.6) * 4.5;

    const cx = w * 0.5;
    const baseY = h * 0.98 + breathY * 0.5;
    const scale = Math.min(w / 320, h / 320) * 1.02;

    ctx.translate(cx, baseY);
    ctx.scale(scale, scale);

    // --- Rambut Belakang ---
    ctx.fillStyle = "#4b3869";
    ctx.beginPath();
    ctx.moveTo(-88, -195 + breathY);
    ctx.quadraticCurveTo(-132 + hairSway, -95, -108 + hairSway, -4);
    ctx.lineTo(108 + hairSway, -4);
    ctx.quadraticCurveTo(132 + hairSway, -95, 88, -195 + breathY);
    ctx.closePath();
    ctx.fill();

    // Twin-tails kiri & kanan
    ctx.fillStyle = "#5c457f";
    ctx.beginPath();
    ctx.ellipse(-98 + hairSway * 1.1, -135 + breathY, 26, 78, 0.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(98 + hairSway * 1.1, -135 + breathY, 26, 78, -0.2, 0, Math.PI * 2);
    ctx.fill();

    // Ikat rambut pita pink
    ctx.fillStyle = "#f472b6";
    ctx.beginPath();
    ctx.arc(-84, -192 + breathY, 10, 0, Math.PI * 2);
    ctx.arc(84, -192 + breathY, 10, 0, Math.PI * 2);
    ctx.fill();

    // --- Bahu & Pakaian ---
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.moveTo(-78, 0);
    ctx.quadraticCurveTo(-72, -62 + breathY * 0.5, -26, -74 + breathY * 0.5);
    ctx.lineTo(26, -74 + breathY * 0.5);
    ctx.quadraticCurveTo(72, -62 + breathY * 0.5, 78, 0);
    ctx.closePath();
    ctx.fill();

    // Kerah sailor navy + pita dada
    ctx.fillStyle = "#334155";
    ctx.beginPath();
    ctx.moveTo(-48, -62 + breathY * 0.5);
    ctx.lineTo(0, -24 + breathY * 0.5);
    ctx.lineTo(48, -62 + breathY * 0.5);
    ctx.lineTo(28, -74 + breathY * 0.5);
    ctx.lineTo(-28, -74 + breathY * 0.5);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#f472b6";
    ctx.beginPath();
    ctx.moveTo(-16, -34 + breathY * 0.5);
    ctx.lineTo(0, -26 + breathY * 0.5);
    ctx.lineTo(16, -34 + breathY * 0.5);
    ctx.lineTo(12, -16 + breathY * 0.5);
    ctx.lineTo(0, -22 + breathY * 0.5);
    ctx.lineTo(-12, -16 + breathY * 0.5);
    ctx.closePath();
    ctx.fill();

    // Pose tangan kanan melambai untuk [sapa]
    if (emo === "sapa") {
      drawWavingHand(ctx, t, breathY);
    }

    // Leher
    ctx.fillStyle = "#fde2d0";
    ctx.fillRect(-16, -104 + breathY, 32, 34);
    ctx.fillStyle = "rgba(217, 152, 128, 0.35)";
    ctx.beginPath();
    ctx.ellipse(0, -96 + breathY, 16, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    // --- Kepala ---
    ctx.save();
    ctx.translate(0, -164 + breathY);
    ctx.rotate(headTilt);

    // Telinga
    ctx.fillStyle = "#fde2d0";
    ctx.beginPath();
    ctx.ellipse(-69, 8, 10, 16, -0.15, 0, Math.PI * 2);
    ctx.ellipse(69, 8, 10, 16, 0.15, 0, Math.PI * 2);
    ctx.fill();

    // Wajah (pipi menggembung saat cemberut)
    const cheekPuff = emo === "cemberut" ? 6 : 0;
    ctx.fillStyle = "#ffefe4";
    ctx.strokeStyle = "#d4a595";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-66, -32);
    ctx.quadraticCurveTo(-70 - cheekPuff, 36, -36 - cheekPuff * 0.5, 56);
    ctx.quadraticCurveTo(0, 72, 36 + cheekPuff * 0.5, 56);
    ctx.quadraticCurveTo(70 + cheekPuff, 36, 66, -32);
    ctx.quadraticCurveTo(64, -84, 0, -84);
    ctx.quadraticCurveTo(-64, -84, -66, -32);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Bayangan suram di dahi untuk [suram]
    if (emo === "suram") {
      const gloomGrad = ctx.createLinearGradient(0, -84, 0, 10);
      gloomGrad.addColorStop(0, "rgba(30, 41, 59, 0.65)");
      gloomGrad.addColorStop(1, "rgba(30, 41, 59, 0.0)");
      ctx.fillStyle = gloomGrad;
      ctx.beginPath();
      ctx.ellipse(0, -40, 62, 44, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    // --- Pipi Merona (Blush) ---
    let blushAlpha = 0.28;
    if (emo === "malu" || emo === "mimisan") blushAlpha = 0.82;
    else if (emo === "cinta") blushAlpha = 0.72;
    else if (emo === "senang" || emo === "sapa") blushAlpha = 0.48;
    else if (emo === "cemberut") blushAlpha = 0.52;
    else if (emo === "suram") blushAlpha = 0.08;

    ctx.fillStyle = `rgba(244, 114, 142, ${blushAlpha})`;
    ctx.beginPath();
    ctx.ellipse(-38, 20, 15, 8, 0, 0, Math.PI * 2);
    ctx.ellipse(38, 20, 15, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    if (emo === "malu" || emo === "cinta" || emo === "mimisan") {
      ctx.strokeStyle = "rgba(236, 72, 120, 0.85)";
      ctx.lineWidth = 1.6;
      for (const side of [-1, 1]) {
        for (let i = -1; i <= 1; i++) {
          const bx = side * 38 + i * 5;
          ctx.beginPath();
          ctx.moveTo(bx - 2, 23);
          ctx.lineTo(bx + 2, 16);
          ctx.stroke();
        }
      }
    }

    // --- Mata ---
    const eyeOpenY = Math.max(0.08, 1.0 - state.blinkProgress);
    drawAnimeEyes(ctx, emo, eyeOpenY, t);

    // --- Alis ---
    drawEyebrows(ctx, emo);

    // --- Hidung & Efek Mimisan ---
    ctx.fillStyle = "#d99d8b";
    ctx.beginPath();
    ctx.arc(0, 15, 1.8, 0, Math.PI * 2);
    ctx.fill();

    if (emo === "mimisan") {
      ctx.fillStyle = "#ef4444";
      ctx.beginPath();
      ctx.moveTo(2, 16);
      ctx.quadraticCurveTo(5, 25, 3, 30);
      ctx.quadraticCurveTo(0, 31, 0, 24);
      ctx.closePath();
      ctx.fill();
    }

    // --- Mulut (Lip-Sync + Emosi) ---
    drawMouth(ctx, emo, state.smoothMouth);

    // --- Poni & Rambut Samping ---
    ctx.fillStyle = "#5c457f";
    ctx.beginPath();
    ctx.moveTo(-72, -16);
    ctx.quadraticCurveTo(-76, -86, 0, -92);
    ctx.quadraticCurveTo(76, -86, 72, -16);
    ctx.quadraticCurveTo(64, -44, 46, -24);
    ctx.quadraticCurveTo(36, -50, 20, -22);
    ctx.quadraticCurveTo(4, -52, -8, -18);
    ctx.quadraticCurveTo(-24, -50, -42, -24);
    ctx.quadraticCurveTo(-60, -44, -72, -16);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = "rgba(216, 180, 254, 0.45)";
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.arc(0, -52, 42, Math.PI * 1.15, Math.PI * 1.85);
    ctx.stroke();

    // Helai rambut samping wajah
    ctx.fillStyle = "#5c457f";
    ctx.beginPath();
    ctx.moveTo(-66, -34);
    ctx.quadraticCurveTo(-76, 14, -58, 56);
    ctx.quadraticCurveTo(-56, 16, -54, -22);
    ctx.closePath();
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(66, -34);
    ctx.quadraticCurveTo(76, 14, 58, 56);
    ctx.quadraticCurveTo(56, 16, 54, -22);
    ctx.closePath();
    ctx.fill();

    // Ahoge
    ctx.strokeStyle = "#5c457f";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(0, -90);
    ctx.quadraticCurveTo(14 + hairSway * 0.4, -118, 28 + hairSway * 0.6, -104);
    ctx.stroke();

    // Pose tangan kiri di dagu untuk [pikir]
    if (emo === "pikir") {
      drawThinkingHand(ctx);
    }

    // --- Aksesori Emosi Anime ---
    drawEmotionAccents(ctx, emo, t);

    ctx.restore(); // end head
    ctx.restore(); // end dpr
  }

  function drawWavingHand(c, t, breathY) {
    const waveAngle = Math.sin(t * 7.5) * 0.25;
    c.save();
    c.translate(-86, -86 + breathY);
    c.rotate(waveAngle);
    c.fillStyle = "#fde2d0";
    c.strokeStyle = "#d4a595";
    c.lineWidth = 1.6;
    c.beginPath();
    c.ellipse(0, 0, 13, 17, -0.2, 0, Math.PI * 2);
    c.fill();
    c.stroke();
    c.restore();
  }

  function drawThinkingHand(c) {
    c.save();
    c.translate(22, 58);
    c.fillStyle = "#fde2d0";
    c.strokeStyle = "#d4a595";
    c.lineWidth = 1.6;
    c.beginPath();
    c.ellipse(0, 0, 11, 13, 0.35, 0, Math.PI * 2);
    c.fill();
    c.stroke();
    c.restore();
  }

  function drawAnimeEyes(c, emotion, openFactor, t) {
    const eyePositions = [-29, 29];

    if ((emotion === "senang" || emotion === "sapa") && openFactor > 0.3) {
      c.strokeStyle = "#3b2d54";
      c.lineWidth = 3.2;
      c.lineCap = "round";
      for (const ex of eyePositions) {
        c.beginPath();
        c.arc(ex, 4, 13, Math.PI * 1.12, Math.PI * 1.88);
        c.stroke();
      }
      return;
    }

    if (emotion === "nangis") {
      // Mata melengkung sedih (> <) + air mata anime
      c.strokeStyle = "#3b2d54";
      c.lineWidth = 3.0;
      c.lineCap = "round";
      c.beginPath();
      c.moveTo(-39, -3);
      c.lineTo(-21, 3);
      c.lineTo(-39, 9);
      c.moveTo(39, -3);
      c.lineTo(21, 3);
      c.lineTo(39, 9);
      c.stroke();

      // Aliran air mata
      c.fillStyle = "rgba(96, 165, 250, 0.72)";
      const dropShift = (t * 25) % 10;
      for (const ex of eyePositions) {
        c.beginPath();
        c.roundRect(ex - 6, 10, 12, 22 + dropShift * 0.4, 5);
        c.fill();
      }
      return;
    }

    for (let i = 0; i < eyePositions.length; i++) {
      const ex = eyePositions[i];
      c.save();
      c.translate(ex, 0);

      // Efek kedip nakal sebelah mata untuk [melet]
      if (emotion === "melet" && i === 1) {
        c.strokeStyle = "#3b2d54";
        c.lineWidth = 3.2;
        c.lineCap = "round";
        c.beginPath();
        c.moveTo(-11, 2);
        c.quadraticCurveTo(0, -5, 11, 2);
        c.stroke();
        c.restore();
        continue;
      }

      const isHalfLidded = emotion === "kesal" || emotion === "sombong" || emotion === "suram";
      const eyeH =
        16 *
        openFactor *
        (emotion === "kaget" || emotion === "mimisan" ? 1.18 : isHalfLidded ? 0.65 : 1.0);
      const eyeW = emotion === "kaget" || emotion === "mimisan" ? 14.5 : 13.5;

      if (openFactor <= 0.16) {
        c.strokeStyle = "#3b2d54";
        c.lineWidth = 2.8;
        c.beginPath();
        c.moveTo(-12, 2);
        c.quadraticCurveTo(0, 6, 12, 2);
        c.stroke();
        c.restore();
        continue;
      }

      // Sklera putih
      c.fillStyle = "#ffffff";
      c.beginPath();
      c.ellipse(0, 0, eyeW, eyeH, 0, 0, Math.PI * 2);
      c.fill();

      // Iris
      const irisScale = emotion === "kaget" || emotion === "mimisan" ? 0.65 : 0.92;
      const pupilOffsetX = emotion === "kesal" ? 3.0 : emotion === "pikir" ? -2.0 : 0.0;
      const pupilOffsetY = emotion === "kesal" ? -2.5 : emotion === "suram" ? 2.5 : 1.0;

      const grad = c.createLinearGradient(0, -eyeH, 0, eyeH);
      if (emotion === "cinta") {
        grad.addColorStop(0, "#be185d");
        grad.addColorStop(1, "#fb7185");
      } else if (emotion === "marah") {
        grad.addColorStop(0, "#7f1d1d");
        grad.addColorStop(1, "#ef4444");
      } else {
        grad.addColorStop(0, "#4c1d95");
        grad.addColorStop(0.6, "#9333ea");
        grad.addColorStop(1, "#f472b6");
      }

      c.fillStyle = grad;
      c.beginPath();
      c.ellipse(pupilOffsetX, pupilOffsetY, 9.5 * irisScale, eyeH * 0.86 * irisScale, 0, 0, Math.PI * 2);
      c.fill();

      // Pupil
      c.fillStyle = "#1e1033";
      c.beginPath();
      c.ellipse(pupilOffsetX, pupilOffsetY, 4.4 * irisScale, eyeH * 0.44 * irisScale, 0, 0, Math.PI * 2);
      c.fill();

      // Highlight (untuk [cinta] berbentuk hati kecil, [suram] redup)
      if (emotion !== "suram") {
        c.fillStyle = "#ffffff";
        if (emotion === "cinta") {
          drawMiniHeart(c, -2.5, -eyeH * 0.25, 3.8);
          c.beginPath();
          c.arc(3.5, eyeH * 0.28, 1.8, 0, Math.PI * 2);
          c.fill();
        } else {
          c.beginPath();
          c.arc(-3.5 + pupilOffsetX * 0.4, -eyeH * 0.35, 3.1 * irisScale, 0, Math.PI * 2);
          c.arc(3.4 + pupilOffsetX * 0.4, eyeH * 0.28, 1.7 * irisScale, 0, Math.PI * 2);
          c.fill();
        }
      }

      // Garis bulu mata atas
      c.strokeStyle = "#2e1f47";
      c.lineWidth = 3.2;
      c.beginPath();
      c.ellipse(0, -1, eyeW, eyeH, 0, Math.PI * 1.05, Math.PI * 1.95);
      c.stroke();

      c.restore();
    }
  }

  function drawEyebrows(c, emotion) {
    c.strokeStyle = "#4b3869";
    c.lineWidth = 2.6;
    c.lineCap = "round";

    for (const side of [-1, 1]) {
      const bx = side * 29;
      c.beginPath();
      if (emotion === "kesal" || emotion === "marah") {
        c.moveTo(bx - side * 12, -25);
        c.lineTo(bx + side * 11, -14);
      } else if (emotion === "cemberut") {
        c.moveTo(bx - side * 11, -21);
        c.lineTo(bx + side * 10, -16);
      } else if (emotion === "kaget" || emotion === "mimisan") {
        c.moveTo(bx - 11, -24);
        c.quadraticCurveTo(bx, -32, bx + 11, -24);
      } else if (emotion === "sombong") {
        if (side === -1) {
          c.moveTo(bx - 11, -24);
          c.quadraticCurveTo(bx, -29, bx + 11, -22);
        } else {
          c.moveTo(bx - 11, -18);
          c.lineTo(bx + 11, -20);
        }
      } else if (emotion === "malu" || emotion === "pikir" || emotion === "nangis" || emotion === "suram") {
        c.moveTo(bx - side * 11, -18);
        c.lineTo(bx + side * 11, -24);
      } else {
        c.moveTo(bx - 11, -20);
        c.quadraticCurveTo(bx, -23, bx + 11, -20);
      }
      c.stroke();
    }
  }

  function drawMouth(c, emotion, openAmt) {
    const cy = 34;

    if (openAmt < 0.06) {
      c.strokeStyle = "#b46060";
      c.lineWidth = 2.4;
      c.lineCap = "round";
      c.beginPath();
      if (emotion === "senang" || emotion === "malu" || emotion === "cinta" || emotion === "sapa") {
        c.moveTo(-10, cy - 1);
        c.quadraticCurveTo(0, cy + 7, 10, cy - 1);
      } else if (emotion === "sombong") {
        // Senyum miring percaya diri
        c.moveTo(-9, cy + 2);
        c.quadraticCurveTo(2, cy + 4, 11, cy - 3);
      } else if (emotion === "melet") {
        c.moveTo(-9, cy - 1);
        c.quadraticCurveTo(0, cy + 4, 9, cy - 1);
      } else if (emotion === "kesal" || emotion === "marah" || emotion === "suram" || emotion === "nangis") {
        c.moveTo(-9, cy + 4);
        c.quadraticCurveTo(0, cy - 3, 9, cy + 4);
      } else if (emotion === "cemberut") {
        c.moveTo(-6, cy + 2);
        c.quadraticCurveTo(0, cy - 1, 6, cy + 2);
      } else if (emotion === "kaget" || emotion === "mimisan") {
        c.arc(0, cy + 2, 4.5, 0, Math.PI * 2);
      } else if (emotion === "pikir") {
        c.moveTo(-7, cy + 1);
        c.quadraticCurveTo(2, cy - 2, 9, cy + 2);
      } else {
        c.moveTo(-8, cy);
        c.quadraticCurveTo(0, cy + 3.5, 8, cy);
      }
      c.stroke();

      // Lidah melet kecil
      if (emotion === "melet") {
        c.fillStyle = "#fb7185";
        c.strokeStyle = "#be185d";
        c.lineWidth = 1.4;
        c.beginPath();
        c.ellipse(2, cy + 5, 5.5, 6.5, 0.1, 0, Math.PI * 2);
        c.fill();
        c.stroke();
      }
      return;
    }

    // Mulut terbuka untuk lip-sync
    const mouthW = 7 + openAmt * 7;
    const mouthH = 2.5 + openAmt * 11.5;

    c.fillStyle = "#88293b";
    c.strokeStyle = "#b46060";
    c.lineWidth = 2;
    c.beginPath();
    c.ellipse(0, cy + openAmt * 2, mouthW, mouthH, 0, 0, Math.PI * 2);
    c.fill();
    c.stroke();

    if (openAmt > 0.22) {
      c.fillStyle = "#fb7185";
      c.beginPath();
      c.ellipse(0, cy + openAmt * 2 + mouthH * 0.42, mouthW * 0.62, mouthH * 0.44, 0, 0, Math.PI * 2);
      c.fill();
    }
  }

  function drawEmotionAccents(c, emotion, t) {
    if (emotion === "senang" || emotion === "sapa") {
      c.fillStyle = "#fde047";
      const pulse = 0.8 + Math.sin(t * 6) * 0.2;
      drawSparkle(c, 68, -46, 8 * pulse);
      drawSparkle(c, -72, -32, 6 * pulse);
    } else if (emotion === "cinta") {
      c.fillStyle = "#f43f5e";
      const bob = Math.sin(t * 4.5) * 4;
      drawMiniHeart(c, 66, -48 + bob, 8);
      drawMiniHeart(c, -68, -36 - bob, 6);
    } else if (emotion === "kesal" || emotion === "marah") {
      c.strokeStyle = emotion === "marah" ? "#dc2626" : "#ef4444";
      c.lineWidth = emotion === "marah" ? 3.2 : 2.5;
      c.lineCap = "round";
      const ax = 54;
      const ay = -54;
      c.beginPath();
      c.moveTo(ax - 7, ay - 3);
      c.quadraticCurveTo(ax - 2, ay - 2, ax - 3, ay - 7);
      c.moveTo(ax + 7, ay - 3);
      c.quadraticCurveTo(ax + 2, ay - 2, ax + 3, ay - 7);
      c.moveTo(ax - 7, ay + 3);
      c.quadraticCurveTo(ax - 2, ay + 2, ax - 3, ay + 7);
      c.moveTo(ax + 7, ay + 3);
      c.quadraticCurveTo(ax + 2, ay + 2, ax + 3, ay + 7);
      c.stroke();
    } else if (emotion === "kaget" || emotion === "mimisan") {
      c.fillStyle = emotion === "mimisan" ? "#ef4444" : "#facc15";
      c.font = "bold 22px Segoe UI, sans-serif";
      c.fillText(emotion === "mimisan" ? "!!" : "!", 62, -48);
    } else if (emotion === "pikir") {
      c.fillStyle = "#38bdf8";
      c.font = "bold 20px Segoe UI, sans-serif";
      c.fillText("?", 62, -48 + Math.sin(t * 3) * 3);
    } else if (emotion === "suram") {
      // Garis-garis aura suram vertikal
      c.strokeStyle = "rgba(71, 85, 105, 0.7)";
      c.lineWidth = 2;
      for (let i = 0; i < 4; i++) {
        const lx = 50 + i * 6;
        c.beginPath();
        c.moveTo(lx, -70);
        c.lineTo(lx, -40);
        c.stroke();
      }
    }
  }

  function drawSparkle(c, x, y, r) {
    c.beginPath();
    c.moveTo(x, y - r);
    c.quadraticCurveTo(x, y, x + r, y);
    c.quadraticCurveTo(x, y, x, y + r);
    c.quadraticCurveTo(x, y, x - r, y);
    c.quadraticCurveTo(x, y, x, y - r);
    c.fill();
  }

  function drawMiniHeart(c, x, y, size) {
    c.beginPath();
    c.moveTo(x, y + size * 0.35);
    c.bezierCurveTo(x - size, y - size * 0.4, x - size * 0.5, y - size * 1.1, x, y - size * 0.35);
    c.bezierCurveTo(x + size * 0.5, y - size * 1.1, x + size, y - size * 0.4, x, y + size * 0.35);
    c.fill();
  }

  // --------------------------------------------------------------------------
  // Animation Loop (60 FPS)
  // --------------------------------------------------------------------------

  function tick(now) {
    state.smoothMouth += (state.targetMouth - state.smoothMouth) * 0.42;
    if (state.smoothMouth < 0.004 && state.targetMouth === 0) {
      state.smoothMouth = 0;
    }

    if (state.useLive2D && state.live2dModel) {
      try {
        const coreModel = state.live2dModel.internalModel && state.live2dModel.internalModel.coreModel;
        if (coreModel && typeof coreModel.setParameterValueById === "function") {
          coreModel.setParameterValueById("ParamMouthOpenY", state.smoothMouth);
        }
      } catch (_) {}
    } else {
      updateBlink(now);
      drawFallbackAvatar(now);
    }

    requestAnimationFrame(tick);
  }

  // --------------------------------------------------------------------------
  // Event Listeners HUD & PyWebView Ready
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

  window.addEventListener("pywebviewready", async () => {
    // 1. Muat konfigurasi awal + model `简` (.model3.json + .exp3.json)
    try {
      if (window.pywebview && window.pywebview.api && window.pywebview.api.get_initial_config) {
        const cfg = await window.pywebview.api.get_initial_config();
        if (cfg) {
          if (typeof cfg.muted === "boolean") {
            window.setMutedState(cfg.muted);
          }
          if (cfg.model_url) {
            await loadAvatarModel(cfg.model_url);
          }
        }
      }
    } catch (err) {
      console.warn("get_initial_config gagal:", err);
    }

    // 2. Sinyal ke Python: renderer siap menerima perintah
    //    (jembatan JavaScript `on_avatar_ready` -> AvatarController.mark_ready).
    try {
      if (window.pywebview && window.pywebview.api && window.pywebview.api.on_avatar_ready) {
        await window.pywebview.api.on_avatar_ready({ useLive2D: state.useLive2D });
      }
    } catch (err) {
      console.warn("on_avatar_ready gagal:", err);
    }
  });

  activateFallbackMode();
  requestAnimationFrame(tick);
})();
