/**
 * resources/web/avatar.js
 * ============================================================================
 * Renderer Avatar 2D VTuber + Python-JS Bridge
 * - Mode Utama   : PixiJS + pixi-live2d-display (jika model .model3.json ada)
 * - Mode Fallback: Avatar 2D animasi Canvas bawaan (mata berkedip, ekspresi,
 *                  blush, dan lip-sync mulus 60 FPS)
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
    "kesal",
    "kaget",
    "malu",
    "berpikir",
  ]);

  const state = {
    emotion: "netral",
    targetMouth: 0.0,
    smoothMouth: 0.0,
    muted: false,
    useLive2D: false,
    live2dApp: null,
    live2dModel: null,
    blinkProgress: 0.0, // 0 = terbuka, 1 = tertutup penuh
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
    } else if (lower.includes("dengar") || lower.includes("listen")) {
      statusDotEl.classList.add("listening");
    } else if (lower.includes("pikir") || lower.includes("think") || lower.includes("proses")) {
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

  window.setEmotion = function (emotion) {
    const normalized = String(emotion || "netral").trim().toLowerCase();
    const nextEmotion = VALID_EMOTIONS.has(normalized) ? normalized : "netral";
    if (state.emotion !== nextEmotion) {
      state.emotion = nextEmotion;
      state.emotionPulse = 1.0;
    }
    applyEmotionBadge(nextEmotion);

    if (state.useLive2D && state.live2dModel) {
      try {
        if (typeof state.live2dModel.expression === "function") {
          state.live2dModel.expression(nextEmotion);
        }
      } catch (_) {
        // Abaikan jika model tidak memiliki nama ekspresi tersebut
      }
    }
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
  // Fallback Avatar 2D Anime Canvas Renderer (60 FPS)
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
      const dur = 160; // ms
      if (elapsed >= dur) {
        state.isBlinking = false;
        state.blinkProgress = 0.0;
        state.nextBlinkAt = now + 2200 + Math.random() * 2400;
      } else {
        const phase = elapsed / dur;
        state.blinkProgress = Math.sin(phase * Math.PI);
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
    const breathY = Math.sin(t * 2.1) * 3.0;
    const headTilt = Math.sin(t * 1.15) * 0.025;
    const hairSway = Math.sin(t * 2.3 + 0.6) * 4.5;

    // Pusat avatar disesuaikan di bagian bawah stage agar berdiri tepat di atas HUD
    const cx = w * 0.5;
    const baseY = h * 0.98 + breathY * 0.5;
    const scale = Math.min(w / 320, h / 320) * 1.02;

    ctx.translate(cx, baseY);
    ctx.scale(scale, scale);

    // --- Rambut Belakang (twin-tails / rambut panjang) ---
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

    // --- Bahu & Pakaian (Seragam/Cardigan Anime) ---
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

    // Leher
    ctx.fillStyle = "#fde2d0";
    ctx.fillRect(-16, -104 + breathY, 32, 34);
    ctx.fillStyle = "rgba(217, 152, 128, 0.35)";
    ctx.beginPath();
    ctx.ellipse(0, -96 + breathY, 16, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    // --- Kepala (dengan rotasi halus) ---
    ctx.save();
    ctx.translate(0, -164 + breathY);
    ctx.rotate(headTilt);

    // Telinga
    ctx.fillStyle = "#fde2d0";
    ctx.beginPath();
    ctx.ellipse(-69, 8, 10, 16, -0.15, 0, Math.PI * 2);
    ctx.ellipse(69, 8, 10, 16, 0.15, 0, Math.PI * 2);
    ctx.fill();

    // Wajah
    ctx.fillStyle = "#ffefe4";
    ctx.strokeStyle = "#d4a595";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-66, -32);
    ctx.quadraticCurveTo(-68, 36, -36, 56);
    ctx.quadraticCurveTo(0, 72, 36, 56);
    ctx.quadraticCurveTo(68, 36, 66, -32);
    ctx.quadraticCurveTo(64, -84, 0, -84);
    ctx.quadraticCurveTo(-64, -84, -66, -32);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // --- Pipi Merona (Blush) sesuai emosi ---
    let blushAlpha = 0.28;
    if (state.emotion === "malu") blushAlpha = 0.78;
    else if (state.emotion === "senang") blushAlpha = 0.48;
    else if (state.emotion === "kesal") blushAlpha = 0.22;

    ctx.fillStyle = `rgba(244, 114, 142, ${blushAlpha})`;
    ctx.beginPath();
    ctx.ellipse(-38, 20, 15, 8, 0, 0, Math.PI * 2);
    ctx.ellipse(38, 20, 15, 8, 0, 0, Math.PI * 2);
    ctx.fill();

    if (state.emotion === "malu") {
      // Garis-garis blush anime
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
    drawAnimeEyes(ctx, state.emotion, eyeOpenY);

    // --- Alis sesuai emosi ---
    drawEyebrows(ctx, state.emotion);

    // --- Hidung mungil ---
    ctx.fillStyle = "#d99d8b";
    ctx.beginPath();
    ctx.arc(0, 15, 1.8, 0, Math.PI * 2);
    ctx.fill();

    // --- Mulut (Lip-Sync & Emosi) ---
    drawMouth(ctx, state.emotion, state.smoothMouth);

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

    // Highlight rambut mengilap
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

    // Ahoge (rambut antena ceria di atas kepala)
    ctx.strokeStyle = "#5c457f";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(0, -90);
    ctx.quadraticCurveTo(14 + hairSway * 0.4, -118, 28 + hairSway * 0.6, -104);
    ctx.stroke();

    // --- Aksesori Emosi Anime ---
    drawEmotionAccents(ctx, state.emotion, t);

    ctx.restore(); // end head
    ctx.restore(); // end dpr
  }

  function drawAnimeEyes(c, emotion, openFactor) {
    const eyePositions = [-29, 29];

    if (emotion === "senang" && openFactor > 0.3) {
      // Mata melengkung bahagia (^ ^)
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

    for (const ex of eyePositions) {
      c.save();
      c.translate(ex, 0);

      const eyeH = 16 * openFactor * (emotion === "kaget" ? 1.18 : 1.0);
      const eyeW = emotion === "kaget" ? 14.5 : 13.5;

      if (openFactor <= 0.16) {
        // Mata berkedip tertutup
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

      // Iris violet-pink
      const irisScale = emotion === "kaget" ? 0.72 : 0.92;
      const grad = c.createLinearGradient(0, -eyeH, 0, eyeH);
      grad.addColorStop(0, "#4c1d95");
      grad.addColorStop(0.6, "#9333ea");
      grad.addColorStop(1, "#f472b6");

      c.fillStyle = grad;
      c.beginPath();
      c.ellipse(0, 1, 9.5 * irisScale, eyeH * 0.86 * irisScale, 0, 0, Math.PI * 2);
      c.fill();

      // Pupil gelap
      c.fillStyle = "#1e1033";
      c.beginPath();
      c.ellipse(0, 1, 4.5 * irisScale, eyeH * 0.45 * irisScale, 0, 0, Math.PI * 2);
      c.fill();

      // Kilau mata anime (specular highlights)
      c.fillStyle = "#ffffff";
      c.beginPath();
      c.arc(-3.5, -eyeH * 0.35, 3.1 * irisScale, 0, Math.PI * 2);
      c.arc(3.4, eyeH * 0.28, 1.7 * irisScale, 0, Math.PI * 2);
      c.fill();

      // Garis bulu mata atas tebal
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
      if (emotion === "kesal") {
        c.moveTo(bx - side * 12, -23);
        c.lineTo(bx + side * 11, -15);
      } else if (emotion === "kaget") {
        c.moveTo(bx - 11, -24);
        c.quadraticCurveTo(bx, -31, bx + 11, -24);
      } else if (emotion === "malu" || emotion === "berpikir") {
        c.moveTo(bx - side * 11, -18);
        c.lineTo(bx + side * 11, -23);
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
      // Mulut tertutup berdasarkan emosi
      c.strokeStyle = "#b46060";
      c.lineWidth = 2.4;
      c.lineCap = "round";
      c.beginPath();
      if (emotion === "senang" || emotion === "malu") {
        c.moveTo(-10, cy - 1);
        c.quadraticCurveTo(0, cy + 7, 10, cy - 1);
      } else if (emotion === "kesal") {
        c.moveTo(-9, cy + 3);
        c.quadraticCurveTo(0, cy - 3, 9, cy + 3);
      } else if (emotion === "kaget") {
        c.arc(0, cy + 2, 4.5, 0, Math.PI * 2);
      } else if (emotion === "berpikir") {
        c.moveTo(-7, cy + 1);
        c.quadraticCurveTo(2, cy - 2, 9, cy + 2);
      } else {
        c.moveTo(-8, cy);
        c.quadraticCurveTo(0, cy + 3.5, 8, cy);
      }
      c.stroke();
      return;
    }

    // Mulut terbuka untuk lip-sync (0.06 .. 1.0)
    const mouthW = 7 + openAmt * 7;
    const mouthH = 2.5 + openAmt * 11.5;

    c.fillStyle = "#88293b";
    c.strokeStyle = "#b46060";
    c.lineWidth = 2;
    c.beginPath();
    c.ellipse(0, cy + openAmt * 2, mouthW, mouthH, 0, 0, Math.PI * 2);
    c.fill();
    c.stroke();

    // Lidah merah muda di bagian bawah mulut terbuka
    if (openAmt > 0.22) {
      c.fillStyle = "#fb7185";
      c.beginPath();
      c.ellipse(0, cy + openAmt * 2 + mouthH * 0.42, mouthW * 0.62, mouthH * 0.44, 0, 0, Math.PI * 2);
      c.fill();
    }
  }

  function drawEmotionAccents(c, emotion, t) {
    if (emotion === "senang") {
      // Bintang kecil berkilau di dekat pipi/rambut
      c.fillStyle = "#fde047";
      const pulse = 0.8 + Math.sin(t * 6) * 0.2;
      drawSparkle(c, 68, -46, 8 * pulse);
      drawSparkle(c, -72, -32, 6 * pulse);
    } else if (emotion === "kesal") {
      // Simbol urat marah anime (💢)
      c.strokeStyle = "#ef4444";
      c.lineWidth = 2.5;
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
    } else if (emotion === "kaget") {
      // Tanda seru kecil (!)
      c.fillStyle = "#facc15";
      c.font = "bold 22px Segoe UI, sans-serif";
      c.fillText("!", 62, -48);
    } else if (emotion === "berpikir") {
      // Tanda tanya melayang (?)
      c.fillStyle = "#38bdf8";
      c.font = "bold 20px Segoe UI, sans-serif";
      c.fillText("?", 62, -48 + Math.sin(t * 3) * 3);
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

  // --------------------------------------------------------------------------
  // Animation Loop (60 FPS)
  // --------------------------------------------------------------------------

  function tick(now) {
    // Interpolasi halus pembukaan mulut agar lip-sync terlihat natural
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
    if (window.pywebview && window.pywebview.api && window.pywebview.api.get_initial_config) {
      try {
        const cfg = await window.pywebview.api.get_initial_config();
        if (cfg) {
          if (typeof cfg.muted === "boolean") {
            window.setMutedState(cfg.muted);
          }
          if (cfg.model_url) {
            await loadAvatarModel(cfg.model_url);
          }
        }
      } catch (err) {
        console.warn("get_initial_config gagal:", err);
      }
    }
  });

  // Mulai animasi
  activateFallbackMode();
  requestAnimationFrame(tick);
})();
