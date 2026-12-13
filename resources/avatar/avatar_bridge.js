window.PIXI = PIXI;
const { Live2DModel } = PIXI.live2d;

let app = null;
let model = null;

const liveState = {
  mouthOpen: 0.0,
  mouthForm: 0.2,
  mouthX: 0.0,
  tongueOut: 0.0,
  cheekPuff: 0.0,
  noEyeHighlight: 0.0
};

const EMOTION_PRESETS = {
  neutral:    { exp: null,     mouthForm: 0.2,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  happy:      { exp: "星星眼", mouthForm: 1.0,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  blush:      { exp: "脸红",   mouthForm: 0.6,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  love:       { exp: "爱心眼", mouthForm: 0.9,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  angry:      { exp: "生气",   mouthForm: -1.2, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  gloomy:     { exp: "脸黑",   mouthForm: -0.8, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  annoyed:    { exp: "白眼",   mouthForm: -0.5, mouthX: -0.4, tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  cry:        { exp: "泪",     mouthForm: -1.5, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  nosebleed:  { exp: "血",     mouthForm: 0.3,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  shock:      { exp: null,     mouthForm: -0.6, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 1.0 },
  smug:       { exp: null,     mouthForm: 0.8,  mouthX: 0.85, tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  playful:    { exp: "脸红",   mouthForm: 0.8,  mouthX: 0.3,  tongueOut: 1.0, cheekPuff: 0.0, noHighlight: 0.0 },
  pout:       { exp: "生气",   mouthForm: -0.6, mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 1.0, noHighlight: 0.0 },
  hand_right: { exp: "右手",   mouthForm: 0.5,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 },
  hand_left:  { exp: "左手",   mouthForm: 0.5,  mouthX: 0.0,  tongueOut: 0.0, cheekPuff: 0.0, noHighlight: 0.0 }
};

function reportToPython(method, payload) {
  if (window.pywebview && window.pywebview.api && window.pywebview.api[method]) {
    window.pywebview.api[method](payload);
  }
}

function fitModelToStage() {
  if (!model || !app) return;
  const sw = app.renderer.width;
  const sh = app.renderer.height;
  const scale = Math.min(sw / model.internalModel.width, sh / model.internalModel.height) * 1.15;
  model.scale.set(scale);
  model.anchor.set(0.5, 0.5);
  model.x = sw * 0.5;
  model.y = sh * 0.55;
}

async function initAvatar() {
  try {
    app = new PIXI.Application({
      view: document.getElementById("live2d-canvas"),
      resizeTo: window,
      transparent: true,
      backgroundAlpha: 0,
      antialias: true
    });

    const gl = app.renderer.gl;
    const maxTex = gl ? gl.getParameter(gl.MAX_TEXTURE_SIZE) : 0;
    console.log("[Live2D] WebGL MAX_TEXTURE_SIZE:", maxTex);

    const modelUrl = encodeURI("../web/models/Jane-Doe/jian.model3.json");
    model = await Live2DModel.from(modelUrl, { autoInteract: false });

    const loadedTextures = model.internalModel.textures || [];
    if (loadedTextures.length === 0 || !loadedTextures[0].valid) {
      throw new Error("Tekstur model tidak valid atau gagal didekode ke WebGL.");
    }

    app.stage.addChild(model);
    fitModelToStage();
    window.addEventListener("resize", fitModelToStage);

    model.internalModel.on("beforeModelUpdate", () => {
      const core = model.internalModel.coreModel;
      core.setParameterValueById("ParamMouthOpenY", liveState.mouthOpen);
      core.setParameterValueById("ParamMouthForm", liveState.mouthForm);
      core.setParameterValueById("ParamMouthX", liveState.mouthX);
      core.setParameterValueById("ParamTongueOut", liveState.tongueOut);
      core.setParameterValueById("ParamCheekPuff", liveState.cheekPuff);
      core.setParameterValueById("ParamSwitch21", liveState.noEyeHighlight);
    });

    reportToPython("on_avatar_ready", `Loaded ${loadedTextures.length} texture(s)`);
  } catch (err) {
    console.error("[Live2D Error]", err);
    reportToPython("on_avatar_error", String(err && err.stack ? err.stack : err));
  }
}

window.avatarAPI = {
  setEmotion(emotionName) {
    if (!model) return;
    const preset = EMOTION_PRESETS[emotionName] || EMOTION_PRESETS.neutral;

    liveState.mouthForm = preset.mouthForm;
    liveState.mouthX = preset.mouthX;
    liveState.tongueOut = preset.tongueOut;
    liveState.cheekPuff = preset.cheekPuff;
    liveState.noEyeHighlight = preset.noHighlight;

    const expMgr = model.internalModel.motionManager.expressionManager;
    if (!preset.exp) {
      if (expMgr) expMgr.resetExpression();
    } else {
      model.expression(preset.exp);
    }
  },

  setMouthOpen(value) {
    liveState.mouthOpen = Math.max(0.0, Math.min(1.0, Number(value) || 0.0));
  },

  setVBridgerMouth(mouthX = 0.0, tongueOut = 0.0, cheekPuff = 0.0) {
    liveState.mouthX = Math.max(-1.0, Math.min(1.0, Number(mouthX)));
    liveState.tongueOut = Math.max(0.0, Math.min(1.0, Number(tongueOut)));
    liveState.cheekPuff = Math.max(0.0, Math.min(1.0, Number(cheekPuff)));
  },

  resetAll() {
    this.setEmotion("neutral");
    this.setMouthOpen(0.0);
  }
};

window.addEventListener("DOMContentLoaded", initAvatar);