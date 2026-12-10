(() => {
  "use strict";

  const STORAGE_KEY = "vtuber_stage_bg_state_v1";

  function svgDataUri(svg) {
    return "data:image/svg+xml;utf8," + encodeURIComponent(svg.trim());
  }

  const BUILTIN_PRESETS = [
    {
      id: "none",
      name: "Tanpa Background",
      url: "",
      thumbStyle: "background: radial-gradient(circle at 50% 35%, #1d2238 0%, #111422 100%);",
    },
    {
      id: "cozy-room",
      name: "Cozy Night Studio",
      url: svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900">
        <defs>
          <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#171b2e"/>
            <stop offset="100%" stop-color="#0d101c"/>
          </linearGradient>
          <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#1e294b"/>
            <stop offset="100%" stop-color="#312e59"/>
          </linearGradient>
          <radialGradient id="lamp" cx="0.5" cy="0.5" r="0.5">
            <stop offset="0%" stop-color="#fbbf24" stop-opacity="0.35"/>
            <stop offset="100%" stop-color="#fbbf24" stop-opacity="0"/>
          </radialGradient>
        </defs>
        <rect width="1600" height="900" fill="url(#wall)"/>
        <rect x="210" y="110" width="520" height="440" rx="18" fill="url(#sky)" stroke="#2b3252" stroke-width="10"/>
        <circle cx="620" cy="200" r="34" fill="#fef3c7" opacity="0.85"/>
        <rect x="245" y="340" width="60" height="205" fill="#14192d"/>
        <rect x="320" y="290" width="85" height="255" fill="#182038"/>
        <rect x="420" y="365" width="75" height="180" fill="#13182b"/>
        <rect x="515" y="275" width="95" height="270" fill="#19213b"/>
        <line x1="470" y1="110" x2="470" y2="550" stroke="#2b3252" stroke-width="8"/>
        <line x1="210" y1="330" x2="730" y2="330" stroke="#2b3252" stroke-width="8"/>
        <circle cx="1230" cy="360" r="290" fill="url(#lamp)"/>
        <rect x="960" y="180" width="440" height="16" rx="6" fill="#252a42"/>
        <rect x="1000" y="128" width="24" height="52" rx="3" fill="#6366f1" opacity="0.75"/>
        <rect x="1030" y="136" width="20" height="44" rx="3" fill="#a855f7" opacity="0.7"/>
        <rect x="1056" y="124" width="26" height="56" rx="3" fill="#38bdf8" opacity="0.65"/>
        <rect x="0" y="690" width="1600" height="210" fill="#101320"/>
      </svg>`),
    },
    {
      id: "midnight-bokeh",
      name: "Midnight City Bokeh",
      url: svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900">
        <defs>
          <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#0d1326"/>
            <stop offset="55%" stop-color="#1b1c3a"/>
            <stop offset="100%" stop-color="#101424"/>
          </linearGradient>
        </defs>
        <rect width="1600" height="900" fill="url(#bg)"/>
        <circle cx="260" cy="240" r="140" fill="#6366f1" opacity="0.18"/>
        <circle cx="1320" cy="220" r="180" fill="#ec4899" opacity="0.15"/>
        <circle cx="1140" cy="640" r="160" fill="#38bdf8" opacity="0.14"/>
        <circle cx="420" cy="680" r="190" fill="#8b5cf6" opacity="0.16"/>
        <circle cx="310" cy="310" r="24" fill="#a5b4fc" opacity="0.35"/>
        <circle cx="480" cy="210" r="16" fill="#f472b6" opacity="0.4"/>
        <circle cx="1180" cy="290" r="28" fill="#7dd3fc" opacity="0.32"/>
        <circle cx="1360" cy="460" r="20" fill="#c084fc" opacity="0.38"/>
        <circle cx="220" cy="540" r="32" fill="#818cf8" opacity="0.28"/>
        <circle cx="960" cy="180" r="14" fill="#fde68a" opacity="0.35"/>
      </svg>`),
    },
    {
      id: "sakura-twilight",
      name: "Sakura Twilight",
      url: svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900">
        <defs>
          <linearGradient id="tw" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#181932"/>
            <stop offset="55%" stop-color="#352447"/>
            <stop offset="100%" stop-color="#1d182b"/>
          </linearGradient>
          <radialGradient id="glow" cx="0.5" cy="0.65" r="0.55">
            <stop offset="0%" stop-color="#f472b6" stop-opacity="0.28"/>
            <stop offset="100%" stop-color="#f472b6" stop-opacity="0"/>
          </radialGradient>
        </defs>
        <rect width="1600" height="900" fill="url(#tw)"/>
        <rect width="1600" height="900" fill="url(#glow)"/>
        <ellipse cx="240" cy="230" rx="14" ry="7" transform="rotate(-25 240 230)" fill="#fbcfe8" opacity="0.55"/>
        <ellipse cx="420" cy="370" rx="11" ry="6" transform="rotate(20 420 370)" fill="#f9a8d4" opacity="0.45"/>
        <ellipse cx="1290" cy="260" rx="15" ry="7" transform="rotate(32 1290 260)" fill="#fbcfe8" opacity="0.55"/>
        <ellipse cx="1150" cy="470" rx="12" ry="6" transform="rotate(-18 1150 470)" fill="#f472b6" opacity="0.4"/>
        <ellipse cx="330" cy="640" rx="13" ry="6" transform="rotate(15 330 640)" fill="#fbcfe8" opacity="0.45"/>
        <ellipse cx="1370" cy="610" rx="10" ry="5" transform="rotate(-30 1370 610)" fill="#f9a8d4" opacity="0.5"/>
      </svg>`),
    },
    {
      id: "cyber-stage",
      name: "Neon Studio Grid",
      url: svgDataUri(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900">
        <defs>
          <linearGradient id="cy" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#0b1020"/>
            <stop offset="100%" stop-color="#141a33"/>
          </linearGradient>
        </defs>
        <rect width="1600" height="900" fill="url(#cy)"/>
        <circle cx="800" cy="430" r="340" fill="none" stroke="#6366f1" stroke-width="3" opacity="0.32"/>
        <circle cx="800" cy="430" r="265" fill="none" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="14 10" opacity="0.35"/>
        <line x1="0" y1="720" x2="1600" y2="720" stroke="#818cf8" stroke-width="2" opacity="0.35"/>
        <line x1="0" y1="780" x2="1600" y2="780" stroke="#6366f1" stroke-width="1.5" opacity="0.22"/>
        <line x1="0" y1="845" x2="1600" y2="845" stroke="#6366f1" stroke-width="1.5" opacity="0.16"/>
      </svg>`),
    },
  ];

  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        return {
          selectedId: parsed.selectedId || "none",
          customItems: Array.isArray(parsed.customItems) ? parsed.customItems : [],
          dim: typeof parsed.dim === "number" ? parsed.dim : 0.22,
          blur: typeof parsed.blur === "number" ? parsed.blur : 0,
        };
      }
    } catch (_) {}
    return { selectedId: "none", customItems: [], dim: 0.22, blur: 0 };
  }

  function saveState(state) {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_) {}
  }

  function findLeafByText(root, regex) {
    return Array.from(root.querySelectorAll("*")).find(
      (el) => el.children.length === 0 && regex.test((el.textContent || "").trim())
    );
  }

  function ensureBackgroundLayer() {
    let layer = document.getElementById("vt-bg-layer");
    if (!layer) {
      layer = document.createElement("div");
      layer.id = "vt-bg-layer";
      const dimmer = document.createElement("div");
      dimmer.id = "vt-bg-dimmer";
      layer.appendChild(dimmer);
      document.body.insertBefore(layer, document.body.firstChild);
    }
    return layer;
  }

  function init(attempt = 0) {
    if (document.getElementById("btn-toggle-bg-picker")) return;

    const canvas = document.querySelector("canvas");
    const stageBadge = findLeafByText(document.body, /^live2d stage$/i);
    if (!canvas || !stageBadge || !stageBadge.parentElement) {
      if (attempt < 30) {
        setTimeout(() => init(attempt + 1), 150);
      }
      return;
    }

    // Temukan stagePanel pembungkus panggung tengah
    let stagePanel = canvas.parentElement;
    while (stagePanel && stagePanel !== document.body) {
      if (stagePanel.contains(stageBadge)) break;
      stagePanel = stagePanel.parentElement;
    }
    if (!stagePanel || stagePanel === document.body) return;

    if (getComputedStyle(stagePanel).position === "static") {
      stagePanel.style.position = "relative";
    }

    const bgLayer = ensureBackgroundLayer();
    let state = loadState();

    // 1. Tombol Background tepat di samping "Live2D Stage"
    const bgBtn = document.createElement("button");
    bgBtn.type = "button";
    bgBtn.id = "btn-toggle-bg-picker";
    bgBtn.className = "vt-bg-toggle-btn";
    bgBtn.title = "Pilih atau Masukkan Background Stage";
    bgBtn.innerHTML = `
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <rect x="3" y="4" width="18" height="16" rx="3"></rect>
        <circle cx="8.5" cy="9.5" r="1.5"></circle>
        <path d="M21 15l-5-5L5 20"></path>
      </svg>
      <span>Background</span>
    `;
    stageBadge.insertAdjacentElement("afterend", bgBtn);

    // 2. Panel Slide-Down Pilihan Background
    const popover = document.createElement("div");
    popover.id = "vt-bg-popover";
    popover.className = "vt-bg-popover";
    popover.innerHTML = `
      <div class="vt-bg-pop-header">
        <span class="vt-bg-pop-title">Background Stage</span>
        <span class="vt-bg-pop-badge" id="vt-bg-active-name">Tanpa Background</span>
      </div>
      <div class="vt-bg-grid" id="vt-bg-grid"></div>
      <button type="button" class="vt-bg-upload-btn" id="vt-bg-upload-trigger">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
          <polyline points="17 8 12 3 7 8"></polyline>
          <line x1="12" y1="3" x2="12" y2="15"></line>
        </svg>
        <span>Masukkan Gambar dari PC</span>
      </button>
      <input type="file" id="vt-bg-file-input" accept="image/*" style="display:none;" />
      <div class="vt-bg-sliders">
        <label class="vt-bg-slider-row">
          <span>Gelapkan Latar</span>
          <input type="range" id="vt-bg-dim-range" min="0" max="0.7" step="0.02" />
        </label>
        <label class="vt-bg-slider-row">
          <span>Blur Latar</span>
          <input type="range" id="vt-bg-blur-range" min="0" max="16" step="1" />
        </label>
      </div>
    `;
    stagePanel.appendChild(popover);

    const gridEl = popover.querySelector("#vt-bg-grid");
    const activeNameEl = popover.querySelector("#vt-bg-active-name");
    const uploadTrigger = popover.querySelector("#vt-bg-upload-trigger");
    const fileInput = popover.querySelector("#vt-bg-file-input");
    const dimRange = popover.querySelector("#vt-bg-dim-range");
    const blurRange = popover.querySelector("#vt-bg-blur-range");

    dimRange.value = String(state.dim);
    blurRange.value = String(state.blur);

    function getAllItems() {
      return [...BUILTIN_PRESETS, ...state.customItems];
    }

    function applyBackground() {
      const items = getAllItems();
      let current = items.find((it) => it.id === state.selectedId);
      if (!current) {
        current = BUILTIN_PRESETS[0];
        state.selectedId = "none";
      }

      document.documentElement.style.setProperty("--vt-bg-dim", String(state.dim));
      document.documentElement.style.setProperty("--vt-bg-blur", `${state.blur}px`);

      if (current.id === "none" || !current.url) {
        document.body.classList.remove("vt-has-bg");
        bgLayer.style.backgroundImage = "";
        bgBtn.classList.remove("has-active-bg");
      } else {
        document.body.classList.add("vt-has-bg");
        bgLayer.style.backgroundImage = `url("${current.url}")`;
        bgBtn.classList.add("has-active-bg");
      }

      activeNameEl.textContent = current.name;
      saveState(state);
      renderGrid();
    }

    function renderGrid() {
      gridEl.innerHTML = "";
      getAllItems().forEach((item) => {
        const card = document.createElement("div");
        card.className = "vt-bg-item" + (item.id === state.selectedId ? " is-selected" : "");
        if (item.thumbStyle) {
          card.style.cssText += item.thumbStyle;
        } else if (item.url) {
          card.style.backgroundImage = `url("${item.url}")`;
        }

        const label = document.createElement("span");
        label.className = "vt-bg-item-label";
        label.textContent = item.name;
        card.appendChild(label);

        if (item.isCustom) {
          const delBtn = document.createElement("button");
          delBtn.type = "button";
          delBtn.className = "vt-bg-item-del";
          delBtn.title = "Hapus gambar ini";
          delBtn.textContent = "×";
          delBtn.addEventListener("click", async (e) => {
            e.stopPropagation();
            state.customItems = state.customItems.filter((c) => c.id !== item.id);
            if (state.selectedId === item.id) {
              state.selectedId = "none";
            }
            const api = window.pywebview && window.pywebview.api;
            if (api && typeof api.delete_stage_background === "function") {
              try { await api.delete_stage_background(item.url); } catch (_) {}
            }
            applyBackground();
          });
          card.appendChild(delBtn);
        }

        card.addEventListener("click", () => {
          state.selectedId = item.id;
          applyBackground();
        });

        gridEl.appendChild(card);
      });
    }

    function togglePopover(forceOpen) {
      const next = typeof forceOpen === "boolean" ? forceOpen : !popover.classList.contains("is-open");
      popover.classList.toggle("is-open", next);
      bgBtn.classList.toggle("is-open", next);
    }

    bgBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      togglePopover();
    });

    popover.addEventListener("click", (e) => {
      e.stopPropagation();
    });

    document.addEventListener("click", () => {
      if (popover.classList.contains("is-open")) {
        togglePopover(false);
      }
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && popover.classList.contains("is-open")) {
        togglePopover(false);
      }
    });

    uploadTrigger.addEventListener("click", () => {
      fileInput.click();
    });

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        const dataUrl = String(reader.result || "");
        if (!dataUrl) return;

        let finalUrl = dataUrl;
        let displayName = file.name.replace(/\.[^.]+$/, "").slice(0, 24) || "Custom BG";

        const api = window.pywebview && window.pywebview.api;
        if (api && typeof api.save_stage_background === "function") {
          try {
            const saved = await api.save_stage_background(file.name, dataUrl);
            if (saved && saved.ok && saved.url) {
              finalUrl = saved.url;
              displayName = saved.name || displayName;
            }
          } catch (_) {}
        }

        const newId = "custom_" + Date.now();
        state.customItems.unshift({
          id: newId,
          name: displayName,
          url: finalUrl,
          isCustom: true,
        });
        state.selectedId = newId;
        fileInput.value = "";
        applyBackground();
      };
      reader.readAsDataURL(file);
    });

    dimRange.addEventListener("input", () => {
      state.dim = parseFloat(dimRange.value) || 0;
      applyBackground();
    });

    blurRange.addEventListener("input", () => {
      state.blur = parseInt(blurRange.value, 10) || 0;
      applyBackground();
    });

    applyBackground();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => init(0));
  } else {
    init(0);
  }
})();
