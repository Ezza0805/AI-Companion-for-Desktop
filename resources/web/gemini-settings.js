(() => {
  "use strict";

  const PRESET_MODELS = [
    { value: "gemini-3.5-flash-lite", label: "gemini-3.5-flash-lite (Cepat & Hemat)" },
    { value: "gemini-3.1-flash-lite-preview", label: "gemini-3.1-flash-lite-preview" },
    { value: "gemini-3.6-flash", label: "gemini-3.6-flash (Seimbang)" },
    { value: "gemini-3.8-flash", label: "gemini-3.8-flash (Terbaru)" },
    { value: "gemini-2.5-flash-lite", label: "gemini-2.5-flash-lite" },
    { value: "gemini-2.5-pro", label: "gemini-2.5-pro" },
    { value: "__custom__", label: "Custom model ID..." },
  ];

  function findLeafByText(root, regex) {
    return Array.from(root.querySelectorAll("*")).find(
      (el) => el.children.length === 0 && regex.test((el.textContent || "").trim())
    );
  }

  function findLLMProviderCard() {
    const marker = findLeafByText(document.body, /^llm provider$/i);
    if (!marker) return null;
    let card = marker.parentElement;
    while (card && card !== document.body) {
      if (card.parentElement && card.parentElement.id === "settings-panel") {
        return card;
      }
      if (/card|panel-box|control-card|section/i.test(card.className || "")) {
        return card;
      }
      card = card.parentElement;
    }
    return marker.parentElement ? marker.parentElement.parentElement : null;
  }

  function getApi() {
    const api = window.pywebview && window.pywebview.api;
    if (api && typeof api.get_gemini_config === "function") {
      return api;
    }
    return null;
  }

  function buildCard() {
    const card = document.createElement("div");
    card.id = "vt-gemini-settings-card";
    card.className = "vt-gemini-card";

    card.innerHTML = `
      <div class="vt-gemini-header" id="vt-gemini-toggle-header" title="Klik untuk buka/tutup pengaturan Gemini">
        <div class="vt-gemini-title-wrap">
          <div class="vt-gemini-title">Gemini API &amp; Model</div>
          <div class="vt-gemini-sub" id="vt-gemini-summary">Memuat konfigurasi...</div>
        </div>
        <div class="vt-gemini-chevron" aria-hidden="true">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
            <polyline points="6 9 12 15 18 9"></polyline>
          </svg>
        </div>
      </div>

      <div class="vt-gemini-body">
        <div class="vt-gemini-field">
          <label class="vt-gemini-label" for="vt-gemini-apikey">Google Gemini API Key</label>
          <div class="vt-gemini-input-row">
            <input
              type="password"
              id="vt-gemini-apikey"
              name="vt_gemini_api_key_field"
              class="vt-gemini-input"
              placeholder="AIzaSy... (kosongkan jika tetap)"
              autocomplete="new-password"
              spellcheck="false"
            />
            <button type="button" id="vt-gemini-eye" class="vt-gemini-eye-btn" title="Tampilkan / Sembunyikan API Key">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
                <circle cx="12" cy="12" r="3"></circle>
              </svg>
            </button>
          </div>
        </div>

        <div class="vt-gemini-field">
          <label class="vt-gemini-label" for="vt-gemini-model-select">Model Gemini</label>
          <select id="vt-gemini-model-select" class="vt-gemini-select"></select>
          <input
            type="text"
            id="vt-gemini-model-custom"
            class="vt-gemini-input"
            placeholder="Contoh: gemini-3.5-flash-lite"
            style="display:none; margin-top:4px;"
            spellcheck="false"
          />
        </div>

        <div class="vt-gemini-actions">
          <button type="button" id="vt-gemini-save" class="vt-gemini-save-btn">Simpan</button>
          <button type="button" id="vt-gemini-test" class="vt-gemini-test-btn">Tes</button>
        </div>

        <div class="vt-gemini-status" id="vt-gemini-status"></div>
      </div>
    `;
    return card;
  }

  function init(attempt = 0) {
    if (document.getElementById("vt-gemini-settings-card")) return;

    const llmCard = findLLMProviderCard();
    if (!llmCard || !llmCard.parentElement) {
      if (attempt < 30) {
        setTimeout(() => init(attempt + 1), 150);
      }
      return;
    }

    const card = buildCard();
    llmCard.insertAdjacentElement("afterend", card);

    const header = card.querySelector("#vt-gemini-toggle-header");
    const summaryEl = card.querySelector("#vt-gemini-summary");
    const keyInput = card.querySelector("#vt-gemini-apikey");
    const eyeBtn = card.querySelector("#vt-gemini-eye");
    const modelSelect = card.querySelector("#vt-gemini-model-select");
    const customInput = card.querySelector("#vt-gemini-model-custom");
    const saveBtn = card.querySelector("#vt-gemini-save");
    const testBtn = card.querySelector("#vt-gemini-test");
    const statusEl = card.querySelector("#vt-gemini-status");

    PRESET_MODELS.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.value;
      opt.textContent = m.label;
      modelSelect.appendChild(opt);
    });

    header.addEventListener("click", () => {
      card.classList.toggle("is-collapsed");
    });

    eyeBtn.addEventListener("click", () => {
      keyInput.type = keyInput.type === "password" ? "text" : "password";
    });

    modelSelect.addEventListener("change", () => {
      const isCustom = modelSelect.value === "__custom__";
      customInput.style.display = isCustom ? "block" : "none";
      if (isCustom) customInput.focus();
    });

    function setStatus(text, type = "") {
      statusEl.textContent = text;
      statusEl.className = "vt-gemini-status is-visible" + (type ? ` is-${type}` : "");
    }

    function applyConfigToUI(cfg) {
      if (!cfg) return;
      const model = cfg.gemini_model || "gemini-3.5-flash-lite";
      const hasPreset = PRESET_MODELS.some((m) => m.value === model && m.value !== "__custom__");
      if (hasPreset) {
        modelSelect.value = model;
        customInput.style.display = "none";
      } else {
        modelSelect.value = "__custom__";
        customInput.value = model;
        customInput.style.display = "block";
      }

      if (cfg.has_api_key) {
        keyInput.placeholder = `Tersimpan (${cfg.masked_key})`;
        summaryEl.textContent = `${model} · Key aktif`;
        summaryEl.classList.add("is-ready");
      } else {
        keyInput.placeholder = "AIzaSy... (belum diatur)";
        summaryEl.textContent = `${model} · Key kosong`;
        summaryEl.classList.remove("is-ready");
      }
    }

    let initialLoaded = false;
    async function syncInitialConfig() {
      if (initialLoaded) return true;
      const api = getApi();
      if (!api) return false;
      initialLoaded = true;
      try {
        const cfg = await api.get_gemini_config();
        applyConfigToUI(cfg);
        if (cfg && cfg.has_api_key) {
          card.classList.add("is-collapsed");
        }
      } catch (err) {
        summaryEl.textContent = "Gagal memuat status Gemini";
      }
      return true;
    }

    window.addEventListener("pywebviewready", () => {
      syncInitialConfig();
    });

    const pollTimer = setInterval(async () => {
      if (await syncInitialConfig()) {
        clearInterval(pollTimer);
      }
    }, 250);
    syncInitialConfig();

    saveBtn.addEventListener("click", async () => {
      const api = getApi();
      if (!api) {
        setStatus("Backend PyWebView belum siap, coba beberapa detik lagi.", "err");
        return;
      }

      const chosenModel =
        modelSelect.value === "__custom__"
          ? customInput.value.trim()
          : modelSelect.value;

      if (!chosenModel) {
        setStatus("Nama model Gemini tidak boleh kosong.", "err");
        return;
      }

      const typedKey = keyInput.value.trim();
      saveBtn.disabled = true;
      saveBtn.textContent = "Menyimpan...";
      try {
        const res = await api.set_gemini_config(
          typedKey !== "" ? typedKey : null,
          chosenModel,
          true
        );
        keyInput.value = "";
        applyConfigToUI(res);
        setStatus(`Tersimpan ke .env (${res.gemini_model}).`, "ok");
      } catch (err) {
        setStatus(`Gagal menyimpan: ${err}`, "err");
      } finally {
        saveBtn.disabled = false;
        saveBtn.textContent = "Simpan";
      }
    });

    testBtn.addEventListener("click", async () => {
      const api = getApi();
      if (!api) {
        setStatus("Backend PyWebView belum siap, coba beberapa detik lagi.", "err");
        return;
      }

      testBtn.disabled = true;
      testBtn.textContent = "Menguji...";
      setStatus("Menghubungi Google Gemini...", "");
      try {
        const res = await api.test_gemini_connection();
        if (res && res.ok) {
          setStatus(`✓ ${res.message}`, "ok");
        } else {
          setStatus(`✕ ${(res && res.message) || "Koneksi gagal"}`, "err");
        }
      } catch (err) {
        setStatus(`✕ Error: ${err}`, "err");
      } finally {
        testBtn.disabled = false;
        testBtn.textContent = "Tes";
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => init(0));
  } else {
    init(0);
  }
})();
