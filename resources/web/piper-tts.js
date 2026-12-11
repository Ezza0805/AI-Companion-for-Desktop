(() => {
  "use strict";

  const STORAGE_TTS = "vtuber_tts_engine_choice";

  function findLeafByText(root, regex) {
    return Array.from(root.querySelectorAll("*")).find(
      (el) => el.children.length === 0 && regex.test((el.textContent || "").trim())
    );
  }

  function getApi() {
    const api = window.pywebview && window.pywebview.api;
    if (api && typeof api.get_piper_onnx_status === "function") return api;
    return null;
  }

  function init(attempt = 0) {
    if (document.getElementById("vt-btn-tts-piper")) return;

    const ttsLabel = findLeafByText(document.body, /^tts engine$/i);
    if (!ttsLabel) {
      if (attempt < 30) setTimeout(() => init(attempt + 1), 150);
      return;
    }

    let card = ttsLabel.parentElement;
    while (card && card !== document.body) {
      if (card.querySelectorAll("button").length >= 2) break;
      card = card.parentElement;
    }
    if (!card || card === document.body) return;

    const btns = Array.from(card.querySelectorAll("button"));
    const gptBtn = btns.find((b) => /gpt-sovits/i.test((b.textContent || "").trim()));
    const subBtn = btns.find((b) => /subtitle/i.test((b.textContent || "").trim()));
    if (!gptBtn || !subBtn || !gptBtn.parentElement) return;

    const toggleRow = gptBtn.parentElement;
    toggleRow.classList.add("vt-tts-3col-row");
    gptBtn.dataset.vtTtsRole = "gpt";
    subBtn.dataset.vtTtsRole = "sub";

    const statusTextEl =
      Array.from(card.querySelectorAll("*")).find(
        (el) =>
          el !== ttsLabel &&
          el.children.length === 0 &&
          /(gpt-sovits|subtitle|piper)/i.test((el.textContent || "").trim()) &&
          !toggleRow.contains(el)
      ) || null;

    const piperBtn = document.createElement("button");
    piperBtn.type = "button";
    piperBtn.id = "vt-btn-tts-piper";
    piperBtn.className = subBtn.className.replace(/active/g, "").trim();
    piperBtn.textContent = "Piper";
    toggleRow.insertBefore(piperBtn, subBtn);

    const subpanel = document.createElement("div");
    subpanel.className = "vt-piper-subpanel";
    subpanel.innerHTML = `
      <div class="vt-piper-row">
        <select id="vt-piper-model-select" class="vt-piper-select"></select>
      </div>
      <div class="vt-piper-actions">
        <button type="button" id="vt-piper-dl-btn" class="vt-piper-dl-btn">Unduh Model ONNX</button>
        <button type="button" id="vt-piper-test-btn" class="vt-piper-test-btn">Tes</button>
      </div>
      <div id="vt-piper-msg" class="vt-piper-msg">Memindai model di models/piper...</div>
    `;
    card.appendChild(subpanel);

    const modelSelect = subpanel.querySelector("#vt-piper-model-select");
    const dlBtn = subpanel.querySelector("#vt-piper-dl-btn");
    const testBtn = subpanel.querySelector("#vt-piper-test-btn");
    const msgEl = subpanel.querySelector("#vt-piper-msg");

    function renderStatus(st) {
      if (!st) return;
      modelSelect.innerHTML = "";
      (st.options || []).forEach((opt) => {
        const el = document.createElement("option");
        el.value = opt.id;
        el.textContent = (opt.ready ? "✓ " : "↓ ") + opt.label;
        modelSelect.appendChild(el);
      });
      if (st.selected_model) {
        modelSelect.value = st.selected_model;
      }

      if (st.missing_json) {
        dlBtn.textContent = "File .onnx.json Kurang";
        dlBtn.classList.remove("is-ready");
        msgEl.textContent = "Piper butuh file .onnx.json dengan nama sama di folder models/piper.";
      } else if (st.ready) {
        dlBtn.textContent = "✓ Model ONNX Siap";
        dlBtn.classList.add("is-ready");
        msgEl.textContent =
          st.lang === "ja"
            ? "Aktif (JP) — membaca teks Jepang via ONNX."
            : "Aktif (ID) — membaca terjemahan Indonesia via Piper.";
      } else {
        dlBtn.textContent = "Unduh ke models/piper";
        dlBtn.classList.remove("is-ready");
        msgEl.textContent = "Belum ada di models/piper. Klik Unduh (~63–88MB).";
      }
    }

    async function syncBackend(usePiper) {
      const api = getApi();
      if (!api) return;
      try {
        const res = await api.set_tts_piper_mode(usePiper);
        if (res && res.status) renderStatus(res.status);
      } catch (_) {}
    }

    function activatePiperVisual() {
      document.body.classList.add("vt-tts-piper-active");
      piperBtn.classList.add("active");
      subpanel.classList.add("is-open");
      if (statusTextEl) statusTextEl.textContent = "Piper ONNX active";
      localStorage.setItem(STORAGE_TTS, "piper");
      syncBackend(true);
    }

    piperBtn.addEventListener("click", () => {
      if (subBtn.classList.contains("active")) {
        gptBtn.click();
      }
      activatePiperVisual();
    });

    gptBtn.addEventListener("click", () => {
      document.body.classList.remove("vt-tts-piper-active");
      piperBtn.classList.remove("active");
      subpanel.classList.remove("is-open");
      localStorage.setItem(STORAGE_TTS, "gpt-sovits");
      syncBackend(false);
    });

    subBtn.addEventListener("click", () => {
      document.body.classList.remove("vt-tts-piper-active");
      piperBtn.classList.remove("active");
      subpanel.classList.remove("is-open");
      localStorage.setItem(STORAGE_TTS, "subtitle");
      syncBackend(false);
    });

    modelSelect.addEventListener("change", async () => {
      const api = getApi();
      if (!api) return;
      const st = await api.select_piper_onnx_model(modelSelect.value);
      renderStatus(st);
    });

    dlBtn.addEventListener("click", async () => {
      const api = getApi();
      if (!api) {
        msgEl.textContent = "Backend PyWebView belum siap, coba restart aplikasi.";
        return;
      }
      dlBtn.disabled = true;
      dlBtn.textContent = "Mengunduh...";
      msgEl.textContent = "Mengunduh ke models/piper, tunggu sebentar...";
      try {
        const res = await api.download_piper_onnx_model(modelSelect.value);
        if (res && res.status) renderStatus(res.status);
        if (res && res.message) msgEl.textContent = res.message;
      } catch (err) {
        msgEl.textContent = `Gagal mengunduh: ${err}`;
      } finally {
        dlBtn.disabled = false;
      }
    });

    testBtn.addEventListener("click", async () => {
      const api = getApi();
      if (!api) return;
      testBtn.disabled = true;
      testBtn.textContent = "...";
      try {
        const res = await api.test_piper_onnx_voice();
        if (res && res.ok && res.audio_b64) {
          const audio = new Audio("data:audio/wav;base64," + res.audio_b64);
          await audio.play();
          msgEl.textContent = "✓ Suara ONNX berhasil diputar.";
        } else {
          msgEl.textContent = (res && res.message) || "Gagal memutar suara tes.";
        }
      } catch (err) {
        msgEl.textContent = `Error tes suara: ${err}`;
      } finally {
        testBtn.disabled = false;
        testBtn.textContent = "Tes";
      }
    });

    const poll = setInterval(async () => {
      const api = getApi();
      if (!api) return;
      clearInterval(poll);
      try {
        const st = await api.get_piper_onnx_status();
        renderStatus(st);
        if (localStorage.getItem(STORAGE_TTS) === "piper") {
          activatePiperVisual();
        }
      } catch (_) {}
    }, 250);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => init(0));
  } else {
    init(0);
  }
})();
