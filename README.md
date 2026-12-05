# VTuber AI Assistant (Jane / Jian)

Asisten VTuber 2D/Live2D lokal berbasis **Python** + **pywebview**. Pipeline hibrida
**STT (Silero VAD + Faster-Whisper)** → **LLM hibrida** → **TTS** dengan *sentence-level
streaming*, interupsi (barge-in), subtitle **bilingual Jepang + Indonesia santai**,
ekspresi avatar, memori jangka panjang, dan *screen awareness*.

- **LLM hibrida (`core/llm.py`, `CharacterBrain`)**: **Google AI Studio (`google-genai`, Gemini)** sebagai otak utama dengan **output bilingual 1-pass** `[tag] Bahasa Jepang || Bahasa Indonesia santai`, **fallback otomatis ke Ollama lokal (`jane-doe-jp`)** bila `429`/`RESOURCE_EXHAUSTED`, timeout, key tidak valid, atau offline. `LLM_PROVIDER=hybrid|gemini|ollama`.
- **TTS (`core/voice.py`, `AnimeVoicePipeline`)**: **GPT-SoVITS** (HTTP server `:9880`, `/tts`, JP), **VOICEVOX**, atau **Piper** + opsional **RVC v2 ONNX (GPU CUDA)**; `TTS_ENGINE=gpt-sovits` default; **suara memakai teks Jepang**, tidak menunggu terjemahan. RVC dilewati otomatis untuk GPT-SoVITS.
- **Subtitle**: `[tag] JP || ID` dari Gemini, atau `_translate_ja_to_id_async` paralel dengan sintesis (Ollama `jane-translator`) untuk output Ollama; **tanpa menambah jeda suara**; `SHOW_DUAL_SUBTITLE`.
- **Avatar**: Live2D (Cubism) atau 2D Canvas fallback; 15 tag emosi; RMS lip-sync real-time; `CHARACTER_NAME`.
- **STT**: Silero VAD + Faster-Whisper (CPU); `STT_LANGUAGE`.
- **UI**: Floating transparent window; HUD (`Siap`/`Bicara...`/...); system tray; global hotkeys; Push-to-Talk.
- **Memori**: SQLite lokal `data/companion_memory.db`.
- **Vision**: tangkap layar on-demand (`ENABLE_VISION`, model vision Ollama).

---

## 1. Prasyarat

- **Windows 10/11** (utama; juga Linux/macOS untuk UI WebView), **Python 3.13+**.
- **GPU opsional**: CUDA 12 + cuDNN untuk RVC (`onnxruntime-gpu`); tanpa GPU otomatis CPU.
- **Microsoft Edge WebView2 Runtime** (Windows, untuk pywebview).
- **Ollama** (service lokal; *PC Server* `http://127.0.0.1:11434`): model **`jane-doe-jp`** + **`jane-translator`** + `gemma2:2b`.
- **GPT-SoVITS** server lokal/terpisah pada `http://127.0.0.1:9880` (`/tts`), dengan **audio referensi** `models/gpt_sovits/jane_doe_ref.wav`.
  - Di sisi **GPT-SoVITS server**: pastikan model/weight valid; **`is_half=false`** untuk CPU, atau `device=cuda` + `is_half=true` untuk GPU CUDA; restart server.
- (Alternatif TTS: **VOICEVOX** `:50021`, atau **Piper** `bin/piper/piper.exe` + model `.onnx`.)
- `pip install google-genai` (sudah di `requirements.txt`).

---

## 2. Instalasi

```cmd
git clone <repo> vtuber-assistant
cd vtuber-assistant

python -m venv .venv
.venv\Scripts\activate.bat            :: CMD
:: PowerShell: .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
pip install google-genai
```

### Ollama (PC Server / lokal)

```bash
ollama pull gemma2:2b
ollama create jane-doe-jp    -f Modelfile
ollama create jane-translator -f Modelfile.translator
ollama list                  # pastikan keduanya ada (tidak `models: []`)
```

### GPT-SoVITS

- Jalankan server **GPT-SoVITS** terpisah di `:9880` (`/tts`).
- Copy audio referensi ke `models/gpt_sovits/jane_doe_ref.wav` (`.wav`, `.ckpt`, `.pth` di-*gitignore*).
- Sesuaikan `GPT_SOVITS_REF_TEXT`, `GPT_SOVITS_REF_LANG`, `GPT_SOVITS_TEXT_LANG=ja`, `GPT_SOVITS_SPEED`.
- Set `is_half=false` (CPU) / CUDA FP16 (GPU), lalu **restart** server.

### Konfigurasi `.env`

```cmd
copy .env.example .env
:: edit .env
```

---

## 3. Konfigurasi `.env`

Salin `.env.example` → `.env`. (Jangan commit `.env`.)

### LLM hibrida (Google AI Studio + Ollama)

| Variabel | Default | Keterangan |
|---|---|---|
| `LLM_PROVIDER` | `hybrid` | `hybrid` = Gemini dulu + fallback Ollama; `gemini` = hanya Gemini; `ollama` = hanya Ollama lokal. |
| `GEMINI_API_KEY` | *(kosong)* | Google AI Studio API key. Kosong = langsung Ollama. |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | Model Gemini. |
| `GEMINI_TIMEOUT` | `8.0` | Timeout (detik), incl. `asyncio.wait_for` chunk pertama. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Server Ollama. |
| `OLLAMA_MODEL` | `jane-doe-jp` | Model Ollama lokal (fallback). |
| `OLLAMA_VISION_MODEL` | *(kosong)* | Model vision untuk `ENABLE_VISION`. |
| `USE_MODELFILE_SYSTEM` | `true` | `SYSTEM` bawaan `Modelfile`. |
| `JIAN_SYSTEM_PROMPT` | *(kosong)* | Override system prompt (`USE_MODELFILE_SYSTEM=false`). |
| `LLM_TIMEOUT` | `30.0` | Timeout HTTP Ollama (detik). |
| `MAX_HISTORY_TURNS` | `10` | Sliding window pasangan user+assistant (`deque`). Riwayat Jepang + tag emosi. |

### Subtitle (JP → ID santai, paralel TTS)

| Variabel | Default | Keterangan |
|---|---|---|
| `CHARACTER_NAME` | `Jane` | Label pembicara subtitle. |
| `SUBTITLE_TRANSLATOR` | `ollama` | `ollama` aktif; `none`/`off` nonaktif. |
| `OLLAMA_TRANSLATOR_MODEL` | `jane-translator` | Model penerjemah (`Modelfile.translator`). |
| `SUBTITLE_TRANSLATE_TIMEOUT` | `4.0` | Timeout terjemahan; melewati → teks asli; tidak memblokir suara. |
| `OLLAMA_TRANSLATOR_BASE_URL` | *(kosong → OLLAMA_BASE_URL)* | Server penerjemah. |
| `SHOW_DUAL_SUBTITLE` | `false` | `true` = `id_text\n(jp_text)`; `false` = `id_text`. |

### STT

| Variabel | Default | Keterangan |
|---|---|---|
| `STT_LANGUAGE` | `id` | Bahasa transkripsi Whisper. |
| `WHISPER_MODEL_SIZE` | `base` | `tiny|base|small|medium|large-v2`. |
| `STT_DEVICE` | `cpu` | Device Whisper. |
| `STT_COMPUTE_TYPE` | `int8` | Tipe komputasi. |
| `STT_CPU_THREADS` | `4` | Thread CPU. |
| `VAD_THRESHOLD` | `0.5` | Ambang VAD Silero. |
| `SILENCE_TIMEOUT` | `0.7` | Keheningan sebelum berhenti rekam. |
| `PRE_SPEECH_BUFFER_SEC` | `0.3` | Buffer pra-suara. |
| `MIC_DEVICE_INDEX` | `-1` | Indeks mic (`-1` = default). |
| `AUDIO_SAMPLE_RATE` | `16000` | 16 kHz. |
| `AUDIO_CHUNK_SIZE` | `512` | Chunk 32 ms. |

### TTS & RVC

| Variabel | Default | Keterangan |
|---|---|---|
| `TTS_ENGINE` | `gpt-sovits` | `gpt-sovits|voicevox|piper`. |
| `GPT_SOVITS_URL` | `http://127.0.0.1:9880` | Server GPT-SoVITS. |
| `GPT_SOVITS_REF_AUDIO` | `models/gpt_sovits/jane_doe_ref.wav` | Audio referensi. |
| `GPT_SOVITS_REF_TEXT` | `ふふっ、そんな顔をしてどうしたの？ 隠し事なら、私にはお見通しよ。` | Teks referensi. |
| `GPT_SOVITS_REF_LANG` | `ja` | Bahasa referensi. |
| `GPT_SOVITS_TEXT_LANG` | `ja` | Bahasa teks ucapan. |
| `GPT_SOVITS_SPEED` | `0.95` | Kecepatan. |
| `VOICEVOX_URL` | `http://127.0.0.1:50021` | VOICEVOX. |
| `VOICEVOX_SPEAKER` | `3` | Speaker VOICEVOX. |
| `VOICEVOX_SPEED` | `1.0` | Kecepatan. |
| `VOICEVOX_INTONATION` | `1.0` | Intonasi. |
| `PIPER_EXE_PATH` | `bin/piper/piper.exe` | Binary Piper. |
| `PIPER_MODEL_PATH` | `models/piper/id_ID-news_tts-medium.onnx` | Model Piper. |
| `PIPER_LENGTH_SCALE` | `1.0` | Kecepatan Piper. |
| `AUDIO_OUTPUT_DEVICE` | *(kosong)* | Output device. |
| `USE_RVC` | `false` | RVC ONNX (dilewati jika `gpt-sovits`). |
| `RVC_MODEL_PATH` | `models/rvc/karakter.onnx` | RVC. |
| `RVC_HUBERT_PATH` | `models/rvc/hubert_base.onnx` | HuBERT/ContentVec. |
| `RVC_RMVPE_PATH` | `models/rvc/rmvpe.onnx` | RMVPE. |
| `RVC_PITCH_SHIFT` | `0.0` | Semitone. |
| `RVC_SAMPLE_RATE` | `40000` | Sample rate RVC. |

### Interupsi, UI, Tahap 7

| Variabel | Default | Keterangan |
|---|---|---|
| `ENABLE_VOICE_BARGE_IN` / `BARGE_IN` | `false` | Voice barge-in. |
| `BARGE_IN_ENERGY_THRESHOLD` | `0.02` | RMS. |
| `BARGE_IN_VAD_THRESHOLD` | `0.6` | VAD. |
| `WINDOW_WIDTH` / `WINDOW_HEIGHT` | `380` / `520` | Ukuran jendela. |
| `WINDOW_ALWAYS_ON_TOP` | `true` | Selalu di atas. |
| `AVATAR_MODEL_PATH` | `resources/web/model/jian.model3.json` | Live2D `.model3.json`; kosong = 2D Canvas. |
| `ENABLE_CURSOR_TRACKING` | `true` | Mata/kepala ikut kursor. |
| `HOTKEY_TOGGLE_MUTE` | `alt+m` | Toggle mute. |
| `HOTKEY_STOP_SPEAKING` | `alt+s` | Stop suara. |
| `HOTKEY_TOGGLE_WINDOW` | `alt+h` | Tampilkan/sembunyikan. |
| `PTT_MODE` | `false` | Push-to-Talk. |
| `PTT_HOTKEY` | `alt+space` | Tombol PTT. |
| `ENABLE_LONG_TERM_MEMORY` | `true` | SQLite memori. |
| `ENABLE_VISION` | `false` | Screen awareness. |

---

## 4. Menjalankan

```cmd
python main.py
python main.py --text-only      :: ketik terminal, tanpa mikrofon/STT
python main.py --debug          :: DevTools + log DEBUG
```

Atau tanpa aktivasi venv: `.venv\Scripts\python.exe main.py`.

**CLI `--text-only`**: di terminal ketik; `keluar` / `exit` / `quit` untuk keluar.

**HUD**: `Siap`, `Bicara...`, `Mendengarkan...`, `Berpikir...`, `Mic Muted`, `Memuat model...`.

**Kontrol**:
- Tombol HUD **Stop Suara** / `stop_speaking()`; **Mic Aktif** / **Mic Muted** / `toggle_mute()`.
- **Barge-in** (opsional): ucapan saat `Bicara...` memotong.
- **Hotkeys**: `Alt+M`, `Alt+S`, `Alt+H`, PTT `Alt+Space`.
- **Tray**: tray icon; keluar `close_app()`.

**Sentence-level streaming**: `[tag] kalimat` per kalimat; TTS kalimat pertama langsung; `interrupt_event` membatalkan LLM, mengosongkan antrean, `sd.stop()`, `setMouthOpen(0)`, emosi `netral`, HUD `Siap`.

---

## 5. Output bilingual & terjemahan subtitle

### 1-pass Gemini
Setiap baris: `[tag] bahasa Jepang || bahasa Indonesia santai`.
- Tag emosi 15 kanonik: `netral, senang, malu, cinta, sapa, pikir, sombong, melet, cemberut, kesal, marah, suram, nangis, kaget, mimisan`.
- **Sisi Jepang** untuk GPT-SoVITS: tanpa romaji/emoji/Markdown/narasi kurung.
- **Sisi Indonesia**: santai aku-kamu, `nggak/udah/banget/sih/deh/ya`, bukan `Anda/Saya/Tidak/Sudah`.
- `BilingualSegmentParser`: **tidak memisah pada `。！？` bila `||` belum muncul**; tunggu akhir kalimat Indonesia (`.!?`/`\n`).
- `thinking_budget=0`, `temperature=0.8`, `top_p=0.9`, `max_output_tokens=240`, safety `BLOCK_ONLY_HIGH`.
- **Riwayat**: hanya Jepang + tag emosi (buang `|| id`); aman berpindah Gemini→Ollama.

### `_speak_segment` (`main.py`)
- **Kasus 1 `||`**: `jp || id`; TTS hanya `jp_text`; **tanpa `_translate_ja_to_id_async`**.
- **Kasus 2 tanpa `||`**: `asyncio.to_thread(voice.synthesize, jp)` + `asyncio.create_task(_translate_ja_to_id_async(jp))` via `asyncio.gather`.
- **Subtitle satu kali** sebelum `play_audio`, `await asyncio.sleep(0.06)`, lalu `play_audio` + lip-sync. `subtitle_text = id\n(jp)` bila `SHOW_DUAL_SUBTITLE=true`, else `id`. Suara tidak ditunda terjemahan.
- Fallback Ollama `jane-translator` untuk Kasus 2 (timeout `SUBTITLE_TRANSLATE_TIMEOUT`, kembali teks asli; `SUBTITLE_TRANSLATOR=none` mematikan).

### GPT-SoVITS
`TTS_ENGINE=gpt-sovits`, server `{GPT_SOVITS_URL}/tts`, `text_lang=ja`, `ref_audio_path`, `prompt_text`, `prompt_lang`, `text_split_method=cut0`, `speed_factor`, `media_type=wav`, `streaming_mode=false`. RVC dilewati. Detail: `core/voice.py`.

---

## 6. Struktur proyek

```
main.py                 # entry point, orkestrator thread-safe + asyncio; `_speak_segment`
core/
  llm.py                # CharacterBrain; hybrid Gemini+Ollama; StreamingSegmentParser; BilingualSegmentParser; tag emosi; memori
  voice.py              # AnimeVoicePipeline; GPT-SoVITS/VOICEVOX/Piper; RVC ONNX; playback RMS lip-sync; stop
  stt.py                # LocalEar; Silero VAD + Faster-Whisper; listen()
  avatar.py             # AvatarController; Python->JS bridge; subtitle; ekspresi; lip-sync; HUD
  memory.py             # CompanionMemory (SQLite)
  vision.py             # tangkap layar base64; is_vision_request
  paths.py              # get_base_dir/get_env_path/resolve_path (script & exe frozen)
ui/
  app_window.py         # DesktopAppWindow; JsApiBridge; transparent window; static server
  tray.py               # system tray
  hotkeys.py            # global hotkeys; PTT
resources/web/          # index.html; avatar.js; Live2D (`model/*.model3.json`)
models/
  gpt_sovits/           # jane_doe_ref.wav (gitignored); .gitkeep
  piper/  rvc/          # aset (gitignored)
bin/piper/              # piper.exe + DLL (gitignored)
data/                   # companion_memory.db
tests/                  # test_stage*.py; test_bilingual_pipeline.py
Modelfile               # Ollama `jane-doe-jp`
Modelfile.translator    # Ollama `jane-translator`
build_exe.py            # PyInstaller; hidden-import google.genai; aset
build/ dist/            # output build
.env.example .env
requirements.txt
```

### Arsitektur threading
- **Main thread**: pywebview GUI (`DesktopAppWindow`, WebView2).
- **Background daemon**: `asyncio.run` (`vtuber-orchestrator`); producer (LLM streaming) + consumer (TTS/playback); blocking TTS di `asyncio.to_thread`; terjemahan subtitle paralel; `queue.Queue`; `interrupt_event`.
- **Barge-in** thread daemon.

---

## 7. Testing

Tidak perlu server live; stub/mock:

```cmd
python tests\test_stage6_e2e.py
python tests\test_bilingual_pipeline.py
python tests\test_stage7_features.py
python -m pytest tests\         :: jika pytest terinstall
```

---

## 8. Build `.exe` (PyInstaller)

```cmd
pip install pyinstaller
python build_exe.py
```

`--onedir`, `--noconsole`; hidden-import termasuk `google`, `google.genai`, `google.genai.types`, `core.*`, `ui.*`, `webview`, `onnxruntime`, `httpx`, `pydantic`, `sounddevice`, `faster_whisper`, `pystray`, `PIL`, `mss`, `sqlite3`, dll; `--collect-all`. `models/*`, `bin/piper`, `.env` tidak di-bundle. Lihat `build_exe.py` + `README_DEPLOY.txt`. Copy `.env.example`→`.env`; salin aset; `Modelfile*` + `ollama create ...` di PC Server; server GPT-SoVITS `:9880`.

---

## 9. Troubleshooting

- **`Attempted to access streaming response content, without having called read()`**: `httpx.ResponseNotRead` dari `e.response.text` pada streaming. Di versi sekarang `_stream_ollama` melakukan `await resp.aread()` sebelum `raise_for_status()` + `_safe_response_text`. Pesan asli biasanya `404 model 'jane-doe-jp' not found`.
- **Ollama `models: []` / 404**: server Ollama hidup tapi model kosong/belum dibuat. `ollama pull gemma2:2b`; `ollama create jane-doe-jp -f Modelfile`; `ollama create jane-translator -f Modelfile.translator`; periksa `OLLAMA_MODEL`, `OLLAMA_TRANSLATOR_MODEL`, `OLLAMA_BASE_URL`. (`jane-translator` hilang → terjemahan subtitle diam-diam kembali ke teks asli.)
- **GPT-SoVITS `TTS HTTP 400 ... tts failed` + `torch.FloatTensor` vs `torch.HalfTensor` (`weight ... MKLDNN`)**: error **di dalam server GPT-SoVITS**, bukan `main.py`. Bobot FP16 vs input FP32. `is_half=false` + `device=cpu`, atau `device=cuda` + `is_half=true` + CUDA/cuDNN; pastikan model/ref audio valid; **restart** server; periksa `GPT_SOVITS_URL=http://127.0.0.1:9880`; `GPT_SOVITS_REF_AUDIO` ada di server; `GPT_SOVITS_REF_TEXT` cocok.
- **GPT-SoVITS "langsung jalan" di satu PC tapi di PC lain beda**: backend **server + konfigurasi**, bukan file lokal. `is_ready=True` untuk `gpt-sovits`. Di PC lain, jalankan GPT-SoVITS `:9880`, copy `jane_doe_ref.wav`, set `.env` `TTS_ENGINE`, `GPT_SOVITS_URL`, `GPT_SOVITS_REF_AUDIO`, `GPT_SOVITS_REF_TEXT`, `GPT_SOVITS_*`. Jika `TTS_ENGINE=voicevox|piper` → bukan GPT-SoVITS. Konfigurasi PC lain tidak ikut `.env` mesin ini.
- **Gemini tidak dipakai / fallback Ollama**: `GEMINI_API_KEY` kosong / `LLM_PROVIDER=ollama`; `google-genai` terpasang; model `GEMINI_MODEL`; timeout; 429.
- **STT bermasalah**: `STT_LANGUAGE`, `MIC_DEVICE_INDEX`, `VAD_THRESHOLD`, `SILENCE_TIMEOUT`, `WHISPER_MODEL_SIZE`, `STT_DEVICE=cpu`, `STT_COMPUTE_TYPE=int8`.
- **RVC tidak aktif**: `USE_RVC=true`; file `RVC_*`; CUDA; **otomatis dilewati** `gpt-sovits`; fallback dasar.
- **Subtitle**: `CHARACTER_NAME`, `SUBTITLE_TRANSLATOR`, `SHOW_DUAL_SUBTITLE`, `SUBTITLE_TRANSLATE_TIMEOUT`, `OLLAMA_TRANSLATOR_MODEL`.
- **PowerShell `.venv`**: `.venv\Scripts\Activate.ps1` (bukan `activate.bat`); `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`; atau `.venv\Scripts\python.exe`.
