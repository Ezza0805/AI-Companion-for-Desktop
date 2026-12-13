# AI-Companion-for-Desktop

Asisten VTuber 2D/Live2D lokal berbasis **Python** + **pywebview**. Pipeline hibrida
**STT (Silero VAD + Faster-Whisper)** → **LLM hibrida** → **TTS** dengan *sentence-level
streaming*, interupsi (barge-in), subtitle **bilingual Jepang + Indonesia santai**,
ekspresi avatar, memori jangka panjang, dan *screen awareness*.

- **LLM hibrida (`core/llm.py`, `CharacterBrain`)**: **Google AI Studio (`google-genai`, Gemini)** sebagai otak utama dengan **output bilingual 1-pass** `[tag] Bahasa Jepang || Bahasa Indonesia santai`, **fallback otomatis ke Ollama lokal (`jane-doe-jp`)** bila `429`/`RESOURCE_EXHAUSTED`, timeout, key tidak valid, atau offline. `LLM_PROVIDER=hybrid|gemini|ollama`.
- **TTS (`core/voice.py`, `AnimeVoicePipeline`)**: **GPT-SoVITS** (HTTP `:9880`, `/tts`, JP), **VOICEVOX**, atau **Piper** + opsional **RVC v2 ONNX (GPU CUDA)**; `TTS_ENGINE=gpt-sovits` default; **suara memakai teks Jepang**, tidak menunggu terjemahan; RVC dilewati otomatis untuk GPT-SoVITS.
- **Subtitle**: `[tag] JP || ID` dari Gemini, atau `_translate_ja_to_id_async` paralel dengan sintesis (Ollama `jane-translator`); **tanpa menambah jeda suara**; `SHOW_DUAL_SUBTITLE`.
- **Avatar**: Live2D (Cubism) atau 2D Canvas; 15 tag emosi; RMS lip-sync; `CHARACTER_NAME`.
- **STT**: Silero VAD + Faster-Whisper (CPU); `STT_LANGUAGE`.
- **UI**: transparent window; HUD; system tray; global hotkeys; Push-to-Talk.
- **Memori**: SQLite `data/companion_memory.db`.
- **Vision**: tangkap layar on-demand (`ENABLE_VISION`, model vision Ollama).

## 1. Prasyarat
- **Windows 10/11** (+ **Microsoft Edge WebView2 Runtime**), **Python 3.13+**; GPU CUDA 12 + cuDNN opsional (RVC), CPU fallback.
- **Ollama** `http://127.0.0.1:11434`; `gemma2:2b`, `jane-doe-jp`, `jane-translator`.
- **GPT-SoVITS** server terpisah `http://127.0.0.1:9880` (`/tts`) + `models/gpt_sovits/jane_doe_ref.wav`; `is_half=false` (CPU) / `device=cuda`+`is_half=true` (GPU); restart. (Alternatif: VOICEVOX `:50021`, Piper `bin/piper/piper.exe`.)
- `google-genai` (`requirements.txt`).

## 2. Instalasi
```cmd
cd vtuber-assistant
python -m venv .venv
.venv\Scripts\activate.bat            :: CMD; PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install google-genai
```
```bash
ollama pull gemma2:2b
ollama create jane-doe-jp     -f Modelfile
ollama create jane-translator -f Modelfile.translator
ollama list
```
```cmd
copy .env.example .env
```

## 3. Konfigurasi `.env`
### Hybrid LLM
| Variabel | Default | Keterangan |
|---|---|---|
| `LLM_PROVIDER` | `hybrid` | `hybrid`=Gemini+fallback Ollama; `gemini`; `ollama`. |
| `GEMINI_API_KEY` | *(kosong)* | Google AI Studio key; kosong→Ollama. |
| `GEMINI_MODEL` | `gemini-2.5-flash-lite` | Model Gemini. |
| `GEMINI_TIMEOUT` | `8.0` | Timeout + `asyncio.wait_for` chunk pertama. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama. |
| `OLLAMA_MODEL` | `jane-doe-jp` | Ollama lokal. |
| `OLLAMA_VISION_MODEL` | *(kosong)* | Vision. |
| `USE_MODELFILE_SYSTEM` | `true` | `SYSTEM` Modelfile. |
| `JIAN_SYSTEM_PROMPT` | *(kosong)* | Override system. |
| `LLM_TIMEOUT` | `30.0` | Ollama timeout. |
| `MAX_HISTORY_TURNS` | `10` | Sliding window; riwayat Jepang + tag. |

### Subtitle (JP→ID, paralel TTS)
`CHARACTER_NAME=Jane`, `SUBTITLE_TRANSLATOR=ollama`, `OLLAMA_TRANSLATOR_MODEL=jane-translator`, `SUBTITLE_TRANSLATE_TIMEOUT=4.0`, `OLLAMA_TRANSLATOR_BASE_URL=`, `SHOW_DUAL_SUBTITLE=false`.

### STT
`STT_LANGUAGE=id`, `WHISPER_MODEL_SIZE=base`, `STT_DEVICE=cpu`, `STT_COMPUTE_TYPE=int8`, `STT_CPU_THREADS=4`, `VAD_THRESHOLD=0.5`, `SILENCE_TIMEOUT=0.7`, `PRE_SPEECH_BUFFER_SEC=0.3`, `MIC_DEVICE_INDEX=-1`, `AUDIO_SAMPLE_RATE=16000`, `AUDIO_CHUNK_SIZE=512`.

### TTS & RVC
`TTS_ENGINE=gpt-sovits`, `GPT_SOVITS_URL=http://127.0.0.1:9880`, `GPT_SOVITS_REF_AUDIO=models/gpt_sovits/jane_doe_ref.wav`, `GPT_SOVITS_REF_TEXT=...`, `GPT_SOVITS_REF_LANG=ja`, `GPT_SOVITS_TEXT_LANG=ja`, `GPT_SOVITS_SPEED=0.95`, `VOICEVOX_URL=http://127.0.0.1:50021`, `VOICEVOX_SPEAKER=3`, `VOICEVOX_SPEED=1.0`, `VOICEVOX_INTONATION=1.0`, `PIPER_EXE_PATH=bin/piper/piper.exe`, `PIPER_MODEL_PATH=models/piper/id_ID-news_tts-medium.onnx`, `PIPER_LENGTH_SCALE=1.0`, `AUDIO_OUTPUT_DEVICE=`, `USE_RVC=false`, `RVC_MODEL_PATH=models/rvc/karakter.onnx`, `RVC_HUBERT_PATH=models/rvc/hubert_base.onnx`, `RVC_RMVPE_PATH=models/rvc/rmvpe.onnx`, `RVC_PITCH_SHIFT=0.0`, `RVC_SAMPLE_RATE=40000`.

### Profil Karakter (Live2D + Ekspresi + Suara)
`CHARACTER_PROFILE=jane-doe` (default) atau `midori`; `AVATAR_MODEL_PATH=` *(kosong = ikut profil)*.
Sumber kebenaran: `config/character_profiles.json` (dimuat oleh `core/character_profiles.py`). Satu profil mengikat **model Live2D**, **mode ekspresi**, **preset suara TTS**, **system prompt LLM**, **sapaan awal**, dan **framing model** sekaligus, sehingga memilih karakter di sidebar Settings langsung menyinkronkan semuanya.

| Profil | Model | Mode ekspresi | Suara |
|---|---|---|---|
| `jane-doe` | `resources/web/models/Jane-Doe/jian.model3.json` | `model_expressions` (10 `.exp3.json`) | GPT-SoVITS `jane_doe_ref.wav`, VOICEVOX speaker 3 |
| `midori` | `resources/web/models/midori/midori.model3.json` | `parameter_blend` (8 parameter Cubism) | GPT-SoVITS `midori_ref.wav`, VOICEVOX speaker 8 |

`parameter_blend` memakai `ParamMouthForm`, `ParamEyeLSmile`, `ParamEyeRSmile`, `ParamBrowLY`, `ParamBrowRY`, `ParamBrowLAngle`, `ParamBrowRAngle`, `ParamCheek` — `ParamMouthOpenY` tidak disentuh agar lip-sync tetap akurat. Midori tidak memerlukan `.motion3.json` / `.exp3.json`.

Framing Live2D dihitung otomatis dari bounding box mesh model (sekali per model, lalu di-cache agar tidak berosilasi mengikuti animasi) terhadap ukuran stage, lalu dikalibrasi per profil lewat `framing.scale_multiplier`, `framing.offset_x`, `framing.offset_y`, `framing.anchor_x`, `framing.anchor_y`, dan `framing.fit_mode` (`contain`/`height`/`width`). Nilai ini dipakai ulang saat window di-resize maupun saat berganti karakter. `system_prompt` + `greeting` tiap profil juga diterapkan ulang ke instance LLM (Gemini + Ollama, termasuk membersihkan riwayat percakapan karakter sebelumnya) dan chat log setiap kali karakter diganti, dengan format output bilingual `||` dan 15 tag emosi kanonik tetap sama.

### Interupsi, UI, Tahap 7
`ENABLE_VOICE_BARGE_IN=false`/`BARGE_IN`, `BARGE_IN_ENERGY_THRESHOLD=0.02`, `BARGE_IN_VAD_THRESHOLD=0.6`, `WINDOW_WIDTH=380`, `WINDOW_HEIGHT=520`, `WINDOW_ALWAYS_ON_TOP=true`, `AVATAR_MODEL_PATH=` *(kosong = ikut `CHARACTER_PROFILE`)*, `ENABLE_CURSOR_TRACKING=true`, `HOTKEY_TOGGLE_MUTE=alt+m`, `HOTKEY_STOP_SPEAKING=alt+s`, `HOTKEY_TOGGLE_WINDOW=alt+h`, `PTT_MODE=false`, `PTT_HOTKEY=alt+space`, `ENABLE_LONG_TERM_MEMORY=true`, `ENABLE_VISION=false`.

Lihat `.env.example` untuk selengkapnya.

## 4. Menjalankan
```cmd
python main.py
python main.py --text-only
python main.py --debug
```
`keluar`/`exit`/`quit`. HUD `Siap`/`Bicara...`/`Mendengarkan...`/`Berpikir...`/`Mic Muted`. **Stop Suara**, **Mic**, tray, hotkeys. `interrupt_event` memotong LLM + antrean + `sd.stop()`. **Sentence-level streaming** `[tag] kalimat`. 

## 5. Output bilingual & terjemahan
Setiap baris: `[tag] Jepang || Indonesia santai`. Tag 15 kanonik. Jepang tanpa romaji/emoji/Markdown/narasi kurung; Indonesia aku-kamu. `BilingualSegmentParser`: **tidak pisah `。！？` bila `||` belum muncul**; tunggu `.!?`/`\n` di sisi Indonesia. `thinking_budget=0`, `temperature=0.8`, `top_p=0.9`, `max_output_tokens=240`, safety `BLOCK_ONLY_HIGH`. Riwayat Jepang + tag (buang `|| id`). Ollama mode pakai `StreamingSegmentParser`.

**`_speak_segment`**: Kasus1 `||`→TTS `jp_text`, **tanpa `_translate_ja_to_id_async`**; Kasus2 `asyncio.to_thread(voice.synthesize,jp)`+`asyncio.create_task(_translate_ja_to_id_async)`→`asyncio.gather`. `subtitle_text=id\n(jp)` bila `SHOW_DUAL_SUBTITLE`, else `id`. `show_subtitle` satu kali + `asyncio.sleep(0.06)` + `play_audio`. Suara TTS tidak ditunda. `_translate_ja_to_id_async` Ollama `jane-translator`, timeout, fallback teks asli.

**GPT-SoVITS**: `{GPT_SOVITS_URL}/tts`, `text_lang=ja`, `ref_audio_path`, `prompt_text`, `prompt_lang`, `cut0`, `speed_factor`, `wav`, `streaming_mode=false`.

## 6. Struktur proyek
```
main.py            # entry point, orkestrator thread-safe + asyncio, _speak_segment
core/llm.py        # CharacterBrain; hybrid Gemini+Ollama; Streaming/Bilingual parser; memori
core/voice.py      # GPT-SoVITS/VOICEVOX/Piper; RVC; playback RMS; stop
core/stt.py        # LocalEar; Silero VAD + Faster-Whisper
core/avatar.py     # AvatarController; Python->JS; subtitle; ekspresi; lip-sync
core/character_profiles.py # Profil terpadu karakter (Live2D + ekspresi + TTS)
core/memory.py     # CompanionMemory SQLite
core/vision.py     # screen capture base64
core/paths.py      # base dir dinamis (script & exe)
ui/                # app_window.py, tray.py, hotkeys.py
resources/web/     # index.html, avatar.js, Live2D model
resources/web/models/Jane-Doe/ # jian.model3.json + .moc3 + textures + .exp3.json
resources/web/models/midori/   # midori.model3.json + .moc3 + physics3/cdi3
config/character_profiles.json # profil Jane Doe (default) & Midori
models/ bin/piper/ data/ tests/
Modelfile          # jane-doe-jp
Modelfile.translator # jane-translator
build_exe.py requirements.txt .env.example .env
```
**Threading**: main thread pywebview; background `asyncio` (`vtuber-orchestrator`); producer/consumer; `asyncio.to_thread`; terjemahan paralel; `queue.Queue`; `interrupt_event`; barge-in thread.

## 7. Testing
```cmd
python tests\test_stage6_e2e.py
python tests\test_bilingual_pipeline.py
python tests\test_stage7_features.py
python -m pytest tests\
```

## 8. Build `.exe`
```cmd
pip install pyinstaller
python build_exe.py
```
PyInstaller `--onedir --noconsole`; hidden-import `google`, `google.genai`, `google.genai.types`, `core.*`, `ui.*`, `webview`, `onnxruntime`, `httpx`, `pydantic`, `sounddevice`, `faster_whisper`, `pystray`, `PIL`, `mss`, `sqlite3`, dll; `--collect-all`. Aset/`models`/`.env` tidak di-bundle; salin; `ollama create`; GPT-SoVITS `:9880`; `README_DEPLOY.txt`.

## 9. Troubleshooting
- **`Attempted to access streaming response content, without having called read()`**: `httpx.ResponseNotRead`. Versi sekarang `await resp.aread()` sebelum `raise_for_status()` + `_safe_response_text`. Pesan asli sering `404 model 'jane-doe-jp' not found`.
- **Ollama kosong/404**: `ollama pull gemma2:2b`; `ollama create jane-doe-jp ...`; `ollama create jane-translator ...`; periksa `OLLAMA_*`. (`jane-translator` hilang→subtitle kembali teks asli.)
- **GPT-SoVITS `TTS HTTP 400 tts failed torch.FloatTensor vs torch.HalfTensor / MKLDNN`**: error **di server GPT-SoVITS**; `is_half=false`+`device=cpu` atau `device=cuda`+`is_half=true`+CUDA/cuDNN; model/ref valid; restart; `GPT_SOVITS_URL`; `GPT_SOVITS_REF_*`.
- **GPT-SoVITS beda di PC lain**: backend **server+konfigurasi**, bukan file lokal; `is_ready=true` `gpt-sovits`; jalankan `:9880`, copy ref, `.env`; `TTS_ENGINE=voicevox|piper`≠GPT-SoVITS.
- **Gemini fallback**: key kosong/`ollama`, `google-genai`, `GEMINI_MODEL`, timeout, 429.
- **PowerShell venv**: `Activate.ps1`, `Set-ExecutionPolicy`, atau `.venv\Scripts\python.exe`.
