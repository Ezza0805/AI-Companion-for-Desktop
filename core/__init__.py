# core/__init__.py
# Package: core - modul inti pipeline AI Jane Doe (Tahap 6: Orkestrasi Penuh)
#   - paths.py  : get_base_dir() resolusi dinamis (script & exe frozen)
#   - stt.py    : Speech-to-Text (SileroVAD + Faster-Whisper CPU) - LocalEar
#   - llm.py    : LLM Ollama karakter Jane Doe + sliding window + streaming + tag emosi - CharacterBrain
#   - voice.py  : TTS pipeline (piper.exe subprocess -> RVC ONNX GPU) + playback/RMS lip-sync
#   - avatar.py : AvatarController thread-safe Python-JS bridge (15 ekspresi kanonik)
#   - memory.py   : memori jangka panjang SQLite (data/companion_memory.db) - CompanionMemory
#   - vision.py   : on-demand screen awareness (PIL.ImageGrab -> JPEG base64)
