# core/__init__.py
# Package: core
# Berisi modul-modul utama pipeline AI:
#   - stt.py   : Speech-to-Text (SileroVAD + Faster-Whisper CPU)
#   - llm.py   : LLM via Ollama (gemma2:2b, JSON output)
#   - voice.py : TTS pipeline (piper.exe subprocess -> RVC ONNX GPU)
