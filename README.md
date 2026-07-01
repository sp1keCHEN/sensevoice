# SenseVoice Voice Chat

## System Dependencies

Install FFmpeg and PortAudio before running `uv sync`.

On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y ffmpeg portaudio19-dev
```

On macOS:

```bash
brew install ffmpeg portaudio
```

FFmpeg is used for decoding common audio formats such as `mp3`, `m4a`, `flac`,
and `ogg`. PortAudio is required by `sounddevice` for local microphone capture.

## Setup

```bash
uv sync
```

If you want the optional WebRTC VAD package:

```bash
uv sync --extra vad
```

## Run

```bash
uv run streamlit run streamlit_app.py
```

## Config

Default ASR, audio input, and LLM settings are in `app_config.toml`.

```toml
[llm]
enabled = true
base_url = "http://10.0.40.149:11451/v1"
model = "qwen27b-mtp"
api_key = "EMPTY"
```

You can point the app to another config file:

```bash
VOICE_CHAT_CONFIG=/path/to/app_config.toml uv run streamlit run streamlit_app.py
```

## LLM

The UI can call an OpenAI-compatible chat endpoint. Environment variables can
override the values from `app_config.toml`:

```bash
export OPENAI_API_KEY=your_key
export OPENAI_BASE_URL=http://localhost:11434/v1
export OPENAI_MODEL=qwen2.5:7b
```

For Ollama's OpenAI-compatible endpoint, `OPENAI_API_KEY` can be any non-empty
string.

## Audio Troubleshooting

If local microphone recording fails with `Invalid sample rate [PaErrorCode -9997]`,
keep `local_sample_rate = "auto"` in `app_config.toml` or select `auto` in the
sidebar. Some microphones only accept their device default rate, commonly
`48000 Hz`, instead of direct `16000 Hz` recording.

## Layout

- `sensevoice_chat/`: Streamlit app code.
- `streamlit_app.py`: Thin Streamlit entrypoint.
- `scripts/`: command-line utilities.
- `examples/`: small offline examples.
- `app_config.toml`: default app configuration tracked by git.
- `.streamlit/config.toml`: Streamlit runtime config.
- `pyproject.toml` and `uv.lock`: uv-managed environment definition.
- `data/`, `.venv/`, model caches, and generated audio are ignored.
