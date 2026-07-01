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

## Browser Microphone Access

Browser microphone capture only works in a secure context. In practice, that
means one of these:

- Open Streamlit from the same machine with `http://localhost:8501`.
- Use SSH local port forwarding, then open `http://localhost:8501` in your
  browser:

```bash
ssh -L 8501:127.0.0.1:8501 user@server
```

For example, if the Streamlit server is `10.0.20.8` and the browser client is
`10.0.40.81`, run this on the client machine:

```bash
ssh -L 8501:127.0.0.1:8501 user@10.0.20.8
```

Run Streamlit on the server:

```bash
uv run streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Then open this on the client browser:

```text
http://localhost:8501
```

- Serve Streamlit through HTTPS, for example with Nginx/Caddy reverse proxy or
  Streamlit's SSL options.

Opening `http://server-ip:8501` from another machine is usually treated as
insecure by the browser, so `浏览器麦克风` may be blocked. In that case, use
`本机麦克风` to capture audio from the Streamlit server machine, or switch to
HTTPS/localhost forwarding.

The browser recorder is requested to return WAV audio. If the browser still
returns another container such as WebM, the app saves that audio directly and
skips WAV-only silence trimming.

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
