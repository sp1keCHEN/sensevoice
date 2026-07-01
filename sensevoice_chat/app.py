import io
import hashlib
import os
import copy
import tempfile
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import streamlit as st
import torch
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from openai import OpenAI

try:
    import tomllib
except ImportError:
    import tomli as tomllib

try:
    from streamlit_mic_recorder import mic_recorder
except ImportError:
    mic_recorder = None


SAMPLE_RATE = 16000
CONFIG_PATH = Path(os.getenv("VOICE_CHAT_CONFIG", "app_config.toml"))
INPUT_MODES = ["浏览器麦克风", "本机麦克风", "上传音频"]
LANGUAGES = ["zh", "auto", "en", "yue", "ja", "ko"]
AUTO_SAMPLE_RATE = "auto"

DEFAULT_CONFIG = {
    "asr": {
        "model": "iic/SenseVoiceSmall",
        "language": "zh",
        "batch_size_s": 60,
    },
    "audio": {
        "input_mode": "浏览器麦克风",
        "local_record_duration_s": 5.0,
        "local_sample_rate": AUTO_SAMPLE_RATE,
        "silence_trim": True,
        "silence_threshold": 0.01,
    },
    "llm": {
        "enabled": True,
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
        "api_key": "EMPTY",
        "temperature": 0.7,
        "history_limit": 8,
        "system_prompt": "你是一个简洁、可靠的中文语音助手。",
    },
}


def merge_config(defaults: dict, overrides: dict):
    merged = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str):
    config = copy.deepcopy(DEFAULT_CONFIG)
    path = Path(config_path)
    if path.exists():
        with path.open("rb") as file:
            config = merge_config(DEFAULT_CONFIG, tomllib.load(file))

    llm = config["llm"]
    llm["base_url"] = os.getenv("OPENAI_BASE_URL", llm["base_url"])
    llm["model"] = os.getenv("OPENAI_MODEL", llm["model"])
    llm["api_key"] = os.getenv("OPENAI_API_KEY", llm["api_key"])
    return config


@st.cache_resource(show_spinner=False)
def load_asr_model(model_path: str, device: str):
    return AutoModel(model=model_path, device=device)


def list_input_devices():
    devices = sd.query_devices()
    inputs = []
    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0:
            default_rate = int(device.get("default_samplerate") or 0)
            if default_rate > 0:
                name = f"{index}: {device['name']} ({default_rate} Hz)"
            else:
                name = f"{index}: {device['name']}"
            inputs.append((name, index))
    return inputs


def default_input_sample_rate(device_index: int | None):
    try:
        device = sd.query_devices(device_index, "input")
        return int(device.get("default_samplerate") or SAMPLE_RATE)
    except Exception:
        return SAMPLE_RATE


def save_wav_bytes(audio_bytes: bytes, suffix: str = ".wav") -> Path:
    tmp = tempfile.NamedTemporaryFile(prefix="sensevoice_ui_", suffix=suffix, delete=False)
    tmp.write(audio_bytes)
    tmp.close()
    return Path(tmp.name)


def audio_suffix(audio_format: str | None):
    if not audio_format:
        return ".wav"
    normalized = audio_format.lower().split(";")[0].split("/")[-1]
    if normalized in {"mpeg", "mpga"}:
        return ".mp3"
    if normalized in {"x-wav", "wave"}:
        return ".wav"
    return f".{normalized}"


def is_riff_wav(audio_bytes: bytes):
    return len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"


def save_numpy_wav(audio: np.ndarray, sample_rate: int) -> Path:
    tmp = tempfile.NamedTemporaryFile(prefix="sensevoice_ui_", suffix=".wav", delete=False)
    tmp.close()
    sf.write(tmp.name, audio, sample_rate)
    return Path(tmp.name)


def wav_bytes_to_array(audio_bytes: bytes):
    with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if sample_width != 2:
        return None, sample_rate

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sample_rate


def trim_silence(audio: np.ndarray, threshold: float, padding_ms: int, sample_rate: int):
    if audio.size == 0:
        return audio

    abs_audio = np.abs(audio)
    active = np.where(abs_audio > threshold)[0]
    if active.size == 0:
        return audio

    padding = int(sample_rate * padding_ms / 1000)
    start = max(0, active[0] - padding)
    end = min(audio.size, active[-1] + padding)
    return audio[start:end]


def resolve_local_sample_rate(configured_sample_rate: str, device_index: int | None):
    if configured_sample_rate == AUTO_SAMPLE_RATE:
        return default_input_sample_rate(device_index)
    return int(configured_sample_rate)


def record_local_microphone(duration_s: float, device_index: int | None, sample_rate: int):
    audio = sd.rec(
        int(duration_s * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device_index,
    )
    sd.wait()
    return audio.reshape(-1)


def transcribe(model, wav_path: Path, language: str, batch_size_s: int):
    result = model.generate(
        input=str(wav_path),
        language=language,
        use_itn=True,
        batch_size_s=batch_size_s,
    )
    raw_text = result[0]["text"]
    return raw_text, rich_transcription_postprocess(raw_text)


def chat_with_llm(messages, model_name: str, base_url: str, api_key: str, temperature: float):
    if not model_name or not base_url:
        return ""

    client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url)
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content or ""


def append_turn(user_text: str, assistant_text: str):
    st.session_state.history.append({"role": "user", "content": user_text})
    if assistant_text:
        st.session_state.history.append({"role": "assistant", "content": assistant_text})


def run_asr_and_chat(wav_path: Path, settings):
    model = load_asr_model(settings["asr_model"], settings["device"])
    raw_text, text = transcribe(model, wav_path, settings["language"], settings["batch_size_s"])

    assistant_text = ""
    if settings["enable_llm"] and text:
        llm_messages = [{"role": "system", "content": settings["system_prompt"]}]
        llm_messages.extend(st.session_state.history[-settings["history_limit"] :])
        llm_messages.append({"role": "user", "content": text})
        assistant_text = chat_with_llm(
            llm_messages,
            settings["llm_model"],
            settings["llm_base_url"],
            settings["llm_api_key"],
            settings["llm_temperature"],
        )

    append_turn(text, assistant_text)
    st.session_state.last_raw = raw_text
    return text, assistant_text


def init_state():
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_raw", "")
    st.session_state.setdefault("processed_input_ids", [])


def make_input_id(source: str, audio_bytes: bytes, metadata: str = ""):
    digest = hashlib.sha256(audio_bytes).hexdigest()
    return f"{source}:{metadata}:{digest}"


def should_process_input(input_id: str):
    processed = st.session_state.processed_input_ids
    if input_id in processed:
        return False

    processed.append(input_id)
    st.session_state.processed_input_ids = processed[-20:]
    return True


def index_or_default(options, value, default=0):
    try:
        return options.index(value)
    except ValueError:
        return default


def sidebar_settings(config):
    st.sidebar.header("配置")

    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    asr_config = config["asr"]
    audio_config = config["audio"]
    llm_config = config["llm"]

    asr_model = st.sidebar.text_input("SenseVoice 模型", value=asr_config["model"])
    device = st.sidebar.text_input("推理设备", value=default_device)
    language = st.sidebar.selectbox(
        "语言",
        LANGUAGES,
        index=index_or_default(LANGUAGES, asr_config["language"]),
    )
    batch_size_s = st.sidebar.number_input(
        "batch_size_s",
        min_value=5,
        max_value=300,
        value=int(asr_config["batch_size_s"]),
        step=5,
    )

    st.sidebar.header("输入")
    input_mode = st.sidebar.selectbox(
        "输入方式",
        INPUT_MODES,
        index=index_or_default(INPUT_MODES, audio_config["input_mode"]),
    )
    duration_s = st.sidebar.slider(
        "本机录音时长",
        1.0,
        30.0,
        float(audio_config["local_record_duration_s"]),
        0.5,
    )
    local_sample_rate_options = [AUTO_SAMPLE_RATE, "16000", "44100", "48000"]
    local_sample_rate = st.sidebar.selectbox(
        "本机录音采样率",
        local_sample_rate_options,
        index=index_or_default(
            local_sample_rate_options,
            str(audio_config.get("local_sample_rate", AUTO_SAMPLE_RATE)),
        ),
    )
    silence_trim = st.sidebar.checkbox("裁剪首尾静音", value=bool(audio_config["silence_trim"]))
    silence_threshold = st.sidebar.slider(
        "静音阈值",
        0.001,
        0.05,
        float(audio_config["silence_threshold"]),
        0.001,
    )

    st.sidebar.header("大模型")
    enable_llm = st.sidebar.checkbox("启用 LLM 回复", value=bool(llm_config["enabled"]))
    llm_base_url = st.sidebar.text_input("Base URL", value=llm_config["base_url"])
    llm_model = st.sidebar.text_input("模型名", value=llm_config["model"])
    llm_api_key = st.sidebar.text_input("API Key", value=llm_config["api_key"], type="password")
    llm_temperature = st.sidebar.slider(
        "temperature",
        0.0,
        2.0,
        float(llm_config["temperature"]),
        0.1,
    )
    system_prompt = st.sidebar.text_area("System Prompt", value=llm_config["system_prompt"])
    history_limit = st.sidebar.slider("上下文消息数", 2, 20, int(llm_config["history_limit"]), 2)

    return {
        "asr_model": asr_model,
        "device": device,
        "language": language,
        "batch_size_s": int(batch_size_s),
        "input_mode": input_mode,
        "duration_s": duration_s,
        "local_sample_rate": local_sample_rate,
        "silence_trim": silence_trim,
        "silence_threshold": silence_threshold,
        "enable_llm": enable_llm,
        "llm_base_url": llm_base_url,
        "llm_model": llm_model,
        "llm_api_key": llm_api_key,
        "llm_temperature": llm_temperature,
        "system_prompt": system_prompt,
        "history_limit": history_limit,
    }


def render_history():
    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            st.write(message["content"])


def main():
    st.set_page_config(page_title="SenseVoice Voice Chat", layout="wide")
    init_state()

    config = load_config(str(CONFIG_PATH))
    settings = sidebar_settings(config)
    st.title("SenseVoice Voice Chat")

    col_main, col_debug = st.columns([2, 1])

    with col_main:
        render_history()

        wav_path = None
        input_mode = settings["input_mode"]

        if input_mode == "浏览器麦克风":
            if mic_recorder is None:
                st.error("streamlit-mic-recorder 未安装，请先执行 uv sync。")
            else:
                audio = mic_recorder(
                    start_prompt="开始录音",
                    stop_prompt="停止录音",
                    just_once=False,
                    use_container_width=True,
                    format="wav",
                    key="browser_mic",
                )
                if audio and audio.get("bytes"):
                    audio_bytes = audio["bytes"]
                    audio_format = audio.get("format", "wav")
                    input_id = make_input_id("browser_mic", audio_bytes, str(audio.get("id", "")))
                    if should_process_input(input_id):
                        if settings["silence_trim"] and is_riff_wav(audio_bytes):
                            audio_array, audio_sample_rate = wav_bytes_to_array(audio_bytes)
                            if audio_array is not None:
                                audio_array = trim_silence(
                                    audio_array,
                                    settings["silence_threshold"],
                                    padding_ms=200,
                                    sample_rate=audio_sample_rate,
                                )
                                wav_path = save_numpy_wav(audio_array, audio_sample_rate)
                            else:
                                st.caption("浏览器返回的 WAV 不是 16-bit PCM，已跳过静音裁剪。")
                                wav_path = save_wav_bytes(audio_bytes)
                        else:
                            suffix = audio_suffix(audio_format)
                            if settings["silence_trim"] and suffix != ".wav":
                                st.caption(f"浏览器返回 {audio_format} 音频，已跳过 WAV 静音裁剪。")
                            wav_path = save_wav_bytes(audio_bytes, suffix=suffix)
                    else:
                        st.caption("当前录音已经处理过，重新录音后会继续识别。")

        elif input_mode == "本机麦克风":
            devices = list_input_devices()
            if not devices:
                st.warning("没有发现可用的本机输入设备。")
            else:
                labels = [item[0] for item in devices]
                selected = st.selectbox("本机输入设备", labels)
                device_index = dict(devices)[selected]
                default_sample_rate = default_input_sample_rate(device_index)
                record_sample_rate = resolve_local_sample_rate(
                    settings["local_sample_rate"],
                    device_index,
                )
                st.caption(f"设备默认采样率: {default_sample_rate} Hz，当前录音采样率: {record_sample_rate} Hz")

                if st.button("录音并识别", use_container_width=True):
                    try:
                        with st.spinner("录音中..."):
                            audio_array = record_local_microphone(
                                settings["duration_s"],
                                device_index,
                                record_sample_rate,
                            )
                        if settings["silence_trim"]:
                            audio_array = trim_silence(
                                audio_array,
                                settings["silence_threshold"],
                                padding_ms=200,
                                sample_rate=record_sample_rate,
                            )
                        wav_path = save_numpy_wav(audio_array, record_sample_rate)
                    except sd.PortAudioError as exc:
                        st.error(
                            "打开麦克风失败。请把左侧“本机录音采样率”设为 auto，"
                            "或选择设备默认采样率后重试。"
                        )
                        st.exception(exc)

        else:
            uploaded = st.file_uploader("音频文件", type=["wav", "mp3", "m4a", "flac", "ogg"])
            if uploaded is not None:
                audio_bytes = uploaded.getvalue()
                input_id = make_input_id("upload", audio_bytes, f"{uploaded.name}:{uploaded.size}")
                if should_process_input(input_id):
                    suffix = Path(uploaded.name).suffix or ".wav"
                    wav_path = save_wav_bytes(audio_bytes, suffix=suffix)
                else:
                    st.caption("当前上传文件已经处理过，换一个文件后会继续识别。")

        if wav_path is not None:
            try:
                with st.spinner("识别中..."):
                    user_text, assistant_text = run_asr_and_chat(wav_path, settings)
                st.rerun()
            except Exception as exc:
                st.error(f"处理失败: {exc}")
            finally:
                if wav_path.exists():
                    wav_path.unlink()

    with col_debug:
        st.subheader("状态")
        st.write(f"ASR device: `{settings['device']}`")
        st.write(f"LLM: `{settings['llm_model'] or 'disabled'}`")
        st.write(f"Config: `{CONFIG_PATH}`")
        if st.session_state.last_raw:
            st.subheader("Raw ASR")
            st.code(st.session_state.last_raw)
        if st.button("清空对话", use_container_width=True):
            st.session_state.history = []
            st.session_state.last_raw = ""
            st.session_state.processed_input_ids = []
            st.rerun()


if __name__ == "__main__":
    main()
