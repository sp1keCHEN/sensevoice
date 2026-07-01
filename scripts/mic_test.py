import argparse
import subprocess
import tempfile
from pathlib import Path

import torch
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess


def list_audio_devices():
    subprocess.run(["arecord", "-l"], check=False)


def record_wav(output_path, duration, device_name, sample_rate):
    cmd = [
        "arecord",
        "-D",
        device_name,
        "-f",
        "S16_LE",
        "-c",
        "1",
        "-r",
        str(sample_rate),
        "-d",
        str(duration),
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def transcribe(model_path, wav_path, language, batch_size_s):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModel(
        model=model_path,
        device=device,
    )

    result = model.generate(
        input=str(wav_path),
        language=language,
        use_itn=True,
        batch_size_s=batch_size_s,
    )

    raw_text = result[0]["text"]
    text = rich_transcription_postprocess(raw_text)
    return device, raw_text, text


def main():
    parser = argparse.ArgumentParser(description="Record from microphone and run SenseVoice ASR.")
    parser.add_argument("--model", default="iic/SenseVoiceSmall", help="FunASR model name or local model path.")
    parser.add_argument("--duration", type=int, default=5, help="Recording duration in seconds.")
    parser.add_argument("--audio-device", default="default", help="ALSA capture device, for example default or hw:0,0.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Recording sample rate.")
    parser.add_argument("--language", default="zh", help="Recognition language, for example zh, en, yue, ja, ko.")
    parser.add_argument("--batch-size-s", type=int, default=60)
    parser.add_argument("--output", default="", help="Save recording to this WAV path instead of a temp file.")
    parser.add_argument("--keep", action="store_true", help="Keep the temp WAV file after recognition.")
    parser.add_argument("--list-devices", action="store_true", help="List ALSA capture devices and exit.")
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    if args.output:
        wav_path = Path(args.output).expanduser().resolve()
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        tmp = tempfile.NamedTemporaryFile(prefix="sensevoice_mic_", suffix=".wav", delete=False)
        tmp.close()
        wav_path = Path(tmp.name)
        cleanup = not args.keep

    try:
        print(f"Recording {args.duration}s from {args.audio_device} -> {wav_path}")
        record_wav(wav_path, args.duration, args.audio_device, args.sample_rate)

        device, raw_text, text = transcribe(args.model, wav_path, args.language, args.batch_size_s)
        print("device:", device)
        print("raw:", raw_text)
        print("text:", text)
    finally:
        if cleanup and wav_path.exists():
            wav_path.unlink()


if __name__ == "__main__":
    main()
