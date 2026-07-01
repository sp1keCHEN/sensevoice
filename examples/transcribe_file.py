import torch
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

device = "cuda:0" if torch.cuda.is_available() else "cpu"

model = AutoModel(
    model="iic/SenseVoiceSmall",
    device=device,
)

result = model.generate(
    input="data/test.mp3",
    language="zh",
    use_itn=True,
    batch_size_s=60,
)

raw_text = result[0]["text"]
text = rich_transcription_postprocess(raw_text)

print("device:", device)
print("raw:", raw_text)
print("text:", text)