# SimpleKhmerTTS

Decoder-only transformer TTS, using [WavTokenizer](https://github.com/jishengpeng/WavTokenizer)
as the audio codec.

## Setup

```bash
git clone https://github.com/FirstPotatoCoder/SimpleKhmerTTS.git
cd SimpleTTS
pip install -q -r requirements.txt
python scripts/download_weights.py
```

## Run

```bash
python examples/run_inference.py " ភាសាខ្មែរមានអក្សរច្រើន ហើយពិបាកសរសេរបន្តិច។ ភាសានេះមានប្រវត្តិយូរអង្វែង និងជាផ្នែកមួយយ៉ាងសំខាន់នៃវប្បធម៌កម្ពុជា។" --speaker_id 0
```

Or from Python:

```python
from tts.inference import TTSPipeline

pipe = TTSPipeline(
tts_weights="weights/tts.pt",
wavtokenizer_weights="weights/wavtokenizer.ckpt",
wavtokenizer_config="configs/wavtokenizer_config.yaml",
)
pipe.generate(" ភាសាខ្មែរមានអក្សរច្រើន ហើយពិបាកសរសេរបន្តិច។", speaker_id=1, out_path="out.wav")
```

## Structure

```
configs/        WavTokenizer model config (yaml)
wavtokenizer/    vendored, trimmed WavTokenizer inference code (encoder/ + decoder/)
tts/               model code: tokenizer.py, model.py, inference.py
scripts/             download_weights.py — pulls weights from Hugging Face
examples/              run_inference.py — minimal end-to-end sanity check
weights/                 (gitignored) downloaded .pt / .ckpt files go here
```

Weights are hosted on Hugging Face, not committed to this repo — run
`scripts/download_weights.py` to fetch them.

## Samples

https://github.com/user-attachments/assets/sample_1.wav

| Sample   | Audio                                                    |
| -------- | -------------------------------------------------------- |
| Sample 1 | [sample_audios/sample_1.wav](sample_audios/sample_1.wav) |
| Sample 2 | [sample_audios/sample_2.wav](sample_audios/sample_2.wav) |
| Sample 3 | [sample_audios/sample_3.wav](sample_audios/sample_3.wav) |
| Sample 4 | [sample_audios/sample_4.wav](sample_audios/sample_4.wav) |

## Limitations

- The model sometimes hallucinates, generating babbling or garbled output on rare or unseen words, making it ill-suited for direct deployment — likely due to the limited amount of training data and codec's limited performance on Khmer audio.
- Works best when generating ~3s to 10s of audio, matching the length distribution of its training data.
- No chunking support yet — the current repo only supports clip-by-clip generation, one sample at a time.

## Credits

- Data: [Khmer Speech Dataset](https://huggingface.co/datasets/DDD-Cambodia/khmer-speech-dataset) by DDD-Cambodia

- Compute: [Kaggle](https://www.kaggle.com) for free T4 GPU access

- Audio tokenizer/codec: [WavTokenizer](https://github.com/jishengpeng/WavTokenizer)
  (vendored under `wavtokenizer/`, trimmed to inference-only code).
