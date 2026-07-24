# SimpleKhmerTTS

Decoder-only transformer TTS, using [WavTokenizer](https://github.com/jishengpeng/WavTokenizer) as the audio codec and [DDD-Cambodia/khmer-speech-dataset](https://huggingface.co/datasets/DDD-Cambodia/khmer-speech-dataset) as dataset.

Weights and samples on the [Hugging Face model page](https://huggingface.co/AnotherPotatoCoder/Khmer-TTS).

## Setup

```bash
git clone https://github.com/FirstPotatoCoder/SimpleKhmerTTS.git
cd SimpleKhmerTTS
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
    wavtokenizer_config="configs/wavtokenizer_config.yaml"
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

## Samples (Toggle the sound-on)

https://github.com/user-attachments/assets/cc765e8c-f61f-4696-8fbc-488fc3008b2c

https://github.com/user-attachments/assets/1c26dba1-b4f7-4e03-a416-265a1223c80a

https://github.com/user-attachments/assets/c83978f6-a928-4ab2-b0fe-bb447bbe8a9b

https://github.com/user-attachments/assets/a6d7188b-3914-4f82-9a92-b37010dc8f89

## Limitations

- The model sometimes hallucinates, generating babbling or garbled output on rare or unseen words, making it ill-suited for direct deployment — likely due to the limited amount of training data and codec's limited performance on Khmer audio.
- Works best when generating ~3s to 10s of audio, matching the length distribution of its training data.
- No chunking support yet — the current repo only supports clip-by-clip generation, one sample at a time.

## Credits

- Data: [Khmer Speech Dataset](https://huggingface.co/datasets/DDD-Cambodia/khmer-speech-dataset) by DDD-Cambodia

- Compute: [Kaggle](https://www.kaggle.com) for free T4 GPU access

- Audio tokenizer/codec: [WavTokenizer](https://github.com/jishengpeng/WavTokenizer)
  (vendored under `wavtokenizer/`, trimmed to inference-only code).
