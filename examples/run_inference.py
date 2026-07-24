"""
Minimal sanity-check script.

Run from the repo root:
    python examples/run_inference.py " ភាសាខ្មែរមានអក្សរច្រើន ហើយពិបាកសរសេរបន្តិច។ ភាសានេះមានប្រវត្តិយូរអង្វែង និងជាផ្នែកមួយយ៉ាងសំខាន់នៃវប្បធម៌កម្ពុជា។" --speaker_id 0
"""
import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tts.inference import TTSPipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "text",
        nargs="?",
        default="Hello, this is but a quick test run to see if everything's working alright.",
    )
    parser.add_argument("--speaker_id", type=int, default=0)
    parser.add_argument("--out_path", type=str, default="output.wav")
    args = parser.parse_args()

    pipe = TTSPipeline(
        tts_weights="weights/tts.pt",
        wavtokenizer_weights="weights/wavtokenizer.ckpt",
        wavtokenizer_config="configs/wavtokenizer_config.yaml",
    )
    pipe.generate(args.text, speaker_id=args.speaker_id, out_path=args.out_path)


if __name__ == "__main__":
    main()