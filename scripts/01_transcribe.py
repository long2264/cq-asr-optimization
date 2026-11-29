"""批量转写 data/audio 下所有音频，输出识别结果 JSON。

用法:
    python scripts/01_transcribe.py --model large-v3
    python scripts/01_transcribe.py --model large-v3 --initial-prompt "重庆方言"
结果存到 results/transcript_<model>[_prompt].json，供 02_evaluate.py 读取。
"""
import os
import sys
import json
import glob
import argparse

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from faster_whisper import WhisperModel

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".aac", ".wma")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(ROOT, "data", "audio")
RESULT_DIR = os.path.join(ROOT, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--initial-prompt", default=None,
                    help="给模型的初始提示，例如注入方言词表")
    ap.add_argument("--tag", default=None, help="输出文件名标签，默认用模型名")
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(AUDIO_DIR, "*"))
                   if f.lower().endswith(AUDIO_EXTS))
    if not files:
        sys.exit(f"data/audio 里没有音频文件，请先录音放入 {AUDIO_DIR}")

    compute = "float16" if args.device == "cuda" else "int8"
    print(f"[加载] {args.model} device={args.device} prompt={args.initial_prompt!r}", flush=True)
    model = WhisperModel(args.model, device=args.device, compute_type=compute)

    out = {}
    for path in files:
        uid = os.path.splitext(os.path.basename(path))[0]
        segs, info = model.transcribe(
            path,
            language="zh",
            beam_size=5,
            initial_prompt=args.initial_prompt,
            vad_filter=True,
        )
        text = "".join(s.text for s in segs).strip()
        out[uid] = {"file": os.path.basename(path), "text": text}
        print(f"  {uid}: {text}", flush=True)

    os.makedirs(RESULT_DIR, exist_ok=True)
    tag = args.tag or (args.model + ("_prompt" if args.initial_prompt else ""))
    out_path = os.path.join(RESULT_DIR, f"transcript_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[完成] {len(out)} 条 -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
