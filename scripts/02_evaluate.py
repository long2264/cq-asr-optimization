"""计算识别结果的字错率(CER)，对比 ground_truth.tsv，按类别汇总。

用法:
    python scripts/02_evaluate.py results/transcript_large-v3.json
    python scripts/02_evaluate.py results/transcript_large-v3.json results/transcript_large-v3_prompt.json
输出逐句 CER + 总体 CER + 分类(A方言词/B地名/C人名/D口语) CER。
"""
import os
import sys
import json
import argparse
import re

import jiwer
from opencc import OpenCC

_cc = OpenCC("t2s")  # 繁体转简体

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT_PATH = os.path.join(ROOT, "data", "ground_truth.tsv")

_CN_DIGIT = "零一二三四五六七八九"
_PUNCT = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()\[\]…\-—]+")


def _num_to_cn(m):
    # 阿拉伯数字转中文读法（逐位），供 CER 公平比较
    s = m.group()
    return "".join(_CN_DIGIT[int(ch)] for ch in s)


def normalize(text):
    """评测前文本归一化：繁转简、数字转中文、去标点空白。"""
    text = _cc.convert(text)
    text = re.sub(r"\d+", _num_to_cn, text)
    text = _PUNCT.sub("", text)
    return text


def load_gt():
    gt = {}
    with open(GT_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            uid, text = line.split("\t", 1)
            gt[uid.strip()] = text.strip()
    return gt


def category_of(uid):
    n = int(uid.split("_")[1])
    if n <= 6:
        return "A方言词"
    if n <= 12:
        return "B地名"
    if n <= 18:
        return "C人名"
    return "D口语"


def cer_of(ref, hyp):
    # 归一化后再按字切分计算 CER
    r = " ".join(list(normalize(ref)))
    h = " ".join(list(normalize(hyp)))
    return jiwer.cer(r, h)


def evaluate(gt, result_path):
    with open(result_path, encoding="utf-8") as f:
        hyp = json.load(f)

    rows = []
    cat_refs, cat_hyps = {}, {}
    for uid, ref in gt.items():
        h = hyp.get(uid, {}).get("text", "")
        c = cer_of(ref, h)
        cat = category_of(uid)
        rows.append((uid, cat, ref, h, c))
        cat_refs.setdefault(cat, []).append(ref)
        cat_hyps.setdefault(cat, []).append(h)

    name = os.path.basename(result_path)
    print(f"\n===== {name} =====")
    print(f"{'ID':<8}{'类':<8}{'CER':>7}  原文 -> 识别")
    print("-" * 70)
    for uid, cat, ref, h, c in rows:
        print(f"{uid:<8}{cat:<8}{c:>6.1%}  {ref} -> {h}")

    overall = cer_of(
        " ".join(gt[u] for u in gt),
        " ".join(hyp.get(u, {}).get("text", "") for u in gt),
    )
    print("-" * 70)
    print(f"{'总体 CER':<16}{overall:>6.1%}")
    cat_cer = {}
    for cat in sorted(cat_refs):
        cr = cer_of(" ".join(cat_refs[cat]), " ".join(cat_hyps[cat]))
        cat_cer[cat] = cr
        print(f"{cat:<16}{cr:>6.1%}")
    return overall, cat_cer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="一个或多个 transcript_*.json")
    args = ap.parse_args()

    gt = load_gt()
    summary = {}
    for path in args.results:
        overall, cat_cer = evaluate(gt, path)
        summary[os.path.basename(path)] = {"overall": overall, "by_category": cat_cer}

    if len(args.results) > 1:
        print("\n===== 对比汇总 (CER 越低越好) =====")
        cats = sorted({c for s in summary.values() for c in s["by_category"]})
        header = f"{'方案':<40}{'总体':>8}" + "".join(f"{c:>10}" for c in cats)
        print(header)
        for name, s in summary.items():
            row = f"{name:<40}{s['overall']:>7.1%}"
            row += "".join(f"{s['by_category'].get(c, float('nan')):>9.1%}" for c in cats)
            print(row)


if __name__ == "__main__":
    main()
