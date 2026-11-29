"""一键跑完整优化实验矩阵，输出对比数据。

实验设计（对应岗位"优化方案测试与数据统计"）:
  E0 baseline       : large-v3，无提示
  E1 prompt         : large-v3 + 方言词表注入(initial_prompt)
  E2 small          : small，无提示（对比"大模型 vs 小模型"）
  E3 small_prompt   : small + 词表注入（对比"小模型加词表能否追上"）

两组正交对比: ①E0 vs E1 词表注入是否有效 ②E0 vs E2 模型大小的影响

用法:
    python scripts/03_optimize.py            # 全跑
    HF_HUB_OFFLINE=1 python scripts/03_optimize.py   # 只用已下载模型
结果: results/optimization_summary.json + 屏幕对比表
"""
import os
import sys
import json
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
RESULT_DIR = os.path.join(ROOT, "results")

# 方言词表：把真实语料里的方言词、地名、人名喂给模型做提示
CQ_PROMPT = (
    "以下是重庆方言语音，请用普通话汉字如实转写。"
    "常见词：啷个、巴适、啥子、莫得、扯把子、娃儿、孃孃、老汉儿、"
    "龙门阵、幺儿、孙娃子、脑壳、雄起、扎起、安逸、耿直。"
    "重庆地名：解放碑、观音桥、沙坪坝、磁器口、朝天门、南岸区、"
    "弹子石、江北机场。"
)

EXPERIMENTS = [
    {"tag": "E0_baseline",     "model": "large-v3", "prompt": None},
    {"tag": "E1_prompt",       "model": "large-v3", "prompt": CQ_PROMPT},
    {"tag": "E2_small",        "model": "small",    "prompt": None},
    {"tag": "E3_small_prompt", "model": "small",    "prompt": CQ_PROMPT},
]


def run_transcribe(model, prompt, tag):
    cmd = [PY, os.path.join(ROOT, "scripts", "01_transcribe.py"),
           "--model", model, "--tag", tag]
    if prompt:
        cmd += ["--initial-prompt", prompt]
    print(f"\n>>> 转写 {tag} (model={model})")
    r = subprocess.run(cmd)
    return r.returncode == 0


def run_evaluate(tag):
    json_path = os.path.join(RESULT_DIR, f"transcript_{tag}.json")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import importlib
    ev = importlib.import_module("02_evaluate")
    gt = ev.load_gt()
    overall, cat_cer = ev.evaluate(gt, json_path)
    return {"overall": overall, "by_category": cat_cer}


def main():
    if not os.path.isdir(os.path.join(ROOT, "data", "audio")):
        sys.exit("缺少 data/audio")
    audio = [f for f in os.listdir(os.path.join(ROOT, "data", "audio")) if not f.startswith(".")]
    if len(audio) < 6:
        sys.exit(f"data/audio 只有 {len(audio)} 个文件，先按 recording_list.md 录音")

    summary = {}
    for exp in EXPERIMENTS:
        ok = run_transcribe(exp["model"], exp["prompt"], exp["tag"])
        if not ok:
            print(f"[跳过] {exp['tag']} 转写失败（模型未下载？离线模式下会跳过）")
            continue
        summary[exp["tag"]] = run_evaluate(exp["tag"])

    if not summary:
        sys.exit("没有任何实验成功，检查模型是否已下载")

    out = os.path.join(RESULT_DIR, "optimization_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== 优化实验对比 (CER 越低越好) =====")
    cats = sorted({c for s in summary.values() for c in s["by_category"]})
    print(f"{'方案':<20}{'总体':>8}" + "".join(f"{c:>9}" for c in cats))
    for tag, s in summary.items():
        row = f"{tag:<20}{s['overall']:>7.1%}" + \
              "".join(f"{s['by_category'].get(c, float('nan')):>8.1%}" for c in cats)
        print(row)
    print(f"\n[完成] 汇总已存 {out}")


if __name__ == "__main__":
    main()
