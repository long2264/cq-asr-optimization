"""生成 CER 对比柱状图，用于报告/README。

用法:
    python scripts/04_plot.py
读取 results/*.json（四组实验），输出 results/cer_comparison.png
"""
import os
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_DIR = os.path.join(ROOT, "results")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import importlib
ev = importlib.import_module("02_evaluate")

# 中文字体（Windows 自带黑体）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

TAGS = [
    ("E0_baseline",     "large-v3"),
    ("E1_prompt",       "large-v3+词表"),
    ("E2_small",        "small"),
    ("E3_small_prompt", "small+词表"),
]
CATS = ["A方言词", "B地名", "C人名", "D口语"]


def main():
    gt = ev.load_gt()
    summary = {}
    for tag, _ in TAGS:
        p = os.path.join(RESULT_DIR, f"transcript_{tag}.json")
        if not os.path.exists(p):
            continue
        overall, cat_cer = ev.evaluate(gt, p)
        summary[tag] = {"overall": overall, "cats": cat_cer}

    labels = [name for tag, name in TAGS if tag in summary]
    overall = [summary[tag]["overall"] * 100 for tag, _ in TAGS if tag in summary]

    x = range(len(labels))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 6))

    # 总体
    ax.bar([i - width * 2 for i in x], overall, width, label="总体", color="#d62728")
    # 四分类
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    for j, cat in enumerate(CATS):
        vals = [summary[tag]["cats"].get(cat, 0) * 100 for tag, _ in TAGS if tag in summary]
        ax.bar([i + width * (j - 1) for i in x], vals, width, label=cat, color=colors[j])

    ax.set_ylabel("字错率 CER (%)  —— 越低越好", fontsize=12)
    ax.set_title("重庆方言 ASR 优化实验：各方案字错率对比", fontsize=14)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(ncol=5, fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    for i, v in zip(x, overall):
        ax.text(i - width * 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")

    out = os.path.join(RESULT_DIR, "cer_comparison.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"[完成] 图已存 {out}")


if __name__ == "__main__":
    main()
