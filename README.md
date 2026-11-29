# 重庆方言语音识别优化实验

> 一个面向"语音转文字服务 / ASR 效果优化"岗位的实战项目：自己构建重庆方言评测集，用 Whisper 跑基线，做多组优化实验对比，量化识别效果提升。

## 背景 & 目标

通用语音识别模型在标准普通话上表现很好，但遇到**重庆方言**时，方言词、本地地名、人名、口语表达会显著拉高错误率。本项目模拟真实 ASR 优化工作流：

1. 构建小而精的重庆方言评测集（24 句，分 4 类）
2. 用 Whisper 跑基线，统计**字错率(CER)**
3. 设计并对比多种优化方案
4. 归类错误、量化收益、沉淀结论

## 评测集设计

| 类别 | 内容 | 句数 |
|---|---|---|
| A 方言词 | 啷个、巴适、啥子、莫得、扯把子… | 6 |
| B 地名 | 解放碑、观音桥、弹子石… | 6 |
| C 人名 | 孃孃、老汉儿、幺儿、孙娃子… | 6 |
| D 口语 | 脑壳痛、雄起、扎起、安逸… | 6 |

标注见 `data/ground_truth.tsv`，录音说明见 `data/recording_list.md`。

## 实验方案

| 编号 | 方案 | 说明 |
|---|---|---|
| E0 | baseline | large-v3，无提示 |
| E1 | prompt | large-v3 + 方言词表注入(initial_prompt) |
| E2 | small | small 模型（验证小模型是否够用） |
| E3 | medium_prompt | medium + 词表注入 |

## 目录结构

```
cq-asr-optimization/
├── data/
│   ├── audio/              # 评测音频（自行录制）
│   ├── ground_truth.tsv    # 标准答案
│   └── recording_list.md   # 录音清单
├── scripts/
│   ├── 01_transcribe.py    # 批量转写
│   ├── 02_evaluate.py      # CER 评估 + 分类汇总
│   └── 03_optimize.py      # 一键跑实验矩阵
├── results/                # 识别结果与汇总数据
└── report/                 # 实验报告
```

## 快速开始

环境：Python 3.11 + [faster-whisper](https://github.com/SYSTRAN/faster-whisper) + CUDA（CPU 也可跑，改 `--device cpu`）。

```bash
# 1. 录音放进 data/audio/（文件名 cq_001.wav ... cq_024.wav）

# 2. 跑基线
python scripts/01_transcribe.py --model large-v3
python scripts/02_evaluate.py results/transcript_large-v3.json

# 3. 一键跑完整实验矩阵
python scripts/03_optimize.py
```

## 评测指标

采用**字错率 CER (Character Error Rate)**，越低越好：`CER = (替换+删除+插入) / 总字数`。中文按单字切分计算。

## 实验结果（CER，越低越好）

| 方案 | 总体 | A方言词 | B地名 | C人名 | D口语 |
|---|---|---|---|---|---|
| E0 large-v3 | 18.0% | 11.8% | 21.0% | 13.3% | 27.0% |
| **E1 large-v3+词表** | **15.9%** | **7.1%** | **14.3%** | 15.9% | 27.0% |
| E2 small | 24.3% | 15.3% | 27.6% | 24.8% | 29.2% |
| E3 small+词表 | 19.5% | 15.3% | 17.1% | 16.8% | 30.3% |

![对比图](results/cer_comparison.png)

## 结论

- **模型规模决定性**：large-v3 比 small 整体 CER 低约 6 个百分点，地名/人名优势明显。
- **词表注入有效但对症**：方言词、地名大幅改善；但 large-v3 加词表后**人名反而略升**，说明优化不是无脑叠加，需分类验证。
- **口语最难**：所有方案都在 ~27-30%，文本层手段救不了连读吞音，需前端/微调。

详见 [实验报告](report/实验报告.md)。
