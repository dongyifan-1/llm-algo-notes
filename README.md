# 大模型算法知识库

**从零开始学编程**　[直接上 P01](https://dongyifan-1.github.io/llm-algo-notes/00-基础准备/P01-第一行Python/) · [基础准备 14 课](docs/00-基础准备/学习地图.md) · [Jupyter 练习册](docs/实验/基础准备/foundations.ipynb) · [记录表](docs/复盘/基础准备记录.md)

从第一次运行 Python 开始，用 14 个小实验学习列表、矩阵、概率、梯度下降和反向传播。每课有图解、手算、代码改动和 4 道自测。最后用独立的训练和验证数据，比较一个小模型与初始基线。学过这部分可以直接进入 40 课主课。

**[在线学习](https://dongyifan-1.github.io/llm-algo-notes/)　·　[40 课讲义与实验](docs/00-导航/课程与实验.md)　·　[直接做预测实验](https://dongyifan-1.github.io/llm-algo-notes/实验/预测下一个词元.html)　·　[逐课阅读与练习](docs/00-导航/按问题找资料.md)**

用「我爱喝茶」学会第一次预测。先看模型把多少概率给了水和茶，再比较训练一步和调整采样温度的区别。[第一周安排](docs/00-导航/从这里开始.md)从 30 分钟的练习开始，不需要显卡或模型账号。

第 9 至 40 课每课有原理讲解、公式推导、图解、可运行的代码和 4 道带解析的自测题。可以先从[第 9 课](docs/03-预训练与微调/01-预训练目标与缩放定律.md)开始，或直接做[128 道逐课自测](docs/复盘/逐课自测.md)。

## 目前可以学什么

| 主题 | 阅读入口 |
|---|---|
| 基础准备 P01 至 P14 | [学习地图](docs/00-基础准备/学习地图.md) · [程序和练习册](docs/实验/基础准备/) · [训练与验证项目](docs/00-基础准备/P14-训练与验证小项目.md) |
| 第 1 至 4 课 | [训练全景](docs/01-全景图/01-大模型训练全景与算法地图.md) · [注意力](docs/02-大模型基础/01-Transformer与注意力机制.md) · [解码](docs/02-大模型基础/02-生成与解码策略.md) · [位置编码](docs/02-大模型基础/03-位置编码-RoPE与ALiBi.md) |
| 第 5 至 8 课 | [归一化与残差](docs/02-大模型基础/04-归一化激活与残差.md) · [稀疏专家](docs/02-大模型基础/05-MoE与稀疏专家.md) · [多模态](docs/02-大模型基础/06-多模态模型.md) · [长上下文](docs/02-大模型基础/07-长上下文与下一代架构.md) |
| 监督微调 | [用同一句话手算两种损失](docs/03-预训练与微调/实验-标签和损失.md)，再读配套的 LoRA 代码 |
| 第 9 至 13 课 | [预训练与微调](docs/03-预训练与微调/MOC-预训练与微调.md) · [为什么只教模型接下一个字，它却能学会长句？](docs/03-预训练与微调/01-预训练目标与缩放定律.md) |
| 第 14 至 19 课 | [强化学习基础](docs/04-强化学习基础/MOC-强化学习基础.md) · [回答问题时，直接交卷还是先检查一遍？](docs/04-强化学习基础/01-马尔可夫决策与价值.md) |
| 第 20 至 26 课 | [对齐算法](docs/05-对齐算法/MOC-对齐算法.md) · [只知道读者更喜欢回答甲，能训练出一个打分器吗？](docs/05-对齐算法/01-偏好数据与奖励模型.md) |
| 第 27 至 31 课 | [推理增强](docs/06-推理增强/MOC-推理增强.md) · [同一道题问五遍，再投票，会比只问一遍更可靠吗？](docs/06-推理增强/01-CoT与自洽性.md) |
| 第 32 至 37 课 | [工程与效率](docs/07-工程与效率/MOC-工程与效率.md) · [学习率明明大于零，为什么更新后权重纹丝不动？](docs/07-工程与效率/01-数值格式与混合精度.md) |
| 第 38 至 40 课 | [评测与架构](docs/09-评测与架构/MOC-评测与架构.md) · [一道题没改，只把两个答案交换顺序，裁判为什么会换一个赢家？](docs/09-评测与架构/01-基准评测与模型裁判.md) |
| 复习 | [30 道复习题](docs/复盘/复习题库.md) · [第一周空白记录表](docs/复盘/第一周实验记录.md) · [数学速查](docs/00-导航/数学速查.md) |

每一课都可以回到 [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-1) 查看原图，按问题查找 [llm-action](https://github.com/liguodongiot/llm-action) 的实践材料，以及[教材和论文](docs/00-导航/资料索引.md)。

## 在本地复现实验

下载仓库，进入仓库根目录。各课脚本只用 Python 标准库。练习册可以直接预览，需要运行时可用 Jupyter。可单独运行一课，或运行 `check_all.py` 检查第 9 至 40 课。互动页面也可以用浏览器直接打开 `docs/实验/预测下一个词元.html`。

```bash
python3 -B docs/实验/基础准备/p01.py
python3 -B docs/实验/基础准备/p14.py
python3 -B docs/实验/next_token.py
python3 -B docs/实验/decoder.py
python3 -B docs/实验/extensions.py
python3 -B docs/实验/逐课/lesson09.py
python3 -B docs/实验/逐课/check_all.py
```

## 仓库结构

| 路径 | 说明 |
|---|---|
| `docs/` | 笔记正文（由 iCloud 知识库同步而来，**不要直接改这里**） |
| `mkdocs.yml` | MkDocs Material 配置（导航、LaTeX、Mermaid） |
| `.github/workflows/deploy.yml` | push 到 `main` 后自动构建并部署到 GitHub Pages |
| `scripts/publish.sh` | 从 iCloud 知识库同步笔记并推送 |
| `scripts/first-publish.sh` | 首次发布：建仓库、开启 Pages、推送（只需跑一次） |

## 本地预览

```bash
pip install -r requirements.txt
mkdocs serve        # http://127.0.0.1:8000
```

## 更新笔记

在 iCloud 的 Obsidian 知识库里写完后：

```bash
./scripts/publish.sh
```

## 说明

- 笔记源文件在 iCloud：`~/Library/Mobile Documents/com~apple~CloudDocs/大模型算法学习`
- 站点用 [MkDocs Material](https://squidfunk.github.io/mkdocs-material/) 构建，数学公式用 MathJax，流程图用 Mermaid。
