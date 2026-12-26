# 大模型算法知识库

**[在线学习](https://dongyifan-1.github.io/llm-algo-notes/)　·　[直接做预测实验](https://dongyifan-1.github.io/llm-algo-notes/实验/预测下一个词元.html)　·　[逐课阅读与练习](docs/00-导航/按问题找资料.md)**

用「我爱喝茶」学会第一次预测。先看模型把多少概率给了水和茶，再比较训练一步和调整采样温度的区别。[第一周安排](docs/00-导航/从这里开始.md)从 30 分钟的练习开始，不需要显卡或模型账号。

## 目前可以学什么

| 主题 | 阅读入口 |
|---|---|
| 第 1 至 4 课 | [训练全景](docs/01-全景图/01-大模型训练全景与算法地图.md) · [注意力](docs/02-大模型基础/01-Transformer与注意力机制.md) · [解码](docs/02-大模型基础/02-生成与解码策略.md) · [位置编码](docs/02-大模型基础/03-位置编码-RoPE与ALiBi.md) |
| 第 5 至 8 课 | [归一化与残差](docs/02-大模型基础/04-归一化激活与残差.md) · [稀疏专家](docs/02-大模型基础/05-MoE与稀疏专家.md) · [多模态](docs/02-大模型基础/06-多模态模型.md) · [长上下文](docs/02-大模型基础/07-长上下文与下一代架构.md) |
| 监督微调 | [用同一句话手算两种损失](docs/03-预训练与微调/实验-标签和损失.md)，再读配套的 LoRA 代码 |
| 后续课程 | [40 课路线](docs/00-导航/学习路线.md)涵盖预训练、强化学习、对齐、推理、工程和评测。前 8 课有完整讲义，后续提供提纲、分课阅读和练习 |
| 复习 | [30 道复习题](docs/复盘/复习题库.md) · [第一周空白记录表](docs/复盘/第一周实验记录.md) · [数学速查](docs/00-导航/数学速查.md) |

每一课都可以回到 [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized/blob/master/README.md#header-1) 查看原图，按问题查找 [llm-action](https://github.com/liguodongiot/llm-action) 的实践材料，以及[教材和论文](docs/00-导航/资料索引.md)。

## 在本地复现实验

下载仓库，进入仓库根目录。以下三个算例只使用 Python 标准库。互动页面也可以用浏览器直接打开 `docs/实验/预测下一个词元.html`。

```bash
python3 -B docs/实验/next_token.py
python3 -B docs/实验/decoder.py
python3 -B docs/实验/extensions.py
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
