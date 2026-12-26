# 大语言模型算法原理与实践

[在线阅读](https://dongyifan-1.github.io/llm-algo-notes/) · [第 1 章](docs/教材/ch01.md) · [1.5 交叉熵互动实验](https://dongyifan-1.github.io/llm-algo-notes/教材/ch01/#loss) · [全书目录](docs/00-导航/学习路线.md)

从一句话的下一个词元开始，手算一次损失，观察一次模型更新。随后拆开 Transformer，再学习微调、强化学习和对齐。用同一张购物小票比较决策、奖励和策略。最后用对照实验检验算法是否有效。

## 八篇 26 章

| 篇 | 选择章节 |
|---|---|
| 基础篇 | [数学与编程](docs/教材/ch00.md) |
| 第一篇 | [模型怎样学](docs/教材/ch01.md) · [分词与嵌入](docs/教材/ch02.md) · [预测下一个词元](docs/教材/ch03.md) |
| 第二篇 | [注意力](docs/教材/ch04.md) · [多头变体](docs/教材/ch05.md) · [位置与残差](docs/教材/ch06.md) · [完整架构](docs/教材/ch07.md) |
| 第三篇 | [预训练](docs/教材/ch08.md) · [监督微调](docs/教材/ch09.md) · [LoRA 与 PEFT](docs/教材/ch10.md) |
| 第四篇 | [决策与回报](docs/教材/ch11.md) · [价值学习](docs/教材/ch12.md) · [策略梯度](docs/教材/ch13.md) |
| 第五篇 | [奖励模型](docs/教材/ch14.md) · [PPO](docs/教材/ch15.md) · [DPO](docs/教材/ch16.md) · [GRPO](docs/教材/ch17.md) · [可验证奖励](docs/教材/ch18.md) |
| 第六篇 | [生成与解码](docs/教材/ch19.md) · [复杂推理](docs/教材/ch20.md) |
| 第七篇 | [训练优化](docs/教材/ch21.md) · [分布式训练](docs/教材/ch22.md) · [推理与部署](docs/教材/ch23.md) |
| 第八篇 | [模型评测](docs/教材/ch24.md) · [模型架构](docs/教材/ch25.md) · [论文复现](docs/教材/ch26.md) |

[14 课基础练习](docs/00-基础准备/学习地图.md)和[40 课配套讲义](docs/00-导航/课程与实验.md)保留原编号和网址。每章末尾可找到配套练习和完整程序。[按问题查找原图和论文](docs/00-导航/按问题找资料.md)。

## 速查与笔记

[算法百科](docs/00-导航/算法百科.md)　·　[数学公式库](docs/00-导航/数学速查.md)　·　[中英文术语表](docs/00-导航/术语表.md)　·　[算法对比库](docs/00-导航/算法对比.md)　·　[代码实验室](docs/00-导航/代码实验室.md)　·　[个人学习笔记](docs/00-导航/学习笔记.md)

在线笔记保存在当前浏览器，可导出 Markdown。本地个人记录不随课程发布。

## 在本地复现实验

下载仓库后进入根目录。建议使用 Python 3.10 或更高版本。基础篇与 26 份章节程序只用标准库，另附的 `torch_loss.py` 需要 PyTorch。[全部章节代码](docs/实验/教材/)与原主课实验可以分开运行。

```bash
python3 -B docs/实验/教材/ch01.py
python3 -B docs/实验/教材/ch17.py
python3 -B docs/实验/教材/ch26.py
python3 -B docs/实验/next_token.py
python3 -B docs/实验/逐课/check_all.py
```

阅读参考包括 [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized) 与 [llm-action](https://github.com/liguodongiot/llm-action)。详见[资料索引](docs/00-导航/资料索引.md)。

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

把私人的课堂作答放入笔记根目录的 `个人记录/`。同步会跳过这个目录、草案、进度表和个人复盘记录。检查改动后运行以下脚本发布课程。

```bash
./scripts/publish.sh
```

## 说明

- 笔记源文件在 iCloud：`~/Library/Mobile Documents/com~apple~CloudDocs/大模型算法学习`
- 站点用 [MkDocs Material](https://squidfunk.github.io/mkdocs-material/) 构建，数学公式用 MathJax，流程图用 Mermaid。
