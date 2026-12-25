# 大模型算法知识库

🌐 在线站点：**<https://dongyifan-1.github.io/llm-algo-notes/>**

以 [LLM-RL-Visualized](https://github.com/changyeyu/LLM-RL-Visualized) 为原理主线、[llm-action](https://github.com/liguodongiot/llm-action) 为工程副线，按 8 个阶段、40 课系统学习大模型算法的 Markdown 笔记库。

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
