#!/usr/bin/env bash
# 首次发布：在 dongyifan-1 账号下创建公开仓库、开启 Pages（workflow 模式）、推送 main。
# 用法：~/dev/llm-algo-notes/scripts/first-publish.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OWNER_REPO="dongyifan-1/llm-algo-notes"
cd "$REPO"

if ! command -v gh >/dev/null 2>&1; then
  echo "没有找到 gh 命令，请先安装 GitHub CLI：brew install gh" >&2
  exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
  echo "gh 尚未登录，请先运行：gh auth login" >&2
  exit 1
fi

if git remote get-url origin >/dev/null 2>&1; then
  echo "==> origin 已存在：$(git remote get-url origin)"
else
  echo "==> 创建公开仓库 $OWNER_REPO"
  gh repo create "$OWNER_REPO" --public --source=. --remote=origin \
    --description "大模型算法知识库：40 课学习路线 + 笔记（MkDocs Material 站点）"
fi

echo "==> 开启 GitHub Pages（GitHub Actions 作为来源）"
if gh api repos/$OWNER_REPO/pages >/dev/null 2>&1; then
  echo "    Pages 已经开启，跳过"
else
  gh api -X POST repos/$OWNER_REPO/pages -f build_type=workflow >/dev/null
  echo "    Pages 已开启"
fi

echo "==> 推送 main"
git push -u origin main

echo "==> 完成。1–2 分钟后站点：https://dongyifan-1.github.io/llm-algo-notes/"
echo "    构建进度：https://github.com/dongyifan-1/llm-algo-notes/actions"
