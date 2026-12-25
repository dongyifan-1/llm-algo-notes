#!/usr/bin/env bash
# 把 iCloud 里的 Obsidian 笔记同步到本站仓库，提交并推送到 GitHub。
# 用法：./scripts/publish.sh            （默认用下面的 VAULT 路径）
#       VAULT=/path/to/vault ./scripts/publish.sh
set -euo pipefail

VAULT="${VAULT:-$HOME/Library/Mobile Documents/com~apple~CloudDocs/大模型算法学习}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SITE_URL="https://dongyifan-1.github.io/llm-algo-notes/"

if [ ! -d "$VAULT" ]; then
  echo "找不到笔记目录：$VAULT" >&2
  exit 1
fi

echo "==> 同步笔记：$VAULT -> $REPO/docs"
rsync -a --delete \
  --exclude '.git' --exclude '.obsidian' --exclude '.DS_Store' \
  --exclude 'README.md' --exclude 'index.md' --exclude 'javascripts' \
  "$VAULT/" "$REPO/docs/"
cp "$VAULT/README.md" "$REPO/docs/index.md"

cd "$REPO"
git add -A
if git diff --cached --quiet; then
  echo "==> 笔记没有变化，无需提交"
  exit 0
fi

git commit -m "notes: $(date '+%Y-%m-%d %H:%M')"
git push origin main 2>/dev/null || git push -u origin main

echo "==> 已推送，1–2 分钟后站点更新：$SITE_URL"
echo "    构建进度：https://github.com/dongyifan-1/llm-algo-notes/actions"
