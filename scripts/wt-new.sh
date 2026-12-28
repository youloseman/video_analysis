#!/bin/sh
# Start one task in its own worktree, always from a fresh origin/main.
#
#   scripts/wt-new.sh knee-gate
#   -> E:/PROJECTS/va_knee-gate on branch knee-gate, seeded HANDOFF.md
#
# Why from origin/main and not local main: local main is routinely behind (it
# was 38 commits behind on 2026-12-28, so the whole Workbench board was missing
# from the tree). A worktree branched off a stale main rebases or conflicts.

set -e

topic="$1"
if [ -z "$topic" ]; then
	echo "usage: scripts/wt-new.sh <topic>" >&2
	echo "  topic becomes both the branch name and E:/PROJECTS/va_<topic>" >&2
	exit 1
fi

case "$topic" in
	main|master|dev)
		echo "wt-new: '$topic' is a protected branch name." >&2
		exit 1
		;;
esac

root=$(git rev-parse --show-toplevel)
dir="E:/PROJECTS/va_$topic"

if [ -e "$dir" ]; then
	echo "wt-new: $dir already exists." >&2
	exit 1
fi

if git -C "$root" show-ref --verify --quiet "refs/heads/$topic"; then
	echo "wt-new: branch '$topic' already exists. Pick another topic, or reuse it:" >&2
	echo "  git worktree add $dir $topic" >&2
	exit 1
fi

echo "wt-new: fetching origin"
git -C "$root" fetch origin --quiet

git -C "$root" worktree add "$dir" -b "$topic" origin/main

cat > "$dir/HANDOFF.md" <<HANDOFF
# HANDOFF — $topic

Worktree: $dir
Ветка: $topic (от origin/main)

При 65-70% контекста заполнить и остановиться. Шаблон и правила - в CLAUDE.md.

**Задача:**
**Сделано:**
**Не закоммичено:**
**Гейты:** ruff / pytest / eslint - не запускались
**Следующий шаг:**
**Тупики:**
**Ждёт Артура:**
HANDOFF

echo ""
echo "ready: $dir"
echo "  branch $topic from origin/main ($(git -C "$root" rev-parse --short origin/main))"
echo "  when it ships: scripts/wt-sweep.sh --remove"
