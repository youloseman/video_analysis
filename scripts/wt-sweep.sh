#!/bin/sh
# Report every worktree and branch, and optionally remove the finished ones.
#
#   scripts/wt-sweep.sh            report only, changes nothing
#   scripts/wt-sweep.sh --remove   also remove worktrees that are merged AND clean,
#                                  then delete every merged branch
#
# "Merged" means contained in origin/main. "Clean" means no tracked change and
# no untracked file, which is what `git worktree remove` refuses to discard.
# Nothing with pending work is ever touched: git itself is the second guard,
# and branches go with `git branch -d`, never -D.
#
# On 2026-12-28 this repository carried 34 worktrees and 124 branches, 93 of
# them fully merged and dead. Run this after every ship and the pile stays flat.

set -e

remove=0
[ "$1" = "--remove" ] && remove=1

root=$(git rev-parse --show-toplevel)
git -C "$root" fetch origin --quiet

main=$(git -C "$root" rev-parse origin/main)
printf 'origin/main %s\n\n' "$(git -C "$root" rev-parse --short origin/main)"

printf '%-46s %-28s %-9s %s\n' WORKTREE BRANCH MERGED PENDING

git -C "$root" worktree list --porcelain | awk '/^worktree /{print $2}' | while read -r wt; do
	[ "$wt" = "$root" ] && continue

	br=$(git -C "$wt" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "?")
	head=$(git -C "$wt" rev-parse HEAD 2>/dev/null || echo "")
	[ "$br" = "HEAD" ] && br="(detached)"

	if [ -n "$head" ] && git -C "$root" merge-base --is-ancestor "$head" "$main" 2>/dev/null; then
		merged=yes
	else
		merged=no
	fi

	pending=$(git -C "$wt" status --porcelain 2>/dev/null | wc -l | tr -d ' ')

	printf '%-46s %-28s %-9s %s\n' "$wt" "$br" "$merged" "$pending"

	if [ "$remove" = "1" ] && [ "$merged" = "yes" ] && [ "$pending" = "0" ]; then
		if git -C "$root" worktree remove "$wt" 2>/dev/null; then
			echo "    removed"
		else
			echo "    kept: git refused (locked, or in use)"
		fi
	fi
done

if [ "$remove" = "1" ]; then
	git -C "$root" worktree prune
	echo ""
	echo "deleting merged branches"
	held=$(git -C "$root" worktree list --porcelain | awk '/^branch /{gsub("refs/heads/","",$2); print $2}')
	git -C "$root" branch --merged origin/main --format='%(refname:short)' \
	| grep -vx main \
	| while read -r b; do
		if printf '%s\n' "$held" | grep -qx "$b"; then
			echo "    held by a worktree: $b"
		else
			git -C "$root" branch -d "$b" >/dev/null 2>&1 && echo "    deleted $b" || echo "    kept $b"
		fi
	done
else
	echo ""
	echo "report only. Re-run with --remove to clear the finished ones."
	echo "merged branches with no worktree: $(
		held=$(git -C "$root" worktree list --porcelain | awk '/^branch /{gsub("refs/heads/","",$2); print $2}')
		git -C "$root" branch --merged origin/main --format='%(refname:short)' | grep -vx main \
		| grep -vxF "$held" 2>/dev/null | wc -l | tr -d ' '
	)"
fi
