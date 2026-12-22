#!/usr/bin/env bash
# Keeps thesis_latex/ and the Overleaf repository (clone in rpm-thesis-text/) in step.
#
# Both sides may change: the text is written in docs/thesis/*.md and turned into LaTeX by md2tex.py, and edits also arrive from
# Overleaf. So every push first fetches and merges what Overleaf has, and a push is refused while the LaTeX holds text
# that the drafts do not give (the next md2tex.py run would lose it). Nothing is ever force-pushed.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT_DIR/thesis_latex"
REPO_DIR="$ROOT_DIR/rpm-thesis-text"
OPEN="$REPO_DIR/.git/overleaf_merge"               # exists between a merge and its copy to thesis_latex/
GENERATED='^(chapters/|abstract-english\.tex$)'    # written by md2tex.py

RSYNC_EXCLUDES=(
  --exclude='.git/'
  --exclude='.gitignore'
  --exclude='md2tex.py'
  --exclude='.md2tex_state.json'
  --exclude='keywords-english.txt'
  --exclude='sync_overleaf.sh'
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='*.aux'
  --exclude='*.bbl'
  --exclude='*.blg'
  --exclude='*.fdb_latexmk'
  --exclude='*.fls'
  --exclude='*.lof'
  --exclude='*.log'
  --exclude='*.lot'
  --exclude='*.out'
  --exclude='*.synctex.gz'
  --exclude='*.toc'
  --exclude='/main.pdf'
)

usage() {
  echo "Usage: $(basename "$0") <command>

  pull         Fetch the Overleaf edits and merge them with thesis_latex/ (stops if both sides changed the same lines)
  finish       After a conflict was resolved and committed in rpm-thesis-text/: copy the merged files to thesis_latex/
  push [msg]   pull first, then commit and push thesis_latex/ (refused while the drafts lack edits made in Overleaf)
  status       Show what differs, changing nothing"
}

repo() { git -C "$REPO_DIR" "$@"; }
copy_to_repo() { rsync -ac --delete "${RSYNC_EXCLUDES[@]}" "$SRC_DIR/" "$REPO_DIR/"; }
copy_to_source() { rsync -ac --delete "${RSYNC_EXCLUDES[@]}" "$REPO_DIR/" "$SRC_DIR/"; }
merging() { repo rev-parse -q --verify MERGE_HEAD >/dev/null; }
stop() { echo "$1" >&2; exit "${2:-1}"; }

commit_all() {
  repo add -A
  repo diff --cached --quiet || repo commit -q -m "$1"
}

ready() {
  if merging; then stop "A merge is still open in rpm-thesis-text/. Resolve it, commit it there, then run: $0 finish" 2; fi
  if [[ -f "$OPEN" ]]; then stop "The merged version was not copied back yet. Run: $0 finish" 2; fi
  if [[ "$(repo branch --show-current)" != main ]]; then stop "rpm-thesis-text/ is not on main."; fi
  if [[ -n "$(repo status --porcelain)" ]]; then
    stop "rpm-thesis-text/ has uncommitted changes. Look at them first: git -C rpm-thesis-text status"
  fi
}

finish() {
  if merging; then stop "The merge is not committed yet." 2; fi
  if [[ ! -f "$OPEN" ]]; then echo "No merge to finish."; return; fi
  local base theirs changed
  read -r base theirs < "$OPEN"
  if ! repo merge-base --is-ancestor "$theirs" HEAD; then stop "The Overleaf edits are not merged yet." 2; fi
  copy_to_source
  rm "$OPEN"
  echo "Merged. Changed in Overleaf:"
  repo --no-pager diff --stat "$base" "$theirs"
  changed="$(repo diff --name-only "$base" "$theirs" | grep -E "$GENERATED" || true)"
  if [[ -n "$changed" ]]; then
    echo "Carry the edits to these files into docs/thesis/ (git -C rpm-thesis-text diff $base $theirs):"
    echo "$changed"
  fi
}

pull() {
  ready
  repo fetch -q origin
  if repo merge-base --is-ancestor origin/main HEAD; then echo "Nothing new from Overleaf."; return; fi
  local base theirs
  base="$(repo merge-base HEAD origin/main)"
  theirs="$(repo rev-parse origin/main)"
  copy_to_repo                                     # our side of the merge, so that nothing local is overwritten
  commit_all "Thesis LaTeX before merging the Overleaf edits"
  echo "$base $theirs" > "$OPEN"
  if ! repo merge -q --no-edit origin/main; then
    echo "Both sides changed the same lines:" >&2
    repo --no-pager diff --name-only --diff-filter=U >&2
    stop "Resolve them in rpm-thesis-text/, commit there, then run: $0 finish" 2
  fi
  finish
}

if [[ ! -d "$REPO_DIR/.git" ]]; then stop "Error: $REPO_DIR is not initialized as a git repo."; fi
cd "$ROOT_DIR"

case "${1:-}" in
  pull) pull ;;
  finish) finish ;;
  push)
    pull
    if ! python3 "$SRC_DIR/md2tex.py" --check; then
      stop "Not pushed. Carry the Overleaf edits into docs/thesis/ and run md2tex.py (or only run it, if the drafts are newer)."
    fi
    copy_to_repo
    commit_all "${2:-Sync thesis LaTeX from thesis_latex/}"
    if [[ "$(repo rev-parse HEAD)" == "$(repo rev-parse origin/main)" ]]; then echo "Nothing to push."; exit 0; fi
    repo push origin main                          # GitHub refuses it if Overleaf pushed in the meantime: run push again
    ;;
  status)
    repo fetch -q origin
    echo "=== Overleaf commits not merged yet ==="; repo --no-pager log --oneline HEAD..origin/main
    echo "=== thesis_latex/ against rpm-thesis-text/ ==="; rsync -rlnci --delete "${RSYNC_EXCLUDES[@]}" "$SRC_DIR/" "$REPO_DIR/"
    echo "=== LaTeX against the drafts ==="; python3 "$SRC_DIR/md2tex.py" --check || true
    ;;
  *) usage; exit 1 ;;
esac
