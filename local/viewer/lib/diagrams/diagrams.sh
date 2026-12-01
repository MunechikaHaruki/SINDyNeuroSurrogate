#!/usr/bin/env bash
# lib/<種類>/ の図を、out/<種類>/ に SVG（ビューアの ../diagram.svelte とスライド用）と PDF（論文用）で書き出す。
# .typ は Typst で組み、.py（Schemdraw の回路図）は uv で走らせる。lib/parts/ は部品なので組まない。
set -euo pipefail
cd "$(dirname "$0")"
for f in lib/*/*.typ lib/*/*.py; do
  kind=$(basename "$(dirname "$f")")
  [ "$kind" = parts ] && continue
  mkdir -p "out/$kind"
  case "$f" in
    *.typ)
      name=$(basename "$f" .typ)
      typst compile --root . "$f" "out/$kind/$name.svg"
      typst compile --root . "$f" "out/$kind/$name.pdf"
      ;;
    *.py)
      uv run --quiet "$f" "out/$kind"
      ;;
  esac
done
