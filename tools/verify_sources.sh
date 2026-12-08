#!/usr/bin/env bash
# verify_sources.sh [qwen4|qwen38|both]
# Checks that the source of each server is exactly the one recorded in servers/<srv>/SOURCE.lock.
#   qwen4  (vendored): the "mode blob path" listing of the git index of servers/qwen4/llama.cpp against
#                      LISTING_SHA256, and no change in the working tree against the index.
#   qwen38 (patch)   : the git tree of servers/qwen38/llama.cpp (made by the sources stage) against RESULT_TREE.
# Exit 0 = equal. Exit 1 = different or missing.
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
WHICH=${1:-both}

lock_get() { sed -n "s/^$2=//p" "$1" | head -1; }

verify_qwen4() {
  local lock=$REPO_ROOT/servers/qwen4/SOURCE.lock dir=servers/qwen4/llama.cpp
  local want omit got n
  want=$(lock_get "$lock" LISTING_SHA256); omit=$(lock_get "$lock" OMIT_REGEX)
  if ! git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "qwen4: $REPO_ROOT is not a git checkout, cannot verify the vendored tree" >&2; return 1
  fi
  if ! git -C "$REPO_ROOT" diff --quiet -- "$dir"; then
    echo "qwen4: FAIL, files under $dir differ from the git index:" >&2
    git -C "$REPO_ROOT" diff --stat -- "$dir" | tail -5 >&2; return 1
  fi
  got=$(git -C "$REPO_ROOT" ls-files -s -- "$dir" \
        | awk -F'\t' -v pre="$dir/" '{split($1,a," "); p=$2; sub("^" pre,"",p); print a[1]" "a[2]" "p}' \
        | grep -vE " ${omit#^}" | LC_ALL=C sort -k3)
  n=$(printf '%s\n' "$got" | grep -c .)
  got=$(printf '%s\n' "$got" | sha256sum | cut -d' ' -f1)
  if [ "$got" = "$want" ]; then
    echo "qwen4: OK, $n files, listing sha256 $got = fork $(lock_get "$lock" FORK_COMMIT | cut -c1-9) on $(lock_get "$lock" BASE_TAG)"
  else
    echo "qwen4: FAIL, listing sha256 $got, expected $want ($n files)" >&2; return 1
  fi
}

verify_qwen38() {
  local lock=$REPO_ROOT/servers/qwen38/SOURCE.lock src want got
  src=$REPO_ROOT/servers/qwen38/$(lock_get "$lock" SRC_DIR); want=$(lock_get "$lock" RESULT_TREE)
  [ -d "$src/.git" ] || { echo "qwen38: $src missing, run: ./install.sh --stage sources" >&2; return 1; }
  if [ -n "$(git -C "$src" status --porcelain --untracked-files=no)" ]; then
    echo "qwen38: FAIL, tracked files in $src were changed after the patch" >&2; return 1
  fi
  got=$(git -C "$src" rev-parse 'HEAD^{tree}')
  if [ "$got" = "$want" ]; then
    echo "qwen38: OK, tree $got = upstream $(lock_get "$lock" BASE_COMMIT | cut -c1-9) + $(lock_get "$lock" PATCH)"
  else
    echo "qwen38: FAIL, tree $got, expected $want" >&2; return 1
  fi
}

rc=0
case $WHICH in
  qwen4) verify_qwen4 || rc=1 ;;
  qwen38) verify_qwen38 || rc=1 ;;
  both) verify_qwen4 || rc=1; verify_qwen38 || rc=1 ;;
  *) echo "usage: $0 [qwen4|qwen38|both]" >&2; exit 2 ;;
esac
exit $rc
