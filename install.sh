#!/usr/bin/env bash
# install.sh: sets up this repository on a fresh Ubuntu machine with two RTX 5080 cards.
# Every stage can run alone and can run again: it checks what is already in place and skips it.
#
#   ./install.sh                         stages deps cuda sources build models scripts
#   ./install.sh --stage build           one stage (repeat --stage, or give a comma list)
#   ./install.sh --skip models           all default stages except models
#   ./install.sh --only qwen4            sources, build and models for one server only
#   ./install.sh --dry-run               print every action, change nothing
#   ./install.sh --dry-run --fresh       the same, as if nothing were installed yet (shows every command)
#   ./install.sh --with-driver           also install the NVIDIA open driver (asks for confirmation)
#   ./install.sh --with-p2p-driver       also install the P2P driver keys (asks for confirmation)
#
# Stages:
#   deps     system packages (apt, sudo)
#   cuda     NVIDIA CUDA repository, CUDA toolkit 13.5 and NCCL (apt, sudo)
#   driver   NVIDIA open kernel driver (apt, sudo, reboot). Not in the default list.
#   p2p      /etc/modprobe.d/nvidia-p2p.conf with the rtx-p2p registry keys (sudo, reboot). Not in the default list.
#   sources  Qwen4: checks the vendored tree. Qwen 3.8: fetches the upstream base commit and applies the patch.
#   build    builds both servers (servers/<name>/build.sh), including the MMQ variant of the Qwen4 binary
#   models   downloads the GGUF files of models/manifest.tsv into MODELS_DIR and checks size and sha256
#   scripts  makes the run scripts executable, creates RUN_DIR and checks that everything is in place
#
# Environment:
#   MODELS_DIR           model folder (default <repo>/models)
#   BUILD_JOBS           parallel build jobs (default: number of CPUs)
#   CUDA_HOME            CUDA toolkit used by the build (default /usr/local/cuda-13.5)
#   CUDA_PKG             CUDA toolkit package (default cuda-toolkit-13-5)
#   NCCL_VERSION         apt version of libnccl2/libnccl-dev (default 2.32.7-1+cuda13.5, empty = newest)
#   NVIDIA_OPEN_VERSION  apt version of nvidia-open (default 620.70.10-1ubuntu1, empty = newest)
#   CUDA_REPO_DISTRO     NVIDIA repository name (default from /etc/os-release, e.g. ubuntu2604)
#   QWEN38_BASE_REPO     git URL of upstream llama.cpp (default https://github.com/ggml-org/llama.cpp)
#   REBUILD=1            build again even if the binary exists
#   SKIP_SHA256=1        check only the size of model files that are already present
#   BIN_LINK_DIR         if set, the scripts stage links tools/server.sh there as chat-localhost-server
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
MODELS_DIR=${MODELS_DIR:-$REPO_ROOT/models}
RUN_DIR=${RUN_DIR:-$REPO_ROOT/run}
BUILD_JOBS=${BUILD_JOBS:-$(nproc)}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.5}
CUDA_PKG=${CUDA_PKG:-cuda-toolkit-13-5}
NCCL_VERSION=${NCCL_VERSION-2.32.7-1+cuda13.5}
NVIDIA_OPEN_VERSION=${NVIDIA_OPEN_VERSION-620.70.10-1ubuntu1}
QWEN38_BASE_REPO=${QWEN38_BASE_REPO:-}
export MODELS_DIR BUILD_JOBS CUDA_HOME

DEFAULT_STAGES="deps cuda sources build models scripts"
ALL_KNOWN="deps cuda driver p2p sources build models scripts"
STAGES=""; SKIPS=""; ONLY="qwen4 qwen38"; DRY=0; FRESH=0; YES=0; WITH_DRIVER=0; WITH_P2P=0

usage() { sed -n '2,39p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case $1 in
    --stage) STAGES="$STAGES ${2//,/ }"; shift 2 ;;
    --stage=*) v=${1#*=}; STAGES="$STAGES ${v//,/ }"; shift ;;
    --skip) SKIPS="$SKIPS ${2//,/ }"; shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --fresh) FRESH=1; shift ;;
    --yes) YES=1; shift ;;
    --with-driver) WITH_DRIVER=1; shift ;;
    --with-p2p-driver) WITH_P2P=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done
case $ONLY in qwen4|qwen38|"qwen4 qwen38") ;; *) echo "--only takes qwen4 or qwen38" >&2; exit 2 ;; esac
[ $FRESH = 1 ] && [ $DRY = 0 ] && { echo "--fresh works only with --dry-run" >&2; exit 2; }
STAGES=${STAGES# }
if [ -z "$STAGES" ] || [ "$STAGES" = all ]; then
  STAGES=$DEFAULT_STAGES
  [ $WITH_DRIVER = 1 ] && STAGES="deps cuda driver ${STAGES#deps cuda }"
  [ $WITH_P2P = 1 ] && STAGES="${STAGES/sources/p2p sources}"
fi
STAGES=${STAGES//all/$DEFAULT_STAGES}
for s in $STAGES; do [[ " $ALL_KNOWN " == *" $s "* ]] || { echo "unknown stage: $s" >&2; exit 2; }; done

SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
say() { printf '\n=== %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
run() {  # run a command, or print it in dry-run mode
  if [ $DRY = 1 ]; then printf '    [dry-run]'; printf ' %q' "$@"; printf '\n'; else printf '    +'; printf ' %q' "$@"; printf '\n'; "$@"; fi
}
confirm() {  # confirm "question": returns 0 on yes
  [ $DRY = 1 ] && { info "[dry-run] would ask: $1 [yes/no]"; return 1; }
  [ $YES = 1 ] && return 0
  local a; read -r -p "    $1 [yes/no] " a < /dev/tty || return 1
  [ "$a" = yes ]
}
present() { [ $FRESH = 0 ] && "$@"; }  # a check that --fresh turns into "not present"
existing_dir() { local d=$1; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; echo "$d"; }
lock_get() { sed -n "s/^$2=//p" "$1" | head -1; }
skipped() { [[ " $SKIPS " == *" $1 "* ]]; }
want() { [[ " $ONLY " == *" $1 "* ]]; }

# ---------------------------------------------------------------- deps
stage_deps() {
  say "deps: system packages"
  local pk=(build-essential cmake git curl wget ca-certificates python3 pkg-config libssl-dev ccache iproute2 util-linux)
  local miss=()
  for p in "${pk[@]}"; do present dpkg -s "$p" >/dev/null 2>&1 || miss+=("$p"); done
  if [ ${#miss[@]} = 0 ]; then info "all present: ${pk[*]}"; return; fi
  info "missing: ${miss[*]}"
  run $SUDO apt-get update
  run $SUDO apt-get install -y "${miss[@]}"
}

# ---------------------------------------------------------------- cuda
stage_cuda() {
  say "cuda: CUDA toolkit and NCCL from the NVIDIA repository"
  local distro=${CUDA_REPO_DISTRO:-}
  if [ -z "$distro" ]; then . /etc/os-release; distro="${ID}${VERSION_ID//./}"; fi
  local repo="https://developer.download.nvidia.com/compute/cuda/repos/$distro/x86_64"
  if present dpkg -s cuda-keyring >/dev/null 2>&1; then
    info "cuda-keyring present"
  else
    run mkdir -p "$RUN_DIR/downloads"
    run curl -fL --retry 3 -o "$RUN_DIR/downloads/cuda-keyring_1.1-1_all.deb" "$repo/cuda-keyring_1.1-1_all.deb"
    run $SUDO dpkg -i "$RUN_DIR/downloads/cuda-keyring_1.1-1_all.deb"
    run $SUDO apt-get update
  fi
  local pk=()
  if present test -x "$CUDA_HOME/bin/nvcc"; then info "toolkit present: $("$CUDA_HOME/bin/nvcc" --version | tail -1)"; else pk+=("$CUDA_PKG"); fi
  if present dpkg -s libnccl-dev >/dev/null 2>&1; then
    info "NCCL present: $(dpkg-query -W -f='${Version}' libnccl-dev)"
  elif [ -n "$NCCL_VERSION" ]; then pk+=("libnccl2=$NCCL_VERSION" "libnccl-dev=$NCCL_VERSION")
  else pk+=(libnccl2 libnccl-dev); fi
  [ ${#pk[@]} = 0 ] && return
  run $SUDO apt-get install -y "${pk[@]}"
}

# ---------------------------------------------------------------- driver
stage_driver() {
  say "driver: NVIDIA open kernel driver"
  local lic ver
  lic=$(present modinfo -F license nvidia 2>/dev/null || true); ver=$(present modinfo -F version nvidia 2>/dev/null || true)
  if [ "$lic" = "Dual MIT/GPL" ] && { [ -z "$NVIDIA_OPEN_VERSION" ] || [[ $NVIDIA_OPEN_VERSION == "$ver"* ]]; }; then
    info "open driver $ver installed, nothing to do"; return
  fi
  info "installed module: ${ver:-none} (license: ${lic:-none})"
  info "This stage will run: apt-get install -y nvidia-open${NVIDIA_OPEN_VERSION:+=$NVIDIA_OPEN_VERSION}"
  info "The RTX 5080 (Blackwell) works only with the open kernel modules. The closed flavour loads but finds no GPU."
  info "A reboot is needed afterwards. See docs/INSTALL.md, section Driver."
  if ! confirm "Install the NVIDIA open driver now?"; then info "driver stage not run"; return; fi
  run $SUDO apt-get install -y "nvidia-open${NVIDIA_OPEN_VERSION:+=$NVIDIA_OPEN_VERSION}"
  info "reboot, then check with: nvidia-smi"
}

# ---------------------------------------------------------------- p2p
stage_p2p() {
  say "p2p: registry keys that enable peer-to-peer between the two GeForce cards"
  local src=$REPO_ROOT/driver/nvidia-p2p.conf dst=/etc/modprobe.d/nvidia-p2p.conf
  if present cmp -s "$src" "$dst"; then info "$dst already installed"; return; fi
  info "This stage will copy driver/nvidia-p2p.conf to $dst. The file sets, for the stock open driver:"
  info "  nvidia NVreg_RegistryDwords=RMDisableFeatureDisablement=1;EnableResizableBar=1;RMForceP2PType=1;RMPcieP2PType=1;ForceP2P=0x11"
  info "  nvidia_uvm uvm_perf_thrashing_enable=0 (on this board peer reads return 0xffffffff, this keeps UVM from mapping pages remotely)"
  info "Needs in the BIOS: VT-d (IOMMU) off and Resizable BAR on. Takes effect after a reboot or a driver reload."
  info "Undo: sudo rm $dst and reboot. Without the keys both servers still run, see docs/INSTALL.md, section P2P."
  if ! confirm "Install the P2P keys now?"; then info "p2p stage not run"; return; fi
  run $SUDO install -m 0644 "$src" "$dst"
  info "reboot, then check with: grep RegistryDwords /proc/driver/nvidia/params ; nvidia-smi topo -p2p w"
}

# ---------------------------------------------------------------- sources
sources_qwen4() {
  info "qwen4: vendored tree servers/qwen4/llama.cpp"
  if [ $DRY = 1 ]; then info "[dry-run] tools/verify_sources.sh qwen4"; return; fi
  if git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    "$REPO_ROOT/tools/verify_sources.sh" qwen4
  else
    info "not a git checkout: the tree cannot be verified (clone the repository with git to verify it)"
  fi
}
sources_qwen38() {
  local d=$REPO_ROOT/servers/qwen38 lock=$REPO_ROOT/servers/qwen38/SOURCE.lock
  local base url tree_b tree_r patch psum src
  base=$(lock_get "$lock" BASE_COMMIT); url=${QWEN38_BASE_REPO:-$(lock_get "$lock" BASE_REPO)}
  tree_b=$(lock_get "$lock" BASE_TREE); tree_r=$(lock_get "$lock" RESULT_TREE)
  patch=$d/$(lock_get "$lock" PATCH); psum=$(lock_get "$lock" PATCH_SHA256); src=$d/$(lock_get "$lock" SRC_DIR)
  info "qwen38: upstream $base + $(basename "$patch") into servers/qwen38/llama.cpp"
  if present test -d "$src/.git" && [ "$(git -C "$src" rev-parse 'HEAD^{tree}' 2>/dev/null)" = "$tree_r" ]; then
    "$REPO_ROOT/tools/verify_sources.sh" qwen38 && return
  fi
  if [ -e "$src" ] && [ $DRY = 0 ]; then
    echo "    $src exists but is not the expected tree. Move it away and run the stage again." >&2; return 1
  fi
  [ "$(sha256sum "$patch" | cut -d' ' -f1)" = "$psum" ] || { echo "    patch sha256 mismatch: $patch" >&2; return 1; }
  run git init -q "$src"
  run git -C "$src" fetch --depth 1 "$url" "$base"
  run git -C "$src" -c advice.detachedHead=false checkout -q FETCH_HEAD
  if [ $DRY = 0 ]; then
    [ "$(git -C "$src" rev-parse 'HEAD^{tree}')" = "$tree_b" ] || { echo "    base tree mismatch" >&2; return 1; }
  fi
  run git -C "$src" apply --whitespace=nowarn "$patch"
  run git -C "$src" add -A -f
  run git -C "$src" -c user.name=chat_localhost -c user.email=chat_localhost@localhost commit -q -m "qwen38 v14 patch ($(basename "$patch"))"
  [ $DRY = 1 ] && return
  "$REPO_ROOT/tools/verify_sources.sh" qwen38
}
stage_sources() {
  say "sources"
  if want qwen4; then sources_qwen4; fi
  if want qwen38; then sources_qwen38; fi
}

# ---------------------------------------------------------------- build
build_one() {
  local name=$1 bin=$REPO_ROOT/servers/$1/bin t0 t1
  if present test -x "$bin/llama-server" && [ "${REBUILD:-0}" != 1 ]; then
    info "$name: $bin/llama-server exists (REBUILD=1 to build again)"; return
  fi
  t0=$(date +%s)
  if [ $DRY = 1 ]; then DRY_RUN=1 "$REPO_ROOT/servers/$name/build.sh" | sed 's/^/    [dry-run] /'; return; fi
  "$REPO_ROOT/servers/$name/build.sh"
  t1=$(date +%s); info "$name: built in $((t1 - t0)) s"
}
stage_build() {
  say "build (BUILD_JOBS=$BUILD_JOBS, CUDA_HOME=$CUDA_HOME)"
  if want qwen4; then build_one qwen4; fi
  if want qwen38; then build_one qwen38; fi
}

# ---------------------------------------------------------------- models
stage_models() {
  say "models into $MODELS_DIR"
  local need=0 srv rel size sum url f have
  while IFS=$'\t' read -r srv rel size sum url; do
    [[ $srv == \#* || -z $srv ]] && continue; want "$srv" || continue
    f=$MODELS_DIR/$rel; have=$(present stat -c %s "$f" 2>/dev/null || echo 0)
    [ "$have" = "$size" ] || need=$((need + size))
  done < "$REPO_ROOT/models/manifest.tsv"
  if [ $need -gt 0 ]; then
    run mkdir -p "$MODELS_DIR"
    local free; free=$(df -B1 --output=avail "$(existing_dir "$MODELS_DIR")" 2>/dev/null | tail -1 | tr -d " " || echo 0)
    info "to download: $need bytes, free: ${free:-unknown} bytes"
    if [ $DRY = 0 ] && [ -n "$free" ] && [ "$free" -lt "$need" ]; then echo "    not enough disk space in $MODELS_DIR" >&2; return 1; fi
  fi
  while IFS=$'\t' read -r srv rel size sum url; do
    [[ $srv == \#* || -z $srv ]] && continue; want "$srv" || continue
    f=$MODELS_DIR/$rel; have=$(present stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$have" = "$size" ]; then
      if [ "${SKIP_SHA256:-0}" = 1 ] || [ $DRY = 1 ]; then info "present (size ok): $rel"; continue; fi
      info "present, checking sha256: $rel"
      [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ] || { echo "    sha256 mismatch: $f (move it away and run again)" >&2; return 1; }
      info "ok: $rel"; continue
    fi
    [ "$have" = 0 ] || { echo "    $f has $have bytes, expected $size. Move it away and run again." >&2; return 1; }
    run mkdir -p "$(dirname "$f")"
    run curl -fL --retry 5 --retry-delay 10 -C - -o "$f.part" "$url"
    [ $DRY = 1 ] && continue
    [ "$(stat -c %s "$f.part")" = "$size" ] || { echo "    size mismatch after download: $f.part" >&2; return 1; }
    [ "$(sha256sum "$f.part" | cut -d' ' -f1)" = "$sum" ] || { echo "    sha256 mismatch after download: $f.part" >&2; return 1; }
    run mv "$f.part" "$f"; info "ok: $rel"
  done < "$REPO_ROOT/models/manifest.tsv"
}

# ---------------------------------------------------------------- scripts
stage_scripts() {
  say "scripts"
  run chmod +x "$REPO_ROOT"/servers/qwen4/serve.sh "$REPO_ROOT"/servers/qwen4/build.sh \
    "$REPO_ROOT"/servers/qwen38/serve.sh "$REPO_ROOT"/servers/qwen38/build.sh "$REPO_ROOT"/tools/*.sh "$REPO_ROOT/install.sh"
  run mkdir -p "$RUN_DIR"
  if [ -n "${BIN_LINK_DIR:-}" ]; then run ln -sfn "$REPO_ROOT/tools/server.sh" "$BIN_LINK_DIR/chat-localhost-server"; fi
  local n m
  for n in $ONLY; do
    if [ -x "$REPO_ROOT/servers/$n/bin/llama-server" ]; then info "$n: binary ok"; else info "$n: binary missing (stage build)"; fi
    m=$(awk -F'\t' -v s="$n" '$1==s{print $2}' "$REPO_ROOT/models/manifest.tsv" | head -1)
    if [ -f "$MODELS_DIR/$m" ]; then info "$n: model ok"; else info "$n: model missing in $MODELS_DIR (stage models)"; fi
    info "$n: start with  tools/server.sh start $n   stop with  tools/server.sh stop $n"
  done
}

say "chat_localhost install: stages [$STAGES]${SKIPS:+, skip [$SKIPS]}, servers [$ONLY]$([ $DRY = 1 ] && echo ', DRY RUN')"
info "repo: $REPO_ROOT  models: $MODELS_DIR  jobs: $BUILD_JOBS"
for s in $STAGES; do
  if skipped "$s"; then say "$s: skipped"; continue; fi
  "stage_$s"
done
say "done"
