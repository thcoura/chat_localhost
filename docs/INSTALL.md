# Installation details

## Machine this was built and measured on

| Part | Value |
|---|---|
| Board, CPU, RAM | Z790-P, Intel Core i9-14900K (32 threads), 96 GB DDR4 |
| GPUs | 2 x GeForce RTX 5080 16 GB (Blackwell, sm_120). GPU0 in the CPU slot (PCIe 5.0 x16), GPU1 in the chipset slot (PCIe 4.0 x4) |
| BIOS | VT-d (IOMMU) off, Resizable BAR on |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-44-generic |
| Driver | NVIDIA open kernel modules 620.70.10 (package `nvidia-open`) |
| CUDA | 13.5 (nvcc V13.5.37), NCCL 2.32.7 |
| Toolchain | GCC 15.2.0, CMake 4.2.3 |

Other hardware works if it has two CUDA GPUs with 16 GB each, but the context sizes, the MMQ variant and the
CPU pinning were tuned and measured only on this machine. The builds target sm_120 only
(`CMAKE_CUDA_ARCHITECTURES=120`). Change that in `servers/<name>/build.sh` for other cards.

## install.sh

```
./install.sh [--stage S]... [--skip S]... [--only qwen4|qwen38] [--dry-run] [--yes] [--with-driver] [--with-p2p-driver]
```

| Stage | Default | What it does | Needs |
|---|---|---|---|
| `deps` | yes | apt packages: build-essential, cmake, git, curl, wget, python3, pkg-config, libssl-dev, ccache, iproute2 | sudo |
| `cuda` | yes | NVIDIA CUDA apt repository (cuda-keyring), `cuda-toolkit-13-5`, `libnccl2` and `libnccl-dev` | sudo |
| `driver` | no, `--with-driver` | `nvidia-open` (open kernel modules). Asks for confirmation | sudo, reboot |
| `p2p` | no, `--with-p2p-driver` | copies `driver/nvidia-p2p.conf` to `/etc/modprobe.d/`. Asks for confirmation | sudo, reboot, BIOS settings |
| `sources` | yes | Qwen4: checks the vendored tree against `servers/qwen4/SOURCE.lock`. Qwen 3.8: fetches the upstream base commit into `servers/qwen38/llama.cpp`, applies `servers/qwen38/patches/qwen38_v14.diff` and checks the resulting git tree | git, network |
| `build` | yes | `servers/qwen4/build.sh` and `servers/qwen38/build.sh`. Output in `servers/<name>/bin` | CUDA, network for the prebuilt web UI (the API works without it) |
| `models` | yes | downloads `models/manifest.tsv` into `MODELS_DIR`, resumes partial downloads, checks size and sha256 | 44 GB of disk, network |
| `scripts` | yes | makes the scripts executable, creates `run/`, reports what is missing | |

Every stage checks first and skips what is in place, so the script can run again after a failure.
`--dry-run` prints each command without running it.

Environment variables: `MODELS_DIR` (default `<repo>/models`), `BUILD_JOBS` (default: all CPUs), `CUDA_HOME`
(default `/usr/local/cuda-13.5`), `CUDA_PKG`, `NCCL_VERSION`, `NVIDIA_OPEN_VERSION`, `CUDA_REPO_DISTRO`,
`QWEN38_BASE_REPO`, `REBUILD=1`, `SKIP_SHA256=1`, `BIN_LINK_DIR`. The header of `install.sh` describes each one.

A build takes long because the CUDA backend has many FlashAttention template instances
(`GGML_CUDA_FA_ALL_QUANTS=ON`). On the measured machine, from a fresh clone with 12 jobs and no compiler cache:
Qwen4 735 s, Qwen 3.8 676 s. Each build directory takes about 470 MB and each `bin/` about 175 MB.

## Driver

The RTX 5080 needs the NVIDIA open kernel modules. The closed flavour loads but `nvidia-smi` finds no GPU.
`./install.sh --stage driver` installs `nvidia-open` from the NVIDIA repository (pinned to the measured version,
`NVIDIA_OPEN_VERSION=` for the newest). Reboot afterwards.

On the measured machine the display runs on the integrated Intel GPU and both NVIDIA cards are compute only. That
setup (blacklisting `nvidia_drm` and `nvidia_modeset`) is desktop specific and not done by the installer.

## P2P

The tensor split of both servers sums partial results of the two cards twice per layer (all-reduce). The fork
does this by peer-to-peer writes between the cards (`GGML_CUDA_AR_P2P=7`). GeForce cards have P2P disabled by the
driver. It is enabled with registry keys of the stock open driver, found by the rtx-p2p project
(https://github.com/kacper-daftcode/rtx-p2p). No modified kernel module is used. On driver 620 five keys are needed
(two more than the rtx-p2p README). `./install.sh --stage p2p` installs them:

```
options nvidia NVreg_RegistryDwords="RMDisableFeatureDisablement=1;EnableResizableBar=1;RMForceP2PType=1;RMPcieP2PType=1;ForceP2P=0x11"
options nvidia_uvm uvm_perf_thrashing_enable=0
```

Conditions found on this board (vault/p2p_dual_rtx5080/README.md and RELATORIO_P2P.md):
- P2P writes work in both directions. P2P reads return `0xffffffff` without an error, because the Intel desktop
  platform does not route reads between the CPU port and the chipset port. The fork only writes.
- With the UVM thrashing mitigation on, a page used by both cards can be mapped remotely and read as `0xffffffff`.
  The second line turns that off.
- VT-d must be off and Resizable BAR on in the BIOS.

Check after a reboot: `grep RegistryDwords /proc/driver/nvidia/params` and `nvidia-smi topo -p2p w`.
Undo: `sudo rm /etc/modprobe.d/nvidia-p2p.conf` and reboot.

### Without the P2P keys

Both servers start and give the same kind of output. The switch that selects the path is `GGML_CUDA_AR_P2P`: when
the cards have no peer access the fork prints `GGML_CUDA_AR_P2P=7 ignored: no peer access between the two GPUs` and
falls back to the all-reduce staged through host memory, the same as `GGML_CUDA_AR_P2P=0`
(`servers/qwen4/llama.cpp/ggml/src/ggml-cuda/allreduce.cu`).

Cost, measured once on Qwen3.8-27B with an early version of the patch (2026-12-02,
`vault/p2p_dual_rtx5080/llama_p2p_ar/results_v2/RESUMO.md`, llama-bench, `-sm tensor`):

| | pp512, depth 0 | tg128, depth 0 | pp512, depth 32K | tg128, depth 32K |
|---|---|---|---|---|
| all-reduce through host memory (no P2P) | 1737 tok/s | 89.42 tok/s | 1519 tok/s | 80.31 tok/s |
| P2P hybrid copy + overlap (patch v3) | 2401 tok/s | 92.66 tok/s | 1997 tok/s | 82.94 tok/s |

So without P2P prefill was 24 to 28 % slower and generation 3 to 4 % slower in that test. The current versions of
both servers were not measured without P2P. With upstream llama.cpp (no fork) the P2P keys change nothing (below
0.2 %), because upstream does not use peer access for its all-reduce.

## CPU pinning

The Qwen4 measurements ran with the server on logical CPUs 14 and 15 (the two fastest cores of the i9-14900K), the
main thread alone on 14 (`tools/pin_server.sh`). `servers/qwen4/serve.sh` uses `QCPU=14,15` by default and
`tools/server.sh` starts the pin helper. On another CPU set `QCPU` to two logical CPUs of your fastest core, or
`QCPU=` to leave the server unpinned.
