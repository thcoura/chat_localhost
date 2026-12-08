#!/usr/bin/env python3
"""
llama_manager.py — llama-server Manager + GPU Monitor
=====================================================
Runs inside WSL2 (Ubuntu). Zero external dependencies — stdlib only.
Adaptação da interface ncurses original do vLLM para o Llama.cpp.

CONTROLS
  S          Start llama-server
  K          Kill llama-server (port + orphans)
  Q          Quit manager  (server kept alive if running)
  X          Kill server + quit
  C          Clear log panel
  ↑ / ↓     Scroll log panel
# 
#
#  Script que lançou esse servidor
#
#  $MODELS_DIR/llama_manager_Qwen3MoE.py
#
#  Como subir:
#  python3 $MODELS_DIR/llama_manager_Qwen3MoE.py --start
#  Isso abre a TUI (painel ncurses com GPU/tps) já iniciando o servidor. Depois é só abrir http://<ip>:8000.
#
#  Ou, sem TUI (modo CLI headless):
#  python3 $MODELS_DIR/llama_manager_Qwen3MoE.py start    # sobe em background
#  python3 $MODELS_DIR/llama_manager_Qwen3MoE.py status   # estado + VRAM + tps
#  python3 $MODELS_DIR/llama_manager_Qwen3MoE.py stop     # derruba
#
#  Uma ressalva honesta: o servidor que está no ar agora eu subi via comando inline (... start numa task da sessão) — o script acima reproduz
#  exatamente a mesma config (MoE, 128K, KV q8_0, tudo na GPU, porta 8000), então relança idêntico a qualquer momento.
#
#  O que o script contém, resumido:
#  - Modelo: Qwen3-30B-A3B-Thinking-2507-Q4_K_M.gguf
#  - Flags: --n-gpu-layers 99 (tudo na GPU) · --ctx-size 131072 (128K) · --tensor-split 1,1 · --flash-attn on · KV q8_0
#
#  Quer que eu deixe um atalho ainda mais curto (um serve_moe.sh de uma linha, no estilo do serve_qwen3_awq.sh), pra você não digitar o
#  caminho longo do manager?
# 
"""

from __future__ import annotations

import argparse
import curses
import os
import re
import shlex
import signal
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, List, Optional, Tuple

# ── Config ────────────────────────────────────────────────────────────────────
_USER       = os.getenv("USER", "user")
LLAMA_BIN   = "$LLAMA_UPSTREAM_DIR/build/bin/llama-server"
MODEL_ID    = "Qwen3-30B-A3B-Thinking Q4 [2x5080 / 128K / MoE]"
LOG_FILE    = Path.home() / "llama_server_qwen.log"
SERVER_PORT = 8000
# Apontamento direto para o arquivo GGUF unico.
MODEL_PATH  = os.environ.get("MODELS_DIR", ".") + "/" + f"Qwen3-30B-A3B-Thinking-2507-Q4_K_M.gguf"

# nvidia-smi fields — order must match _parse_smi()
SMI_QUERY = (
    "temperature.gpu,"
    "memory.used,"
    "memory.free,"
    "memory.total,"
    "power.draw,"
    "power.limit,"
    "utilization.gpu,"
    "fan.speed,"
    "clocks.sm"
)

GPU_WARN_TEMP    = 75.0
GPU_ABORT_TEMP   = 88.0
INTERVAL_SMI     = 2.0
INTERVAL_DISPLAY = 0.5
LOG_PANEL_LINES  = 300
TAILER_LOOKBACK  = 8192


# ── Server command (single source of truth, shared by TUI + CLI) ──────────────
def build_server_argv(bin_path: str) -> List[str]:
    """llama-server flags. Tuned for 2x RTX 5080 (32 GB): all layers on GPU,
    even tensor-split, no CPU offload. Change flags HERE and both modes update."""
    return [
        bin_path,
        "--model", MODEL_PATH,
        "--host", "0.0.0.0", "--port", str(SERVER_PORT),
        # Qwen3-30B-A3B-Thinking (MoE, ~3B ativos). Diferente do denso 32B: o KV
        # cache e MUITO menor (menos camadas/KV heads), entao 128K cabe INTEIRO na
        # GPU sem RAM offload — n-gpu-layers 99 (todas). E, por ser MoE, gera rapido
        # mesmo assim. KV em q8_0 (mais qualidade que q4_0) porque sobra VRAM.
        # Se der OOM, baixar KV p/ q4_0. Contexto nativo do modelo e 256K.
        "--ctx-size", "131072",
        "--n-gpu-layers", "99",
        "--tensor-split", "1,1",
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "-np", "1",
        "-b", "2048", "-ub", "512",
    ]

# ── Colour palette ────────────────────────────────────────────────────────────
C_NORMAL  = 0
C_GREEN   = 1
C_YELLOW  = 2
C_RED     = 3
C_CYAN    = 4
C_WHITE_B = 5
C_DIM     = 6
C_MAGENTA = 7


# ── Logger ────────────────────────────────────────────────────────────────────
class Logger:
    def __init__(self) -> None:
        self._lines: Deque[Tuple[str, str]] = deque(maxlen=LOG_PANEL_LINES)
        self._lock  = threading.Lock()

    def log(self, msg: str, level: str = "INFO") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._lines.append((f"[{ts}][{level}] {msg}", level))

    def recent(self, n: int) -> List[Tuple[str, str]]:
        with self._lock:
            return list(self._lines)[-n:]

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._lines)


# ── GPU telemetry ─────────────────────────────────────────────────────────────
class GpuStats:
    def __init__(self) -> None:
        self.temp_c:        Optional[float] = None
        self.mem_used_mib:  Optional[float] = None
        self.mem_free_mib:  Optional[float] = None
        self.mem_total_mib: Optional[float] = None
        self.power_w:       Optional[float] = None
        self.power_limit_w: Optional[float] = None
        self.util_pct:      Optional[float] = None
        self.fan_pct:       Optional[float] = None
        self.sm_clock_mhz:  Optional[float] = None
        self.timestamp:     float           = 0.0


class GpuMonitor:
    def __init__(self, log: Logger) -> None:
        self._log    = log
        self._lock   = threading.Lock()
        self._stats_list: List[GpuStats] = []
        self._stop   = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.available = self._check()

    def _check(self) -> bool:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                for line in r.stdout.strip().splitlines():
                    self._log.log(f"GPU: {line.strip()}")
                return True
        except FileNotFoundError:
            self._log.log("nvidia-smi not found — GPU panel shows N/A", "WARN")
        except Exception as e:
            self._log.log(f"GPU check: {e}", "WARN")
        return False

    def start(self) -> None:
        if not self.available:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll()
            self._stop.wait(INTERVAL_SMI)

    def _poll(self) -> None:
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 f"--query-gpu={SMI_QUERY}",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                parsed_list = []
                for line in r.stdout.strip().splitlines():
                    parsed = self._parse_line(line)
                    if parsed:
                        parsed_list.append(parsed)
                with self._lock:
                    self._stats_list = parsed_list
        except Exception as e:
            self._log.log(f"smi poll: {e}", "WARN")

    def _parse_line(self, line: str) -> Optional[GpuStats]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            return None

        def f(v: str) -> Optional[float]:
            try:
                return float(v) if v not in ("N/A", "[N/A]", "") else None
            except ValueError:
                return None

        s = GpuStats()
        (s.temp_c, s.mem_used_mib, s.mem_free_mib, s.mem_total_mib,
         s.power_w, s.power_limit_w, s.util_pct,
         s.fan_pct, s.sm_clock_mhz) = (f(p) for p in parts[:9])
        s.timestamp = time.time()
        
        if s.temp_c is not None and s.temp_c >= GPU_ABORT_TEMP:
            self._log.log(
                f"GPU TEMP CRITICAL {s.temp_c:.0f}°C — kill server if sustained",
                "ERROR",
            )
        return s

    @property
    def stats_list(self) -> List[GpuStats]:
        with self._lock:
            return self._stats_list


# ── Server throughput state ───────────────────────────────────────────────────
class ThroughputStats:
    def __init__(self) -> None:
        self.prompt_tps:     Optional[float] = None
        self.gen_tps:        Optional[float] = None
        self.running_reqs:   Optional[int]   = None
        self.waiting_reqs:   Optional[int]   = None
        self.kv_usage_pct:   Optional[float] = None
        self.prefix_hit_pct: Optional[float] = None
        self.timestamp:      float           = 0.0

    @property
    def age_s(self) -> float:
        return time.time() - self.timestamp if self.timestamp else float("inf")


_RE_PROMPT = re.compile(r"prompt eval time =.*?([\d.]+)\s*tokens per second", re.IGNORECASE)
# llama.cpp novo emite "      eval time = … tokens per second" (sem o antigo
# prefixo "llama_print_timings:"). Casa "eval time" mas NAO "prompt eval time"
# (essa linha comeca com "prompt", entao ^\s*eval nao pega).
_RE_GEN    = re.compile(r"^\s*eval time =.*?([\d.]+)\s*tokens per second", re.IGNORECASE)
_RE_HTTP_OK = re.compile(r"HTTP/1.1 200 OK", re.IGNORECASE)
_RE_CUDA_ERR = re.compile(r"(CUDA error|out of memory|cuMemCreate|ggml-cuda\.cu|ggml_backend_cuda)", re.IGNORECASE)

# Correção do Live Status: Inclusão do padrão 'server is listening on' nativo do llama.cpp atualizado
_STARTUP_EVENTS = [
    (re.compile(r"loading model", re.IGNORECASE), "Model loading initiated", "INFO"),
    (re.compile(r"start:\s*binding port", re.IGNORECASE), "API server binding to port", "INFO"),
    (re.compile(r"server is listening on|HTTP server listening", re.IGNORECASE), "__READY__", "INFO"),
]


# ── Log file tailer ───────────────────────────────────────────────────────────
class LogTailer:
    def __init__(self, log: Logger) -> None:
        self._log           = log
        self._lock          = threading.Lock()
        self._stats         = ThroughputStats()
        self._stop          = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._server_ready  = False
        self._http_ok_count = 0

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def reset(self) -> None:
        with self._lock:
            self._stats         = ThroughputStats()
            self._server_ready  = False
            self._http_ok_count = 0

    @property
    def stats(self) -> ThroughputStats:
        with self._lock:
            return self._stats

    @property
    def server_ready(self) -> bool:
        with self._lock:
            return self._server_ready

    @property
    def http_ok_count(self) -> int:
        with self._lock:
            return self._http_ok_count

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not LOG_FILE.exists():
                self._stop.wait(1.0)
                continue
            try:
                with open(LOG_FILE, "r", errors="replace") as fh:
                    fh.seek(0, 2)
                    end = fh.tell()
                    fh.seek(max(0, end - TAILER_LOOKBACK))
                    if max(0, end - TAILER_LOOKBACK) > 0:
                        fh.readline()
                    for line in fh:
                        self._process(line.rstrip())
                    while not self._stop.is_set():
                        line = fh.readline()
                        if line:
                            self._process(line.rstrip())
                        else:
                            self._stop.wait(0.25)
            except OSError:
                self._stop.wait(1.0)

    def _process(self, line: str) -> None:
        mp = _RE_PROMPT.search(line)
        if mp:
            with self._lock:
                self._stats.prompt_tps = float(mp.group(1))
                self._stats.timestamp = time.time()
            return

        mg = _RE_GEN.search(line)
        if mg:
            with self._lock:
                self._stats.gen_tps = float(mg.group(1))
                self._stats.timestamp = time.time()
            return

        if _RE_HTTP_OK.search(line):
            with self._lock:
                self._http_ok_count += 1
            return

        if _RE_CUDA_ERR.search(line):
            self._log.log(line[:160], "ERROR")
            return

        m_log = re.search(r"^\s*[\d\.]+\s+([IWE])\s+(.*)", line)
        if m_log:
            lvl = m_log.group(1)
            msg_content = m_log.group(2)
            if lvl == "E":
                self._log.log(msg_content[:160], "ERROR")
                return
            elif lvl == "W":
                self._log.log(msg_content[:160], "WARN")

        for pattern, label, level in _STARTUP_EVENTS:
            if pattern.search(line):
                if label == "__READY__":
                    msg = "SERVER READY — accepting requests"
                    with self._lock:
                        self._server_ready = True
                elif label is not None:
                    msg = label
                else:
                    msg = line.split(":")[-1].strip()[:120]
                self._log.log(msg, level)
                return

        if re.search(r"\bERROR\b|\bValueError\b|\bOOM\b|\bTraceback\b", line) and not m_log:
            self._log.log(line[:160], "ERROR")


# ── Server process manager ────────────────────────────────────────────────────
class ServerManager:
    def __init__(self, log: Logger, tailer: LogTailer, bin_path: str) -> None:
        self._log    = log
        self._tailer = tailer
        self._bin    = bin_path
        self._proc:  Optional[subprocess.Popen] = None
        self._lock   = threading.Lock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start(self) -> bool:
        if self.running:
            self._log.log("Server already running — K to kill first", "WARN")
            return False
        pid = self._port_pid()
        if pid:
            self._log.log(
                f"Port {SERVER_PORT} held by PID {pid} — K to kill first", "WARN"
            )
            return False

        # Correção 2: Garantia de destruição do log residual imediatamente antes da nova chamada
        self._log.clear()
        if LOG_FILE.exists():
            try:
                LOG_FILE.unlink()
            except OSError:
                pass
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        LOG_FILE.touch()
        
        self._tailer.reset()
        self._log.log(f"Launching → {LOG_FILE.name}")
        
        # Flags vivem em build_server_argv() (compartilhadas com o modo CLI).
        cmd = (
            " ".join(shlex.quote(a) for a in build_server_argv(self._bin))
            + f" 2>&1 | tee {LOG_FILE}"
        )
        
        try:
            proc = subprocess.Popen(
                ["bash", "-c", cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                preexec_fn=os.setsid,
            )
            with self._lock:
                self._proc = proc
            self._log.log(f"Process group PID {proc.pid}")
            return True
        except Exception as e:
            self._log.log(f"Launch failed: {e}", "ERROR")
            return False

    def kill(self) -> bool:
        killed = False
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5)
                self._log.log(f"Killed process group PID {proc.pid}")
                killed = True
            except (ProcessLookupError, ChildProcessError, OSError):
                pass
            with self._lock:
                self._proc = None

        pid = self._port_pid()
        if pid:
            try:
                os.kill(pid, signal.SIGKILL)
                self._log.log(f"Killed orphan PID {pid} on :{SERVER_PORT}")
                killed = True
            except (ProcessLookupError, OSError):
                pass

        try:
            r = subprocess.run(["pgrep", "-f", "llama-server"],
                               capture_output=True, text=True)
            for p in r.stdout.strip().splitlines():
                try:
                    os.kill(int(p), signal.SIGKILL)
                    self._log.log(f"Killed stray server PID {p}")
                    killed = True
                except (ValueError, ProcessLookupError, OSError):
                    pass
        except Exception:
            pass

        if not killed:
            self._log.log("No running server found")
        return killed

    def _port_pid(self) -> Optional[int]:
        try:
            r = subprocess.run(["lsof", "-ti", f":{SERVER_PORT}"],
                               capture_output=True, text=True, timeout=3)
            for p in r.stdout.strip().splitlines():
                if p.strip().isdigit():
                    return int(p)
        except Exception:
            pass
        return None

    def exit_code(self) -> Optional[int]:
        with self._lock:
            if self._proc is None:
                return None
            return self._proc.poll()


# ── Curses helpers ────────────────────────────────────────────────────────────
def _init_colors() -> None:
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(C_GREEN,   curses.COLOR_GREEN,   -1)
    curses.init_pair(C_YELLOW,  curses.COLOR_YELLOW,  -1)
    curses.init_pair(C_RED,     curses.COLOR_RED,     -1)
    curses.init_pair(C_CYAN,    curses.COLOR_CYAN,    -1)
    curses.init_pair(C_WHITE_B, curses.COLOR_WHITE,   -1)
    curses.init_pair(C_DIM,     curses.COLOR_WHITE,   -1)
    curses.init_pair(C_MAGENTA, curses.COLOR_MAGENTA, -1)


def _cp(pair: int, bold: bool = False) -> int:
    a = curses.color_pair(pair)
    return a | curses.A_BOLD if bold else a


def _temp_attr(v: Optional[float], warn: float, abort: float) -> int:
    if v is None:    return _cp(C_DIM)
    if v >= abort:   return _cp(C_RED,    bold=True)
    if v >= warn:    return _cp(C_YELLOW, bold=True)
    return _cp(C_GREEN)


def _bar(val: float, total: float, w: int = 14) -> str:
    n = max(0, min(int(val / max(total, 1) * w), w))
    return "█" * n + "░" * (w - n)


def _wr(win, row: int, col: int, text: str, attr: int = 0) -> None:
    my, mx = win.getmaxyx()
    if row < 0 or row >= my or col < 0:
        return
    avail = mx - col - 1
    if avail <= 0:
        return
    try:
        win.addstr(row, col, text[:avail], attr)
    except curses.error:
        pass


# ── TUI main loop ─────────────────────────────────────────────────────────────
def run_tui(
    stdscr:     "curses._CursesWindow",
    gpu_mon:    GpuMonitor,
    server_mgr: ServerManager,
    log:        Logger,
    tailer:     LogTailer,
) -> None:
    _init_colors()
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(int(INTERVAL_DISPLAY * 1000))
    scroll = 0

    while True:
        key = stdscr.getch()
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("x"), ord("X")):
            server_mgr.kill()
            break
        elif key in (ord("s"), ord("S")):
            server_mgr.start()
        elif key in (ord("k"), ord("K")):
            server_mgr.kill()
        elif key in (ord("c"), ord("C")):
            log.clear()
            scroll = 0
        elif key == curses.KEY_UP:
            scroll = min(scroll + 1, max(0, len(log) - 4))
        elif key == curses.KEY_DOWN:
            scroll = max(0, scroll - 1)

        stdscr.erase()
        h, w = stdscr.getmaxyx()
        row  = 0

        # Title
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _wr(stdscr, row, 0,
            f" Llama-Server Manager  │  {MODEL_ID}  │  {ts} ".center(w),
            _cp(C_CYAN, bold=True))
        row += 1
        _wr(stdscr, row, 0,
            " [S]tart  [K]ill  [C]lear log  [X] Kill+Quit  [Q]uit  [↑↓] scroll",
            _cp(C_DIM))
        row += 1
        _wr(stdscr, row, 0, "─" * (w - 1), _cp(C_DIM))
        row += 1

        # Server status
        if server_mgr.running:
            sa, sl = ((_cp(C_GREEN, bold=True), "● RUNNING (READY)")
                      if tailer.server_ready
                      else (_cp(C_YELLOW, bold=True), "◌ STARTING..."))
        else:
            ec = server_mgr.exit_code()
            sa, sl = ((_cp(C_DIM), "○ STOPPED") if ec is None
                      else (_cp(C_RED, bold=True), f"✗ EXITED (code {ec})"))

        _wr(stdscr, row, 0,
            f" Server: {sl}    Port: {SERVER_PORT}    "
            f"Requests served: {tailer.http_ok_count}",
            sa)
        row += 1
        _wr(stdscr, row, 0, "─" * (w - 1), _cp(C_DIM))
        row += 1

        # Two-column dynamic layout for Multi-GPU
        cw = max(20, w // 2 - 2)
        _wr(stdscr, row, 0,    " ── GPU (nvidia-smi) ──────────────────────"[:cw],    _cp(C_CYAN))
        _wr(stdscr, row, cw+2, " ── Server Throughput ─────────────────────"[:cw-2],  _cp(C_CYAN))
        row += 1

        # Build GPU lines dynamically
        left_col_lines = []
        gpus = gpu_mon.stats_list
        if not gpus:
            left_col_lines.append(("  N/A (SMI fail or no GPUs)", "", _cp(C_DIM)))
        else:
            for idx, g in enumerate(gpus):
                left_col_lines.append((f"  [GPU {idx}]", "", _cp(C_MAGENTA, bold=True)))
                
                temp = g.temp_c
                left_col_lines.append((
                    "   Temp:", 
                    f"{temp:.0f}°C" if temp else "N/A", 
                    _temp_attr(temp, GPU_WARN_TEMP, GPU_ABORT_TEMP)
                ))
                
                mu, mt = g.mem_used_mib, g.mem_total_mib
                if mu is not None and mt is not None:
                    vs = f"{mu/1024:.1f}/{mt/1024:.1f} GiB [{_bar(mu, mt)}]"
                    va = (_cp(C_RED, bold=True) if mu/mt > 0.95
                          else _cp(C_YELLOW) if mu/mt > 0.85
                          else _cp(C_GREEN))
                else:
                    vs, va = "N/A", _cp(C_DIM)
                left_col_lines.append(("   VRAM:", vs, va))

                pw, pl = g.power_w, g.power_limit_w
                if pw is not None:
                    ps = f"{pw:.0f}W/{pl:.0f}W [{_bar(pw, pl or pw+1)}]" if pl else f"{pw:.0f}W"
                    pa = (_cp(C_RED, bold=True) if pl and pw/pl > 0.95
                          else _cp(C_YELLOW) if pl and pw/pl > 0.80
                          else _cp(C_GREEN))
                else:
                    ps, pa = "N/A", _cp(C_DIM)
                left_col_lines.append(("   Power:", ps, pa))

                u = g.util_pct
                left_col_lines.append((
                    "   Util:", 
                    f"{u:.0f}% [{_bar(u, 100)}]" if u is not None else "N/A", 
                    _cp(C_GREEN) if u is not None else _cp(C_DIM)
                ))

                f = g.fan_pct
                left_col_lines.append((
                    "   Fan:", 
                    f"{f:.0f}% [{_bar(f, 100)}]" if f is not None else "N/A", 
                    _cp(C_YELLOW, bold=True) if f is not None and f > 80 else _cp(C_NORMAL)
                ))

        # Build Server lines
        right_col_lines = []
        t  = tailer.stats
        aa = _cp(C_DIM) if t.age_s > 30 else _cp(C_NORMAL)

        gt   = t.gen_tps
        gt_a = (_cp(C_GREEN, bold=True) if gt is not None and gt >= 10
                else _cp(C_YELLOW) if gt is not None and gt >= 2
                else _cp(C_RED)) if gt is not None else aa
        right_col_lines.append(("  Gen Tps:", f"{gt:.1f} tok/s" if gt is not None else "—", gt_a))

        pt = t.prompt_tps
        right_col_lines.append(("  Prompt Tps:", f"{pt:.1f} tok/s" if pt is not None else "—", aa))

        kv   = t.kv_usage_pct
        kv_a = (_cp(C_RED, bold=True) if kv is not None and kv > 90
                else _cp(C_YELLOW) if kv is not None and kv > 70
                else _cp(C_GREEN)) if kv is not None else aa
        right_col_lines.append(("  KV cache:", f"{kv:.1f}%" if kv is not None else "—", kv_a))

        right_col_lines.append((
            "  Requests:", 
            f"{t.running_reqs} run / {t.waiting_reqs} wait" if t.running_reqs is not None else "—", 
            aa
        ))

        ph = t.prefix_hit_pct
        right_col_lines.append(("  Prefix hit:", f"{ph:.1f}%" if ph is not None else "—", aa))

        right_col_lines.append((
            "  Metrics age:", 
            f"{t.age_s:.0f}s ago" if t.timestamp else "no data yet", 
            _cp(C_DIM)
        ))

        # Render both columns
        max_rows = max(len(left_col_lines), len(right_col_lines))
        for i in range(max_rows):
            if i < len(left_col_lines):
                lbl, val, attr = left_col_lines[i]
                _wr(stdscr, row, 0, f"{lbl:<13} {val}", attr)
            
            if i < len(right_col_lines):
                lbl, val, attr = right_col_lines[i]
                _wr(stdscr, row, cw+2, f"{lbl:<16} {val}", attr)
            row += 1

        row += 1
        _wr(stdscr, row, 0, "─" * (w - 1), _cp(C_DIM))
        row += 1

        # Log panel
        _wr(stdscr, row, 0, " ── Manager Log ──────────── (↑↓ scroll) ", _cp(C_CYAN))
        row += 1

        ph_lines = max(4, h - row - 1)
        all_l    = log.recent(ph_lines + scroll)
        visible  = (all_l[:-scroll][-ph_lines:] if scroll > 0 and scroll < len(all_l)
                    else all_l[-ph_lines:])

        for entry, level in visible:
            if row >= h - 1:
                break
            la = (_cp(C_RED,    bold=True) if level == "ERROR"
                  else _cp(C_YELLOW)        if level == "WARN"
                  else _cp(C_GREEN)         if level == "INFO"
                  else _cp(C_DIM))
            _wr(stdscr, row, 0, f" {entry}", la)
            row += 1

        if scroll > 0:
            _wr(stdscr, h - 1, 0,
                f" [↑{scroll} lines — ↓ to return to latest]",
                _cp(C_YELLOW))

        stdscr.refresh()


# ── CLI mode (headless; no curses — for agent / remote operation) ─────────────
def _lsof_port_pids() -> List[int]:
    try:
        r = subprocess.run(["lsof", "-ti", f":{SERVER_PORT}"],
                           capture_output=True, text=True, timeout=3)
        return [int(p) for p in r.stdout.split() if p.strip().isdigit()]
    except Exception:
        return []


def _server_pids() -> List[int]:
    # The port (lsof) is authoritative for "server up". pgrep is only a fallback
    # sweep for orphans — restricted to the real launch cmdline ("llama-server …
    # --model …") and excluding our own PID, so it can't match a shell command
    # that merely mentions the binary path.
    pids = set(_lsof_port_pids())
    try:
        r = subprocess.run(["pgrep", "-f", r"llama-server .*--model"],
                           capture_output=True, text=True)
        me = os.getpid()
        for p in r.stdout.split():
            if p.strip().isdigit() and int(p) != me:
                pids.add(int(p))
    except Exception:
        pass
    return sorted(pids)


def _log_ready(text: str) -> bool:
    return bool(re.search(r"server is listening on|HTTP server listening", text, re.I))


def cli_start(bin_path: str) -> int:
    running = _server_pids()
    if running:
        print(f"[start] already running (pids {running}) — run 'stop' first.")
        return 1
    try:
        if LOG_FILE.exists():
            LOG_FILE.unlink()
    except OSError:
        pass
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    argv = build_server_argv(bin_path)
    print("[start] launching (full output → log):")
    print("  " + " ".join(shlex.quote(a) for a in argv))
    logf = open(LOG_FILE, "wb")
    proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    print(f"[start] pid={proc.pid}  log={LOG_FILE}")
    print("[start] next: 'wait' (block until ready) · 'logs' (full console) · 'status'")
    return 0


def cli_stop() -> int:
    pids = _server_pids()
    if not pids:
        print("[stop] no running server found.")
        return 0
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
            print(f"[stop] killed pid {p}")
        except (ProcessLookupError, OSError) as e:
            print(f"[stop] pid {p}: {e}")
    return 0


def cli_logs(n: Optional[int], follow: bool) -> int:
    if not LOG_FILE.exists():
        print(f"[logs] no log at {LOG_FILE} — server not started yet?")
        return 1
    if follow:
        try:
            with open(LOG_FILE, "r", errors="replace") as fh:
                for line in fh:
                    print(line, end="")
                while True:
                    line = fh.readline()
                    if line:
                        print(line, end="", flush=True)
                    else:
                        time.sleep(0.3)
        except KeyboardInterrupt:
            return 0
    with open(LOG_FILE, "r", errors="replace") as fh:
        lines = fh.readlines()
    if n is not None:
        lines = lines[-n:]
    print("".join(lines), end="")
    return 0


def _gpu_snapshot() -> None:
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,temperature.gpu,memory.used,memory.total,power.draw,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        print("[gpu]  idx  temp   vram_used/total     power   util")
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                i, t, mu, mt, pw, u = parts[:6]
                try:
                    vram = f"{float(mu)/1024:5.1f}/{float(mt)/1024:5.1f} GiB"
                except ValueError:
                    vram = f"{mu}/{mt} MiB"
                print(f"        {i}   {t}C   {vram}   {pw}W   {u}%")
    except Exception as e:
        print(f"[gpu] nvidia-smi failed: {e}")


def cli_status() -> int:
    pids = _server_pids()
    ready = False
    prompt_tps = gen_tps = None
    if LOG_FILE.exists():
        with open(LOG_FILE, "r", errors="replace") as fh:
            for line in fh:
                if _log_ready(line):
                    ready = True
                mp = _RE_PROMPT.search(line)
                if mp:
                    prompt_tps = float(mp.group(1))
                mg = _RE_GEN.search(line)
                if mg:
                    gen_tps = float(mg.group(1))
    state = "RUNNING" if (pids and ready) else "STARTING" if pids else "STOPPED"
    print(f"[status] {state}   pids={pids or '-'}   port={SERVER_PORT}   model={MODEL_ID}")
    print(f"[status] ready={ready}   prompt_tps={prompt_tps or '-'}   gen_tps={gen_tps or '-'}")
    _gpu_snapshot()
    return 0


def cli_wait(timeout: float) -> int:
    print(f"[wait] blocking up to {timeout:.0f}s for server ready…")
    deadline = time.time() + timeout
    while time.time() < deadline:
        content = LOG_FILE.read_text(errors="replace") if LOG_FILE.exists() else ""
        if _log_ready(content):
            print("[wait] ✅ SERVER READY — accepting requests")
            return 0
        m = _RE_CUDA_ERR.search(content)
        if m:
            print(f"[wait] ❌ CUDA/OOM error: {m.group(0)}")
            print("---- last 15 log lines ----")
            print("\n".join(content.splitlines()[-15:]))
            return 2
        if not _server_pids():
            print("[wait] ❌ process exited before ready — last 20 log lines:")
            print("\n".join(content.splitlines()[-20:]))
            return 3
        time.sleep(1.0)
    print("[wait] ⏱ TIMEOUT before ready")
    return 1


# ── Entry point ───────────────────────────────────────────────────────────────
def run_tui_entry(args) -> None:
    if LOG_FILE.exists():
        try:
            LOG_FILE.unlink()
        except OSError:
            pass

    log        = Logger()
    tailer     = LogTailer(log)
    gpu_mon    = GpuMonitor(log)
    server_mgr = ServerManager(log, tailer, args.bin)

    log.log("manager started")
    log.log(f"Log: {LOG_FILE}")
    log.log(f"Model: {MODEL_ID}")

    gpu_mon.start()
    tailer.start()

    if getattr(args, "start", False) or getattr(args, "legacy_start", False):
        log.log("autostart: launching server")
        server_mgr.start()

    try:
        curses.wrapper(run_tui, gpu_mon, server_mgr, log, tailer)
    except KeyboardInterrupt:
        pass
    finally:
        gpu_mon.stop()
        tailer.stop()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="llama-server manager — ncurses TUI (default) + headless CLI")
    parser.add_argument("--bin", default=LLAMA_BIN, help="Path to llama-server binary")
    # backward-compat: bare `--start` (no subcommand) launches the TUI auto-starting
    parser.add_argument("--start", dest="legacy_start", action="store_true",
                        help=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="cmd")
    p_tui = sub.add_parser("tui", help="ncurses TUI (interactive, default)")
    p_tui.add_argument("--start", action="store_true", help="auto-start server on launch")
    sub.add_parser("start",  help="start server in background (full console → log)")
    sub.add_parser("stop",   help="kill server + orphans")
    sub.add_parser("status", help="server state + GPU snapshot + tps")
    p_logs = sub.add_parser("logs", help="print FULL server console output")
    p_logs.add_argument("-n", type=int, default=None, help="only last N lines")
    p_logs.add_argument("-f", "--follow", action="store_true", help="stream live (blocks)")
    p_wait = sub.add_parser("wait", help="block until server ready / error / exit")
    p_wait.add_argument("--timeout", type=float, default=300.0)

    args = parser.parse_args()

    if args.cmd == "start":
        raise SystemExit(cli_start(args.bin))
    if args.cmd == "stop":
        raise SystemExit(cli_stop())
    if args.cmd == "status":
        raise SystemExit(cli_status())
    if args.cmd == "logs":
        raise SystemExit(cli_logs(args.n, args.follow))
    if args.cmd == "wait":
        raise SystemExit(cli_wait(args.timeout))

    # default (no subcommand, or `tui`) → interactive ncurses
    run_tui_entry(args)


if __name__ == "__main__":
    main()
