#!/usr/bin/env python3
"""sampler.py <out.csv>: 2 Hz power log.
Columns: t (epoch s), gpu0_w, gpu1_w (NVML power.draw, 1 s average), gpu0_inst_w, gpu1_inst_w,
gpu0_util, gpu1_util, cpu_pkg_j (RAPL package-0 cumulative energy, J, via sudo -n),
psu_dc_w (corsair PSU 'power total' = sum of DC rails), psu_12v_w,
psu_i12_a, psu_i5_a, psu_i33_a (rail currents), psu_v12 (12 V rail voltage), psu_vrm_c, psu_case_c (PSU temperatures), psu_fan_rpm,
gpu0_mhz, gpu1_mhz (SM clock), gpu0_c, gpu1_c (GPU temperature), gpu0_thr, gpu1_thr (clock event reasons bitmask, decimal; 4 = SW power cap),
cpu_pkg_c (coretemp Package id 0), cpu_core_max_c (hottest core),
dimm0_c, dimm1_c (jc42 DIMM sensors, SMBus 0x18 and 0x1a). GPU memory temperature is N/A on GeForce (NVML).
gpu0_fan_pct, gpu1_fan_pct (NVML fan.speed), mb_fan1..6_rpm (nct6798 headers, nan when nct6775 is not loaded),
cpu_util_pct (all 32 logical CPUs busy %), cpu_core_max_pct (busiest logical CPU), over the 0.5 s since the previous row,
cpu_mhz_avg/max (scaling_cur_freq), gpu mem clock, VRAM used, memory util, enforced power limit, PCIe rx/tx MB/s
(nvidia-smi dmon -s t, 1 s), RAM / swap used (GiB), load average 1 min, nct6798 SYSTIN / CPUTIN / AUXTIN2, NVMe temperature,
cpu_pkg_w (CPU package power, W, RAPL energy delta between rows),
cpu_core_w, cpu_uncore_w (RAPL subdomains), rest_dc_w = psu_dc_w - GPU0 - GPU1 - CPU package (motherboard, RAM,
fans, disks, VRM losses: RAM has no own sensor, this platform has no RAPL dram/psys domain),
wall_w_est = psu_dc_w / 0.92 (assumed PSU efficiency, no input power sensor)."""
import os, subprocess, sys, threading, time

OUT = sys.argv[1]
import glob
CORE = next((h for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")) if open(h + "/name").read().strip() == "coretemp"), "")
DIMM = [h + "/temp1_input" for h in sorted(glob.glob("/sys/class/hwmon/hwmon*"), key=lambda h: open(h + "/device/name").read() if __import__("os").path.exists(h + "/device/name") else h) if open(h + "/name").read().strip() == "jc42"][:2]
NCT = next((h for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")) if open(h + "/name").read().strip().startswith("nct67")), "")  # not loaded at boot: nan
NVME = next((h for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")) if open(h + "/name").read().strip() == "nvme"), "")
CPUFREQ = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))
CORE_IN = sorted(glob.glob(CORE + "/temp*_input")) if CORE else []
PSU = next((h for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")) if open(h + "/name").read().strip() == "corsairpsu"), "")  # index changes across boots
RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"
try:
    RAPL_MAX_J = int(open("/sys/class/powercap/intel-rapl:0/max_energy_range_uj").read()) / 1e6
except OSError:
    RAPL_MAX_J = 262143.328850


def rd(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return ""


def num(p, div):
    v = rd(p)
    return int(v) / div if v.lstrip("-").isdigit() else float("nan")


_prev_stat = {}


def cpu_util():
    """(all-CPU busy %, busiest logical CPU busy %) since the previous call, from /proc/stat."""
    global _prev_stat
    cur = {}
    with open("/proc/stat") as fs:
        for line in fs:
            if not line.startswith("cpu"):
                break
            v = [int(x) for x in line.split()[1:]]
            idle = v[3] + (v[4] if len(v) > 4 else 0)
            cur[line.split()[0]] = (sum(v), idle)
    res = []
    for key in cur:
        if key in _prev_stat:
            dt = cur[key][0] - _prev_stat[key][0]
            di = cur[key][1] - _prev_stat[key][1]
            res.append((key, 100.0 * (dt - di) / dt if dt > 0 else 0.0))
    _prev_stat = cur
    tot = next((u for k, u in res if k == "cpu"), float("nan"))
    cores = [u for k, u in res if k != "cpu"]
    return tot, (max(cores) if cores else float("nan"))


def cpu_mhz():
    f = [num(x, 1e3) for x in CPUFREQ]
    f = [x for x in f if x == x]
    return (sum(f) / len(f), max(f)) if f else (float("nan"), float("nan"))


def mem_gb():
    m = {}
    with open("/proc/meminfo") as fm:
        for line in fm:
            k, v = line.split(":")
            m[k] = int(v.split()[0])
    return ((m["MemTotal"] - m["MemAvailable"]) / 1048576, (m["SwapTotal"] - m["SwapFree"]) / 1048576)


_pcie = {0: ("nan", "nan"), 1: ("nan", "nan")}


def _pcie_reader():
    """nvidia-smi dmon -s t (1 s): PCIe rx / tx MB/s per GPU, latest value kept in _pcie."""
    p = subprocess.Popen(["nvidia-smi", "dmon", "-s", "t", "-d", "1"], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        x = line.split()
        if len(x) >= 3 and x[0].isdigit():
            _pcie[int(x[0])] = (x[1], x[2])


_prev_rapl = None


def cpu_pkg_w(t, j):
    """CPU package power (W) from the RAPL energy counter delta since the previous row (wrap-safe)."""
    global _prev_rapl
    w = float("nan")
    if _prev_rapl is not None and j == j and _prev_rapl[1] == _prev_rapl[1] and t > _prev_rapl[0]:
        dj = j - _prev_rapl[1]
        if dj < 0:
            dj += RAPL_MAX_J
        w = dj / (t - _prev_rapl[0])
    _prev_rapl = (t, j)
    return w


_prev_sub = {}


def rapl_sub_w(name, path, t):
    """Power (W) of a RAPL subdomain (core, uncore) from its energy delta since the previous row."""
    try:
        j = int(subprocess.run(["sudo", "-n", "cat", path], capture_output=True, text=True, timeout=2).stdout) / 1e6
    except Exception:
        return float("nan")
    w = float("nan")
    if name in _prev_sub and t > _prev_sub[name][0]:
        dj = j - _prev_sub[name][1]
        if dj < 0:
            dj += RAPL_MAX_J
        w = dj / (t - _prev_sub[name][0])
    _prev_sub[name] = (t, j)
    return w


def rapl_j():
    try:
        return int(subprocess.run(["sudo", "-n", "cat", RAPL], capture_output=True, text=True, timeout=2).stdout) / 1e6
    except Exception:
        return float("nan")


assert rd(PSU + "/name") == "corsairpsu", "hwmon index changed"
threading.Thread(target=_pcie_reader, daemon=True).start()
smi = subprocess.Popen(["nvidia-smi", "--query-gpu=index,power.draw,power.draw.instant,utilization.gpu,clocks.sm,temperature.gpu,clocks_event_reasons.active,fan.speed,clocks.mem,memory.used,utilization.memory,power.limit",
                        "--format=csv,noheader,nounits", "-lms", "500"], stdout=subprocess.PIPE, text=True)
with open(OUT, "a", buffering=1) as f:
    f.write("t,gpu0_w,gpu1_w,gpu0_inst_w,gpu1_inst_w,gpu0_util,gpu1_util,cpu_pkg_j,psu_dc_w,psu_12v_w,"
            "psu_i12_a,psu_i5_a,psu_i33_a,psu_v12,psu_vrm_c,psu_case_c,psu_fan_rpm,"
            "gpu0_mhz,gpu1_mhz,gpu0_c,gpu1_c,gpu0_thr,gpu1_thr,cpu_pkg_c,cpu_core_max_c,dimm0_c,dimm1_c,gpu0_fan_pct,gpu1_fan_pct,"
            "mb_fan1_rpm,mb_fan2_rpm,mb_fan3_rpm,mb_fan4_rpm,mb_fan5_rpm,mb_fan6_rpm,cpu_util_pct,cpu_core_max_pct,"
            "cpu_mhz_avg,cpu_mhz_max,gpu0_mem_mhz,gpu1_mem_mhz,gpu0_vram_mib,gpu1_vram_mib,gpu0_memutil,gpu1_memutil,"
            "gpu0_plimit_w,gpu1_plimit_w,gpu0_pcie_rx_mbs,gpu0_pcie_tx_mbs,gpu1_pcie_rx_mbs,gpu1_pcie_tx_mbs,"
            "ram_used_gb,swap_used_gb,load1,mb_systin_c,mb_cputin_c,mb_auxtin2_c,nvme_c,cpu_pkg_w,"
            "cpu_core_w,cpu_uncore_w,rest_dc_w,wall_w_est\n")
    row = {}
    for line in smi.stdout:
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 12:
            continue
        row[int(parts[0])] = parts[1:]
        if len(row) < 2:
            continue
        t = time.time()
        rj = rapl_j()
        psu = int(rd(PSU + "/power1_input") or 0) / 1e6
        p12 = int(rd(PSU + "/power2_input") or 0) / 1e6
        ext = [num(PSU + "/curr2_input", 1e3), num(PSU + "/curr3_input", 1e3), num(PSU + "/curr4_input", 1e3),
               num(PSU + "/in1_input", 1e3), num(PSU + "/temp1_input", 1e3), num(PSU + "/temp2_input", 1e3),
               num(PSU + "/fan1_input", 1)]
        f.write(f"{t:.2f},{row[0][0]},{row[1][0]},{row[0][1]},{row[1][1]},{row[0][2]},{row[1][2]},{rj:.3f},{psu:.1f},{p12:.1f},"
                + ",".join(f"{x:.3f}" for x in ext)
                + f",{row[0][3]},{row[1][3]},{row[0][4]},{row[1][4]},{int(row[0][5], 16)},{int(row[1][5], 16)}"
                + f",{num(CORE + '/temp1_input', 1e3):.1f},{max([num(x, 1e3) for x in CORE_IN] or [float('nan')]):.1f}"
                + "".join(f",{num(x, 1e3):.2f}" for x in (DIMM + ["", ""])[:2])
                + f",{row[0][6]},{row[1][6]}"
                + "".join(f",{num(NCT + f'/fan{k}_input', 1) if NCT else float('nan'):.0f}" for k in range(1, 7))
                + ",{:.1f},{:.1f}".format(*cpu_util()) + ",{:.0f},{:.0f}".format(*cpu_mhz())
                + f",{row[0][7]},{row[1][7]},{row[0][8]},{row[1][8]},{row[0][9]},{row[1][9]},{row[0][10]},{row[1][10]}"
                + f",{_pcie[0][0]},{_pcie[0][1]},{_pcie[1][0]},{_pcie[1][1]}"
                + ",{:.2f},{:.2f}".format(*mem_gb()) + f",{os.getloadavg()[0]:.2f}"
                + "".join(f",{num(NCT + f'/temp{k}_input', 1e3) if NCT else float('nan'):.1f}" for k in (1, 2, 5))
                + f",{num(NVME + '/temp1_input', 1e3) if NVME else float('nan'):.1f}" + f",{(cw := cpu_pkg_w(t, rj)):.1f}"
                + f",{rapl_sub_w('core', '/sys/class/powercap/intel-rapl:0:0/energy_uj', t):.1f}"
                + f",{rapl_sub_w('uncore', '/sys/class/powercap/intel-rapl:0:1/energy_uj', t):.1f}"
                + f",{psu - float(row[0][0]) - float(row[1][0]) - cw:.1f},{psu / 0.92:.1f}" + "\n")
        row = {}
