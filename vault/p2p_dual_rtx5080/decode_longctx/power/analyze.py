#!/usr/bin/env python3
"""analyze.py <sampler.csv> [markers.csv] : energy and cost per phase.
Windows: power/markers.csv (power_bench.sh) + cold prefills of results/decode_ab2.txt (end time from the log line,
durations from the saved response timings). Edges trimmed TRIM s. CI: t-interval over BLOCK-second block means.
Wall power = PSU DC output / EFF (HX1500i 80+ Platinum, 115 V in, ~43 % load: assumed 0.92)."""
import csv, json, math, re, statistics as st, sys, time, datetime as dt, os

KWH_BRL, USD_BRL, EFF, TRIM, BLOCK = 1.16297843, 5.67, 0.92, 2.0, 10.0
D = "$MODELS_DIR/p2p_dual_rtx5080/decode_longctx"
S = [dict((k, float(v)) for k, v in r.items()) for r in csv.DictReader(open(sys.argv[1])) if r["t"] != "t"]
MK = sys.argv[2] if len(sys.argv) > 2 else D + "/power/markers.csv"

wins = []  # (cfg, phase, rep, t0, t1, n_tokens, tok_s)
if os.path.exists(MK):
    for r in csv.DictReader(open(MK)):
        wins.append((r["cfg"], r["phase"], int(r["rep"]), float(r["t0"]), float(r["t1"]), int(r["n_tokens"]), float(r["tok_s"])))
for line in open(D + "/results/decode_ab2.txt"):
    m = re.match(r"\[(\S+ \S+)\] (\S+) (p\d+k) prompt_n=(\d+) pp=([\d.]+)", line)
    if not m:
        continue
    t_end = time.mktime(dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timetuple())
    if t_end < S[0]["t"]:
        continue
    try:
        t = json.load(open(f"{D}/results/resp_{m.group(2)}_{m.group(3)}.json"))["timings"]
    except Exception:
        continue
    p1 = t_end - t["predicted_ms"] / 1000
    wins.append((m.group(2), "prefill_" + m.group(3), 0, p1 - t["prompt_ms"] / 1000, p1, t["prompt_n"], t["prompt_per_second"]))


def tcrit(n):  # two-sided 95 %
    tab = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 15: 2.13, 20: 2.09, 30: 2.04}
    return next((v for k, v in sorted(tab.items()) if n <= k), 1.96)


def stats(t0, t1):
    a, b = t0 + TRIM, t1 - TRIM
    xs = [s for s in S if a <= s["t"] <= b]
    if len(xs) < 4:
        return None
    dur = xs[-1]["t"] - xs[0]["t"]
    cpu = (xs[-1]["cpu_pkg_j"] - xs[0]["cpu_pkg_j"]) / dur if dur > 0 and xs[-1]["cpu_pkg_j"] >= xs[0]["cpu_pkg_j"] else float("nan")
    blocks = {}
    for s in xs:
        blocks.setdefault(int((s["t"] - a) // BLOCK), []).append(s["psu_dc_w"])
    bm = [st.mean(v) for v in blocks.values() if len(v) >= 3]
    psu = st.mean(s["psu_dc_w"] for s in xs)
    ci = tcrit(len(bm) - 1) * st.stdev(bm) / math.sqrt(len(bm)) if len(bm) > 1 else float("nan")
    return dict(n=len(xs), psu=psu, psu_sd=st.pstdev(s["psu_dc_w"] for s in xs), psu_ci=ci,
                g0=st.mean(s["gpu0_w"] for s in xs), g1=st.mean(s["gpu1_w"] for s in xs), cpu=cpu,
                u0=st.mean(s["gpu0_util"] for s in xs), u1=st.mean(s["gpu1_util"] for s in xs))


rows = []
for w in wins:
    r = stats(w[3], w[4])
    if r:
        rows.append((w, r))

idle = [r["psu"] for w, r in rows if w[1] == "idle_noserver"]
idle_w = st.mean(idle) if idle else float("nan")
print(f"KWh R$ {KWH_BRL}  USD R$ {USD_BRL}  wall = DC/{EFF}  idle (no server) DC {idle_w:.1f} W")
print(f"{'cfg':22s} {'phase':14s} {'rep':>3s} {'tok/s':>8s} {'PSU DC W':>14s} {'GPU0':>6s} {'GPU1':>6s} {'CPU':>5s} "
      f"{'util0/1':>8s} {'J/tok':>7s} {'kWh/Mtok':>9s} {'R$/Mtok':>8s} {'US$/Mtok':>9s} {'marg R$/Mtok':>12s}")
agg = {}
for w, r in rows:
    cfg, ph, rep, t0, t1, n, ts = w
    if ts > 0:
        jt = r["psu"] / EFF / ts                       # wall J per token
        kwh = jt * 1e6 / 3.6e6
        brl = kwh * KWH_BRL
        marg = (r["psu"] - idle_w) / EFF / ts * 1e6 / 3.6e6 * KWH_BRL if idle else float("nan")
        agg.setdefault((cfg, ph), []).append((ts, r["psu"], brl, marg))
    else:
        jt = kwh = brl = marg = float("nan")
    print(f"{cfg:22s} {ph:14s} {rep:3d} {ts:8.1f} {r['psu']:7.1f}±{r['psu_ci']:5.1f} {r['g0']:6.1f} {r['g1']:6.1f} {r['cpu']:5.1f} "
          f"{r['u0']:3.0f}/{r['u1']:3.0f}  {jt:7.3f} {kwh:9.3f} {brl:8.3f} {brl / USD_BRL:9.4f} {marg:12.3f}")

print("\nAgregado por cfg/fase (média ± desvio entre repetições; custo total do sistema na tomada)")
for (cfg, ph), v in sorted(agg.items()):
    ts = [x[0] for x in v]; w_ = [x[1] for x in v]; c = [x[2] for x in v]
    sd = st.stdev(c) if len(c) > 1 else 0.0
    print(f"{cfg:22s} {ph:14s} n={len(v)} tok/s {st.mean(ts):8.1f}  DC {st.mean(w_):6.1f} W  R$/Mtok {st.mean(c):.3f} ± {sd:.3f}"
          f"  US$/Mtok {st.mean(c) / USD_BRL:.4f}  R$/h {st.mean(w_) / EFF / 1000 * KWH_BRL:.3f}")
