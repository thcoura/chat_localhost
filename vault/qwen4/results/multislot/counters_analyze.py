#!/usr/bin/env python3
"""counters_analyze.py SERVER_LOG CNT_N1.jsonl CNT_N4.jsonl
Splits the server log of a counters run into the N=1 and N=4 windows (slot launch .. last release of each group) and
counts the debug lines per window: META_CALL (by meta context and node count, rebuild 0/1), META_TIME (us),
REUSE_FAIL (by kind), CGSTATS (cumulative, delta over the window), HOST_TIME and set_input_kpool lines.
Steps per window = max draft_n of the group's requests (one draft per step and slot, n_max 1)."""
import collections, json, re, sys

log, j1, j4 = sys.argv[1:4]
TS = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")


def t_of(line):
    m = TS.match(line)
    if not m:
        return None
    a, b, c, d = map(int, m.groups())
    return a * 60 + b + c / 1e3 + d / 1e6


def steps(path):
    rs = [json.loads(l) for l in open(path)]
    rs = [r for r in rs if r.get("type") == "request" and r.get("ok")]
    return max(r.get("draft_n") or r["tokens"] for r in rs), sum(r["tokens"] for r in rs), len(rs)


lines = open(log, errors="replace").read().splitlines()
# windows: each group starts with launch_slot_ lines and ends when all its slots released
wins, cur, active, last_t = [], None, 0, None
for ln in lines:
    t = t_of(ln)
    if t is not None:
        last_t = t
    if "launch_slot_" in ln:
        if cur is None:
            cur = [last_t, None]
        active += 1
    elif "stop processing" in ln and cur is not None:
        active -= 1
        if active == 0:
            cur[1] = last_t
            wins.append(tuple(cur))
            cur = None
print("windows (server-relative s):", [(round(a, 2), round(b, 2)) for a, b in wins])
wins = wins[-2:]   # the counters run does N=1 then N=4
for (w0, w1), jp in zip(wins, (j1, j4)):
    st, tok, n = steps(jp)
    meta = collections.Counter(); mtime = collections.defaultdict(list); reuse = collections.Counter(); cg = []; ht = []
    kp = []
    t = None
    for ln in lines:
        tt = t_of(ln)
        if tt is not None:
            t = tt
        if t is None or t < w0 or t > w1:
            # kpool timing lines have no timestamp: attribute them to the last stamped time
            continue
        if "META_CALL" in ln:
            m = re.search(r"ctx=(\S+) nodes=(\d+) rebuild=(\d)", ln)
            meta[(m.group(1), int(m.group(2)), int(m.group(3)))] += 1
        elif "META_TIME" in ln:
            m = re.search(r"nodes=(\d+) rebuild=(\d) us=(\d+)", ln)
            mtime[(int(m.group(1)), int(m.group(2)))].append(int(m.group(3)))
        elif "REUSE_FAIL" in ln:
            m = re.search(r"REUSE_FAIL (\w+):?(.*)", ln)
            k = m.group(1)
            if k == "params":
                mm = re.search(r"n_tokens (\d+) -> (\d+), n_outputs (-?\d+) -> (-?\d+)", ln)
                k = f"params n_tokens {mm.group(1)}->{mm.group(2)} n_out {mm.group(3)}->{mm.group(4)}" if mm else k
            reuse[k] += 1
        elif "CGSTATS " in ln:
            m = re.search(r"calls=(\d+) launch=(\d+) capture=(\d+) direct_warmup_or_incompat=(\d+)", ln)
            cg.append(tuple(map(int, m.groups())))
        elif "HOST_TIME" in ln:
            ht.append(ln[ln.index("HOST_TIME"):][:260])
        elif "set_input_kpool" in ln:
            kp.append(ln.strip())
    dur = w1 - w0
    print(f"\n=== N={n}: window {dur:.2f} s, steps {st} (max draft_n), tokens {tok}")
    tot = collections.Counter()
    print("META_CALL per step by (ctx, nodes, rebuild):")
    for (c, nodes, rb), v in sorted(meta.items(), key=lambda x: -x[1]):
        print(f"  ctx {c} nodes {nodes:5d} rebuild {rb}: {v:5d} total, {v / st:6.3f} per step")
        tot[(c, rb)] += v
    for (c, rb), v in sorted(tot.items()):
        print(f"  ctx {c} rebuild={rb}: {v / st:.3f} per step")
    print("META_TIME mean us by (nodes, rebuild):")
    for (nodes, rb), v in sorted(mtime.items(), key=lambda x: -len(x[1])):
        print(f"  nodes {nodes:5d} rebuild {rb}: n={len(v):5d} ({len(v) / st:.3f}/step) mean {sum(v) / len(v):8.0f} us, sum/step {sum(v) / st:8.0f} us")
    print("REUSE_FAIL per step:")
    for k, v in reuse.most_common(12):
        print(f"  {k}: {v} ({v / st:.3f}/step)")
    if len(cg) >= 2:
        d = [b - a for a, b in zip(cg[0], cg[-1])]
        print(f"CGSTATS delta over {len(cg)} lines: calls {d[0]} launch {d[1]} capture {d[2]} direct {d[3]}"
              f" -> per step (approx, lines bracket the window): calls {d[0] / st:.1f} capture {d[2] / st:.2f} direct {d[3] / st:.2f}")
    elif cg:
        print("CGSTATS single line:", cg)
    for h in ht[-4:]:
        print("  ", h)
    for k in kp[-3:]:
        print("  ", k)
