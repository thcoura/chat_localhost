import re, sys, collections
PAT = [("init_batch", r"init_batch: failed to prepare attention ubatches"),
       ("decode_noslot", r"decode: failed to find a memory slot for batch of size (\d+)"),
       ("spec_draft_fail", r"spec +draft: llama_process\[\d+\] returned"),
       ("spec_process_fail", r"spec +process: llama_process\(ctx_dft\)"),
       ("srv_spec_batch_fail", r"srv +decode: failed to process speculative batch"),
       ("update_slots_fail", r"update_slots: decode\(\) failed"),
       ("send_error", r"send_error:"),
       ("state_read_meta", r"state_read_meta: failed to find"),
       ("restore_fail", r"failed to restore kv cache"),
       ("prompt_load_fail", r"failed to load prompt from cache"),
       ("purge", r"purging slot"),
       ("assert", r"GGML_ASSERT")]
ts_re = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")
tg_re = re.compile(r"print_timing: id +(\d) \| task \d+ \| n_gen = +\d+, tg = +([\d.]+) t/s, tg_3s = +([\d.]+)")
def t_of(l):
    m = ts_re.match(l)
    return int(m[1])*60 + int(m[2]) + int(m[3])/1e3 if m else None
for fn in sys.argv[1:]:
    cnt = collections.Counter(); hour = collections.defaultdict(collections.Counter); sizes = collections.Counter()
    fails = []; tg = []
    last_t = 0
    for l in open(fn, errors="replace"):
        t = t_of(l)
        if t is not None: last_t = t
        for k, p in PAT:
            m = re.search(p, l)
            if m:
                cnt[k] += 1; hour[int(last_t//3600)][k] += 1
                if k == "decode_noslot": sizes[int(m[1])] += 1
                if k == "spec_draft_fail": fails.append(last_t)
        m = tg_re.search(l)
        if m and t is not None: tg.append((t, int(m[1]), float(m[3])))
    print(f"== {fn}  duration {last_t/3600:.2f} h")
    for k, _ in PAT: print(f"  {k:22s} {cnt[k]}")
    print("  batch sizes:", dict(sizes))
    for h in sorted(hour): print(f"  hour {h}: " + ", ".join(f"{k}={v}" for k, v in hour[h].items()))
    if fails:
        # streaks: failures separated by < 2 s
        streaks = []; s0 = fails[0]; prev = fails[0]; n = 1
        for t in fails[1:]:
            if t - prev > 2.0: streaks.append((s0, prev, n)); s0 = t; n = 0
            prev = t; n += 1
        streaks.append((s0, prev, n))
        dur = sum(b - a for a, b, _ in streaks)
        print(f"  draft-fail streaks: {len(streaks)}, total {dur:.0f} s ({100*dur/last_t:.1f} % of run), longest {max(b-a for a,b,_ in streaks):.0f} s / {max(n for *_,n in streaks)} fails")
        insk = lambda t: any(a - 3 <= t <= b for a, b, _ in streaks)
        # aggregate generation rate: sum of the 4 slots' tg_3s lines inside vs outside streaks, only 4-agent periods
        ins = [v for t, s, v in tg if insk(t)]; out = [v for t, s, v in tg if not insk(t)]
        if ins and out:
            print(f"  per-slot tg_3s mean: inside streaks {sum(ins)/len(ins):.1f} t/s (n={len(ins)}), outside {sum(out)/len(out):.1f} t/s (n={len(out)})")
        print("  first streaks:", [(round(a), round(b), n) for a, b, n in streaks[:8]])
