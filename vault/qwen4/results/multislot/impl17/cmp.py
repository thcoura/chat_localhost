import json, sys
# compare request md5s and summaries of two full_*.jsonl files (numbers and hashes only)
def load(p):
    req, summ = {}, {}
    for l in open(p):
        d = json.loads(l)
        if d.get('type') == 'request':
            req[(d['round'], d['prompt'])] = (d['md5'], d.get('tokens'))
        elif d.get('type') == 'summary':
            summ[d['round']] = d
    return req, summ
ra, sa = load(sys.argv[1]); rb, sb = load(sys.argv[2])
keys = sorted(set(ra) | set(rb))
same = sum(1 for k in keys if ra.get(k, (None,))[0] == rb.get(k, (None,))[0])
for k in keys:
    a = ra.get(k, ('-', 0)); b = rb.get(k, ('-', 0))
    print('round %d prompt %d  %s %s  %s  tokens %s/%s' % (k[0], k[1], a[0][:8], b[0][:8], 'SAME' if a[0] == b[0] else 'DIFF', a[1], b[1]))
print('md5 identical: %d / %d' % (same, len(keys)))
for r in sorted(set(sa) & set(sb)):
    for s, name in ((sa[r], 'base'), (sb[r], 'new ')):
        g = s.get('gpu_gen', {})
        print('round %d %s agg_gen_tps_window %s step_ms %s accept %s agg_prefill_tps %s | GPU0 %s%% %sW mem %s | GPU1 %s%% %sW mem %s' % (
            r, name, s.get('agg_gen_tps_window'), s.get('step_ms'), s.get('accept'), s.get('agg_prefill_tps'),
            g.get('0', {}).get('util'), g.get('0', {}).get('power'), g.get('0', {}).get('mem_max'),
            g.get('1', {}).get('util'), g.get('1', {}).get('power'), g.get('1', {}).get('mem_max')))
