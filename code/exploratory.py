# -*- coding: utf-8 -*-
"""Exploratory (post hoc) analyses, labelled as such in the paper:
(1) error type of introduced errors: output transcript length relative to input transcript (deletion-dominated vs substitution),
(2) CPU-int8 vs GPU-float16 judge transcript agreement on clips transcribed both ways (deviation check),
(3) real-time factors of each enhancer on CPU from timing logs."""
import os, json, glob
import numpy as np, pandas as pd
from analysis import norm_tokens, align, load_asr, DATA, OUT
meta = {m['file']: m for m in json.load(open(os.path.join(DATA, 'inputs_meta.json'), encoding='utf-8'))}
J = load_asr('asr_judge.jsonl')
df = pd.read_csv(os.path.join(OUT, 'per_clip.csv'), keep_default_na=False, na_values=[''])
res = {}
# (1) length ratio of judge transcripts output/input and share of altered outputs that are 'deletion-dominated' (output shorter by >=20%)
rows = []
for _, r in df.iterrows():
    lang = r['lang']; fn = r['file']
    tin = norm_tokens(J['inputs/' + fn], lang); tout = norm_tokens(J[f"enh_{r['system']}/" + fn], lang)
    rows.append(dict(system=r['system'], cond=r['cond'], alt=r['alt_10'], ratio=len(tout) / max(1, len(tin))))
L = pd.DataFrame(rows)
res['length_ratio'] = {s: dict(mean_ratio_all=float(g['ratio'].mean()), mean_ratio_altered=float(g[g.alt == 1]['ratio'].mean()) if (g.alt == 1).any() else None,
                               share_altered_shorter20=float((g[g.alt == 1]['ratio'] <= 0.8).mean()) if (g.alt == 1).any() else None, n_altered=int((g.alt == 1).sum()))
                       for s, g in L.groupby('system')}
# (2) CPU int8 vs GPU fp16
cpu = {}
for p in glob.glob(os.path.join(DATA, 'cpu_int8_asr_judge*.jsonl')):
    for l in open(p, encoding='utf-8'):
        try: x = json.loads(l); cpu[x['key']] = x['text']
        except Exception: pass
agree = []
for k, t in cpu.items():
    if k not in J: continue
    fn = k.split('/')[1]; lang = meta[fn]['lang'][:2]
    a, b = norm_tokens(t, lang), norm_tokens(J[k], lang)
    agree.append(align(b, a)[0] / max(1, len(b)))
res['cpu_vs_gpu'] = dict(n=len(agree), identical=float(np.mean([x == 0 for x in agree])) if agree else None, mean_token_diff=float(np.mean(agree)) if agree else None, max_token_diff=float(np.max(agree)) if agree else None)
# (3) RTF
rtf = {}
for s in ['re_denoise', 're_enhance', 'voicefixer']:
    recs = []
    for p in glob.glob(os.path.join(DATA, f'enh_{s}', '_timing_shard*.jsonl')):
        for l in open(p, encoding='utf-8'):
            try: recs.append(json.loads(l))
            except Exception: pass
    seen = {}
    for r in recs: seen[r['file']] = r
    sub = set(json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8')))
    v = [r for f, r in seen.items() if f in sub]
    if v: rtf[s] = dict(n=len(v), rtf_median=float(np.median([r['sec'] / r['dur'] for r in v])), rtf_p10=float(np.percentile([r['sec'] / r['dur'] for r in v], 10)))
tp = os.path.join(DATA, 'enh_dfn3', '_timing.txt')
if os.path.exists(tp): rtf['dfn3_note'] = open(tp, encoding='utf-8', errors='ignore').read().strip()
res['rtf_cpu'] = rtf
json.dump(res, open(os.path.join(OUT, 'exploratory.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))

