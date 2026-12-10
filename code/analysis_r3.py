# -*- coding: utf-8 -*-
"""Post hoc analyses added in review round 3 (exploratory): all policies on the same held-out (odd-index) half,
final-audio recognition error per policy, held-out false rejection on null controls, absolute DNSMOS threshold policy,
gate AUROC by condition, w2v-label policy metrics."""
import os, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from analysis import norm_tokens, align, load_asr, DATA, OUT
df = pd.read_csv(os.path.join(OUT, 'per_clip.csv'), keep_default_na=False, na_values=[''])
S = json.load(open(os.path.join(OUT, 'summary.json'), encoding='utf-8')); tau = S['rq3']['tau_cal']
R = {}
odd = lambda s: s.str[2:].astype(int) % 2 == 1
enh = df[(df.system != 'null') & df.gate_d.notna()].copy(); enh['tau'] = enh['lang'].map(tau); enh['pass'] = enh.gate_d <= enh.tau
nul = df[df.system == 'null'].copy(); nul['tau'] = nul['lang'].map(tau)
ev = enh[odd(enh.uid)]
# per-input selection policies on odd half (one output per input): final flagged, final ER, mean dOVRL
inp_er = df.drop_duplicates('file').set_index('file')['er_in']
def per_input(choice):  # choice: dict file -> system or 'input'
    rows = []
    for fn, s in choice.items():
        if s == 'input': rows.append(dict(flag=0, er=inp_er[fn], d=0.0))
        else:
            r = enh[(enh.file == fn) & (enh.system == s)].iloc[0]; rows.append(dict(flag=int(r.alt_10), er=float(r.er_out), d=float(r.d_OVRL)))
    X = pd.DataFrame(rows); return dict(n=int(len(X)), flagged=float(X.flag.mean()), final_er=float(X.er.mean()), mean_dovrl=float(X.d.mean()))
files = sorted(ev.file.unique())
pol = {}
pol['input_only'] = per_input({f: 'input' for f in files})
for s in ['dfn3', 're_denoise', 're_enhance', 'voicefixer']:
    pol[f'always_{s}'] = per_input({f: s for f in files})
pol['P1_max_ovrl'] = per_input({f: ev[ev.file == f].sort_values('OVRL_out').iloc[-1].system for f in files})
order = sorted(['re_enhance', 'voicefixer', 'dfn3', 're_denoise'], key=lambda s: -S['systems'][s]['d_ovrl'])
def cascade(f):
    g = ev[ev.file == f].set_index('system')
    for s in order:
        if g.loc[s, 'pass']: return s
    return 'input'
pol['P4_cascade_gate'] = per_input({f: cascade(f) for f in files})
def best_passing(f):
    g = ev[(ev.file == f) & ev['pass']]
    return g.sort_values('OVRL_out').iloc[-1].system if len(g) else 'input'
pol['P5_max_ovrl_among_gate_passing'] = per_input({f: best_passing(f) for f in files})
def abs_thr(f):
    g = ev[(ev.file == f) & (ev.OVRL_out > 3.0)]
    return g.sort_values('OVRL_out').iloc[-1].system if len(g) else 'input'
pol['P6_max_ovrl_if_ovrl_gt3'] = per_input({f: abs_thr(f) for f in files})
R['per_input_policies_odd_half'] = pol
# output-level: absolute OVRL > 3.0 acceptance (Emilia-style) vs gate, odd half
a3 = ev.OVRL_out > 3.0
R['abs_ovrl3_output_level_odd'] = dict(coverage=float(a3.mean()), flagged_among_accepted=float(ev[a3].alt_10.mean()), base_rate=float(ev.alt_10.mean()),
                                       share_input_ovrl_gt3=float((ev.OVRL_in > 3.0).mean()))
R['gate_output_level_odd'] = dict(coverage=float(ev['pass'].mean()), flagged_among_accepted=float(ev[ev['pass']].alt_10.mean()))
# held-out null false rejection
nodd = nul[odd(nul.uid)]
R['null_false_reject_odd'] = float((nodd.gate_d > nodd.tau).mean())
n2p = os.path.join(OUT, 'r2_analyses.json')
# gate AUROC by condition and system x condition (all data, threshold-free)
R['auc_by_cond'] = {c: float(roc_auc_score(g.alt_10, g.gate_d)) for c, g in enh.groupby('cond') if g.alt_10.nunique() == 2}
R['flag_base_rate_by_cond'] = {c: float(g.alt_10.mean()) for c, g in enh.groupby('cond')}
# DNSMOS absolute levels
R['ovrl_levels'] = {s: dict(in_mean=float(g.OVRL_in.mean()), out_mean=float(g.OVRL_out.mean()), out_gt3=float((g.OVRL_out > 3).mean())) for s, g in df.groupby('system')}
# w2v-label metrics for calibrated gate (even half; tau calibrated on the same even half of the null control)
wp = os.path.join(OUT, 'per_clip_w2v.csv')
if os.path.exists(wp):
    W = pd.read_csv(wp, keep_default_na=False, na_values=['']); W = W[W.system != 'null'].copy(); W['tau'] = W['lang'].map(tau); acc = W.gate_d <= W.tau
    R['w2v_label_policy_even'] = dict(n=int(len(W)), base_rate=float(W.alt_w.mean()), coverage=float(acc.mean()), flagged_among_accepted=float(W[acc].alt_w.mean()),
                                      recall=float(((~acc) & (W.alt_w == 1)).sum() / max(1, (W.alt_w == 1).sum())), note='tau calibrated on the even half (same utterances): in-sample for calibration, independent labels')
json.dump(R, open(os.path.join(OUT, 'r3_analyses.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float))
