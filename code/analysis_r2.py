# -*- coding: utf-8 -*-
"""Post hoc analyses added in review round 2 (labelled exploratory/robustness).
(a) second null control (2 ms, -3 dB): altered rate, gate score distribution, gate calibrated on it
(b) cascade policy: per input, accept the first enhancer output (in order of mean dOVRL) that passes the gate, else keep input
(c) false rejections: unaltered outputs rejected by the gate and the quality gain they carried
(d) exact (Clopper-Pearson) CIs for 0% and 100% cells
(e) independent wav2vec 2.0 judge (even-index utterances)
(f) seed variability of the RE enhancer (24 inputs, seed 1)"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from analysis import norm_tokens, align, load_asr, DATA, OUT
meta = {m['file']: m for m in json.load(open(os.path.join(DATA, 'inputs_meta.json'), encoding='utf-8'))}
sub = json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8'))
df = pd.read_csv(os.path.join(OUT, 'per_clip.csv'), keep_default_na=False, na_values=[''])
J = load_asr('asr_judge.jsonl'); G = load_asr('asr_gate_small.jsonl')
dn = pd.read_csv(os.path.join(DATA, 'dnsmos.csv')).set_index('key')
R = {}
def ier_d(fn, sysdir, Jd=J):
    lang = fn[:2]; ref = norm_tokens(meta[fn]['ref_norm'], lang)
    _, mi = align(ref, norm_tokens(Jd['inputs/' + fn], lang)); _, mo = align(ref, norm_tokens(Jd[f'{sysdir}/' + fn], lang))
    gin = norm_tokens(G['inputs/' + fn], lang); d = align(gin, norm_tokens(G[f'{sysdir}/' + fn], lang))[0] / max(1, len(gin)) if f'{sysdir}/' + fn in G else np.nan
    return len(mi - mo) / max(1, len(mi)), d
# (a)
n2 = pd.DataFrame([dict(file=f, uid=f[:5], lang=f[:2], ier=ier_d(f, 'enh_null2')[0], gate_d=ier_d(f, 'enh_null2')[1]) for f in sub])
n1 = df[df.system == 'null']
enh = df[(df.system != 'null') & df.gate_d.notna()].copy()
R['null2'] = dict(alt10=float((n2.ier >= 0.1).mean()), mean_ier=float(n2.ier.mean()), gate_p95=float(np.percentile(n2.gate_d, 95)), gate_mean=float(n2.gate_d.mean()),
                  null1_gate_p95=float(np.percentile(n1.gate_d, 95)))
def pol(acc, fr):
    a = fr[acc]; return dict(coverage=float(acc.mean()), residual=float(a['alt_10'].mean()), recall=float(((~acc) & (fr.alt_10 == 1)).sum() / max(1, (fr.alt_10 == 1).sum())), kept=float(np.where(acc, fr['d_OVRL'], 0).mean()))
even = lambda s: s.str[2:].astype(int) % 2 == 0
tau2 = {l: float(np.percentile(n2[(n2.lang == l) & even(n2.uid)]['gate_d'], 95)) for l in ('en', 'ko')}
both = pd.concat([n1[['uid', 'lang', 'gate_d']], n2[['uid', 'lang', 'gate_d']]])
tau12 = {l: float(np.percentile(both[(both.lang == l) & even(both.uid)]['gate_d'], 95)) for l in ('en', 'ko')}
ev = enh[~even(enh.uid)]
R['calib_null2'] = dict(tau=tau2, **pol(ev['gate_d'] <= ev['lang'].map(tau2), ev))
R['calib_null12'] = dict(tau=tau12, **pol(ev['gate_d'] <= ev['lang'].map(tau12), ev))
# (b) cascade, using calibrated tau from null1 even half (pre-specified calibration)
S = json.load(open(os.path.join(OUT, 'summary.json'), encoding='utf-8')); tau1 = S['rq3']['tau_cal']
order = sorted(['re_enhance', 'voicefixer', 'dfn3', 're_denoise'], key=lambda s: -S['systems'][s]['d_ovrl'])
rows = []
for fn, g in enh.groupby('file'):
    g = g.set_index('system'); lang = fn[:2]; chosen = None
    for s in order:
        if s in g.index and g.loc[s, 'gate_d'] <= tau1[lang]: chosen = s; break
    if chosen: rows.append(dict(file=fn, uid=fn[:5], chosen=chosen, alt=int(g.loc[chosen, 'alt_10']), dovrl=float(g.loc[chosen, 'd_OVRL'])))
    else: rows.append(dict(file=fn, uid=fn[:5], chosen='input', alt=0, dovrl=0.0))
C = pd.DataFrame(rows)
best = enh.loc[enh.groupby('file')['OVRL_out'].idxmax()]
R['cascade'] = dict(order=order, all=dict(altered=float(C.alt.mean()), mean_dovrl=float(C.dovrl.mean()), share_input=float((C.chosen == 'input').mean()), chosen=C.chosen.value_counts().to_dict()),
                    odd_half=dict(altered=float(C[~even(C.uid)].alt.mean()), mean_dovrl=float(C[~even(C.uid)].dovrl.mean())),
                    P1_max_ovrl=dict(altered=float(best.alt_10.mean()), mean_dovrl=float(best.d_OVRL.mean())),
                    best_single_safe=dict(system='re_denoise', altered=float(enh[enh.system == 're_denoise'].alt_10.mean()), mean_dovrl=float(enh[enh.system == 're_denoise'].d_OVRL.mean())))
# (c) false rejections at calibrated tau (all data)
acc = enh['gate_d'] <= enh['lang'].map(tau1); rej = enh[~acc]
R['false_reject'] = dict(n_rejected=int(len(rej)), share_unaltered_among_rejected=float((rej.alt_10 == 0).mean()), mean_dovrl_unaltered_rejected=float(rej[rej.alt_10 == 0].d_OVRL.mean()),
                         by_system={s: dict(rejected=int(len(g)), unaltered=int((g.alt_10 == 0).sum())) for s, g in rej.groupby('system')})
# (d) Clopper-Pearson for 0/30 and 30/30
cp = lambda k, n: [float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0, float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]
R['clopper'] = {'0/30': cp(0, 30), '30/30': cp(30, 30), '29/30': cp(29, 30), '27/30': cp(27, 30)}
# (e) independent judge
W = load_asr('asr_w2v.jsonl')
rows = []
for _, r in df.iterrows():
    fn = r['file']
    if int(fn[2:5]) % 2 == 1: continue
    kin = 'inputs/' + fn; k = f"enh_{r['system']}/" + fn
    if kin not in W or k not in W: continue
    lang = r['lang']; ref = norm_tokens(meta[fn]['ref_norm'], lang)
    ein, mi = align(ref, norm_tokens(W[kin], lang)); _, mo = align(ref, norm_tokens(W[k], lang))
    rows.append(dict(file=fn, uid=r['uid'], system=r['system'], lang=lang, cond=r['cond'], ier_w=len(mi - mo) / max(1, len(mi)), er_in_w=ein / max(1, len(ref)), alt_whisper=int(r['alt_10']), gate_d=r['gate_d']))
Wd = pd.DataFrame(rows)
if len(Wd):
    Wd['alt_w'] = (Wd.ier_w >= 0.10).astype(int); e2 = Wd[Wd.system != 'null']
    R['w2v'] = dict(n=int(len(Wd)), n_by_system=Wd.system.value_counts().to_dict(), er_in_by_lang={l: float(g.drop_duplicates('file').er_in_w.mean()) for l, g in Wd.groupby('lang')},
                    alt_w_by_system={s: float(g.alt_w.mean()) for s, g in Wd.groupby('system')},
                    alt_whisper_same_clips={s: float(g.alt_whisper.mean()) for s, g in Wd.groupby('system')},
                    agreement={s: float((g.alt_w == g.alt_whisper).mean()) for s, g in Wd.groupby('system')},
                    kappa_enh=float(cohen_kappa_score(e2.alt_w, e2.alt_whisper)) if e2.alt_w.nunique() == 2 else None,
                    gate_auc_vs_w2v=float(roc_auc_score(e2.alt_w, e2.gate_d)) if e2.alt_w.nunique() == 2 else None,
                    gate_auc_vs_whisper_same=float(roc_auc_score(e2.alt_whisper, e2.gate_d)) if e2.alt_whisper.nunique() == 2 else None,
                    by_lang={f'{s}|{l}': float(g.alt_w.mean()) for (s, l), g in Wd.groupby(['system', 'lang'])})
    Wd.to_csv(os.path.join(OUT, 'per_clip_w2v.csv'), index=False)
# (f) seed
SJ = {}
p = os.path.join(DATA, 'seed_asr_judge.jsonl')
if os.path.exists(p):
    for l in open(p, encoding='utf-8'):
        x = json.loads(l); SJ[x['key']] = x['text']
    rows = []
    for k, t in SJ.items():
        fn = k.split('/')[1]; lang = fn[:2]; ref = norm_tokens(meta[fn]['ref_norm'], lang)
        _, mi = align(ref, norm_tokens(J['inputs/' + fn], lang)); _, m1 = align(ref, norm_tokens(J['enh_re_enhance/' + fn], lang)); _, m2 = align(ref, norm_tokens(t, lang))
        a1 = norm_tokens(J['enh_re_enhance/' + fn], lang)
        rows.append(dict(file=fn, ier1=len(mi - m1) / max(1, len(mi)), ier2=len(mi - m2) / max(1, len(mi)), between=align(a1, norm_tokens(t, lang))[0] / max(1, len(a1))))
    Sd = pd.DataFrame(rows); Sd['a1'] = (Sd.ier1 >= 0.1).astype(int); Sd['a2'] = (Sd.ier2 >= 0.1).astype(int)
    R['seed'] = dict(n=int(len(Sd)), alt_run_main=float(Sd.a1.mean()), alt_run_seed1=float(Sd.a2.mean()), label_agreement=float((Sd.a1 == Sd.a2).mean()),
                     mean_ier_main=float(Sd.ier1.mean()), mean_ier_seed1=float(Sd.ier2.mean()), mean_between_run_transcript_diff=float(Sd.between.mean()),
                     by_cond={c: dict(main=float(g.a1.mean()), seed1=float(g.a2.mean())) for c, g in Sd.groupby(Sd.file.str[6])})
json.dump(R, open(os.path.join(OUT, 'r2_analyses.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float))
