# -*- coding: utf-8 -*-
"""Post hoc analyses added after review round 1 (labelled exploratory/robustness in the paper).
(a) cluster-bootstrap CIs for paired differences in altered rate (generative - discriminative)
(b) calibrated-gate policy: bootstrap CIs and 200 random calibration/evaluation splits
(c) dOVRL-IER association within system x condition strata; GEE altered ~ dOVRL + system + cond + lang
(d) equal-coverage comparison: gate vs quality-based rejection (lowest dOVRL) vs random rejection
(e) delay-compensated ESTOI (cross-correlation alignment, max lag 100 ms)
(f) independent wav2vec 2.0 judge: altered rates, label agreement with Whisper judge, gate AUROC
(g) seed variability of the RE enhancer on 24 inputs."""
import os, json
import numpy as np, pandas as pd, soundfile as sf
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from analysis import norm_tokens, align, load_asr, DATA, OUT
RNG = np.random.default_rng(7)
df = pd.read_csv(os.path.join(OUT, 'per_clip.csv'), keep_default_na=False, na_values=[''])
meta = {m['file']: m for m in json.load(open(os.path.join(DATA, 'inputs_meta.json'), encoding='utf-8'))}
R = {}
uids = sorted(df.uid.unique())
def cboot(fn, B=2000):
    est = []
    for _ in range(B):
        s = RNG.choice(uids, len(uids)); est.append(fn(pd.concat([df_by_uid[u] for u in s])))
    return [float(np.nanpercentile(est, 2.5)), float(np.nanpercentile(est, 97.5))]
df_by_uid = {u: g for u, g in df.groupby('uid')}
# (a)
piv_cache = {}
def diff_rate(frame, a, b):
    p = frame.pivot_table(index=['uid', 'cond'], columns='system', values='alt_10')
    return float((p[a] - p[b]).mean())
R['paired_diff'] = {}
for a in ['re_enhance', 'voicefixer']:
    for b in ['dfn3', 're_denoise']:
        R['paired_diff'][f'{a}-{b}'] = dict(diff=diff_rate(df, a, b), ci=cboot(lambda f: diff_rate(f, a, b), B=1000))
# (b)
enh = df[(df.system != 'null') & df.gate_d.notna()].copy(); nul = df[df.system == 'null']
def calib_eval(cal_uids):
    cal_uids = set(cal_uids)
    tau = {l: np.percentile(nul[(nul.lang == l) & nul.uid.isin(cal_uids)]['gate_d'], 95) for l in ('en', 'ko')}
    ev = enh[~enh.uid.isin(cal_uids)]
    acc = ev['gate_d'] <= ev['lang'].map(tau)
    return dict(coverage=float(acc.mean()), residual=float(ev[acc]['alt_10'].mean()), recall=float(((~acc) & (ev.alt_10 == 1)).sum() / max(1, (ev.alt_10 == 1).sum())),
                p0=float(ev['alt_10'].mean()), kept=float(np.where(acc, ev['d_OVRL'], 0).mean()), tau_en=float(tau['en']), tau_ko=float(tau['ko']))
splits = []
for _ in range(200):
    cal = []
    for l in ('en', 'ko'):
        lu = [u for u in uids if u.startswith(l)]; cal += list(RNG.choice(lu, len(lu) // 2, replace=False))
    splits.append(calib_eval(cal))
S = pd.DataFrame(splits)
R['random_splits'] = {c: dict(median=float(S[c].median()), p2_5=float(S[c].quantile(0.025)), p97_5=float(S[c].quantile(0.975))) for c in S.columns}
# (c)
strat = []
for (s, c), g in df[df.system != 'null'].groupby(['system', 'cond']):
    if g['ier'].nunique() > 1:
        rho, p = spearmanr(g['d_OVRL'], g['ier']); strat.append(dict(system=s, cond=c, rho=float(rho), n=len(g)))
St = pd.DataFrame(strat)
R['strata_rho'] = dict(n_strata=int(len(St)), positive=int((St.rho > 0).sum()), median=float(St.rho.median()), by=St.to_dict('records'))
try:
    import statsmodels.api as sm, statsmodels.formula.api as smf
    dg = df[df.system != 'null'].copy(); dg['dovrl'] = dg['d_OVRL']
    m = smf.gee('alt_10 ~ dovrl + C(system) + C(cond) + C(lang)', 'uid', dg, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    R['gee_dovrl'] = dict(or_per_point=float(np.exp(m.params['dovrl'])), lo=float(np.exp(m.conf_int().loc['dovrl', 0])), hi=float(np.exp(m.conf_int().loc['dovrl', 1])), p=float(m.pvalues['dovrl']))
except Exception as e:
    R['gee_dovrl_error'] = str(e)
# (d) equal coverage
eq = {}
for t in (0.10, 0.20):
    acc = enh['gate_d'] <= t; cov = acc.mean(); k = int(round(cov * len(enh)))
    q = enh.sort_values('d_OVRL', ascending=False).head(k)  # keep highest quality gains
    rand = [enh.sample(k, random_state=int(RNG.integers(1e9)))['alt_10'].mean() for _ in range(500)]
    eq[str(t)] = dict(coverage=float(cov), gate=float(enh[acc]['alt_10'].mean()), keep_highest_dOVRL=float(q['alt_10'].mean()), random_mean=float(np.mean(rand)))
R['equal_coverage'] = eq
# (e) delay-compensated ESTOI for dfn3 and others (max lag 100 ms)
try:
    from pystoi import stoi
    rows = []
    for s in ['dfn3', 're_denoise', 're_enhance', 'voicefixer', 'null']:
        for fn in sorted(df[df.system == s]['file'].unique())[::2]:  # every second file to bound CPU time
            clean, sr = sf.read(os.path.join(DATA, 'inputs', fn.split('_')[0] + '_C0.wav'), dtype='float64')
            y, _ = sf.read(os.path.join(DATA, f'enh_{s}', fn), dtype='float64')
            n = min(len(clean), len(y)); c0, y0 = clean[:n], y[:n]
            L = int(0.1 * sr); xc = np.correlate(y0[:sr * 4], c0[:sr * 4], mode='full'); mid = len(c0[:sr * 4]) - 1
            lag = int(np.argmax(xc[mid - L: mid + L + 1]) - L)
            if lag > 0: y1, c1 = y0[lag:], c0[:n - lag]
            elif lag < 0: y1, c1 = y0[:n + lag], c0[-lag:]
            else: y1, c1 = y0, c0
            rows.append(dict(system=s, file=fn, lag_ms=lag / sr * 1000, estoi_raw=float(stoi(c0, y0, sr, extended=True)), estoi_aligned=float(stoi(c1, y1, sr, extended=True))))
    E = pd.DataFrame(rows)
    R['estoi_aligned'] = {s: dict(n=int(len(g)), median_lag_ms=float(g.lag_ms.median()), raw=float(g.estoi_raw.mean()), aligned=float(g.estoi_aligned.mean())) for s, g in E.groupby('system')}
    inp = []
    for fn in sorted(df['file'].unique())[::2]:
        clean, sr = sf.read(os.path.join(DATA, 'inputs', fn.split('_')[0] + '_C0.wav'), dtype='float64'); x, _ = sf.read(os.path.join(DATA, 'inputs', fn), dtype='float64')
        inp.append(float(stoi(clean, x, sr, extended=True)))
    R['estoi_inputs_mean_same_files'] = float(np.mean(inp))
except Exception as e:
    R['estoi_error'] = str(e)
# (f) independent judge
W = load_asr('asr_w2v.jsonl')
if W:
    rows = []
    for _, r in df.iterrows():
        fn = r['file']; kin = 'inputs/' + fn; k = f"enh_{r['system']}/" + fn
        if kin not in W or k not in W: continue
        lang = r['lang']; ref = norm_tokens(meta[fn]['ref_norm'], lang)
        _, mi = align(ref, norm_tokens(W[kin], lang)); _, mo = align(ref, norm_tokens(W[k], lang))
        rows.append(dict(file=fn, uid=r['uid'], system=r['system'], lang=lang, cond=r['cond'], ier_w=len(mi - mo) / max(1, len(mi)), er_in_w=align(ref, norm_tokens(W[kin], lang))[0] / max(1, len(ref)), alt_whisper=r['alt_10'], gate_d=r.get('gate_d')))
    Wd = pd.DataFrame(rows); Wd['alt_w'] = (Wd.ier_w >= 0.10).astype(int)
    R['w2v'] = dict(n=int(len(Wd)), er_in_by_lang={l: float(g.drop_duplicates('file').er_in_w.mean()) for l, g in Wd.groupby('lang')},
                    alt_by_system={s: float(g.alt_w.mean()) for s, g in Wd.groupby('system')},
                    agreement_with_whisper={s: float((g.alt_w == g.alt_whisper).mean()) for s, g in Wd.groupby('system')},
                    kappa=None)
    from sklearn.metrics import cohen_kappa_score
    e2 = Wd[Wd.system != 'null']
    R['w2v']['kappa'] = float(cohen_kappa_score(e2.alt_w, e2.alt_whisper))
    if e2.alt_w.nunique() == 2: R['w2v']['gate_auc_vs_w2v_label'] = float(roc_auc_score(e2.alt_w, e2.gate_d))
    R['w2v']['by_lang_alt'] = {f'{s}|{l}': float(g.alt_w.mean()) for (s, l), g in Wd.groupby(['system', 'lang'])}
    Wd.to_csv(os.path.join(OUT, 'per_clip_w2v.csv'), index=False)
# (g) seed variability
SJ = {}
p = os.path.join(DATA, 'seed_asr_judge.jsonl')
if os.path.exists(p):
    for l in open(p, encoding='utf-8'):
        x = json.loads(l); SJ[x['key']] = x['text']
    J = load_asr('asr_judge.jsonl'); rows = []
    for k, t in SJ.items():
        fn = k.split('/')[1]; lang = fn[:2]; ref = norm_tokens(meta[fn]['ref_norm'], lang)
        _, mi = align(ref, norm_tokens(J['inputs/' + fn], lang)); _, m1 = align(ref, norm_tokens(J['enh_re_enhance/' + fn], lang)); _, m2 = align(ref, norm_tokens(t, lang))
        i1 = len(mi - m1) / max(1, len(mi)); i2 = len(mi - m2) / max(1, len(mi))
        rows.append(dict(file=fn, ier_run1=i1, ier_seed1=i2, alt1=int(i1 >= 0.1), alt2=int(i2 >= 0.1), between_runs=align(norm_tokens(J['enh_re_enhance/' + fn], lang), norm_tokens(t, lang))[0] / max(1, len(norm_tokens(J['enh_re_enhance/' + fn], lang)))))
    Sd = pd.DataFrame(rows)
    R['seed'] = dict(n=int(len(Sd)), alt_run1=float(Sd.alt1.mean()), alt_seed1=float(Sd.alt2.mean()), label_agreement=float((Sd.alt1 == Sd.alt2).mean()), mean_transcript_diff_between_runs=float(Sd.between_runs.mean()))
json.dump(R, open(os.path.join(OUT, 'r1_analyses.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: v for k, v in R.items() if k not in ('strata_rho',)}, indent=1, ensure_ascii=False, default=float)[:6000])
print('strata', R['strata_rho']['n_strata'], R['strata_rho']['positive'], R['strata_rho']['median'])
