# -*- coding: utf-8 -*-
"""Pre-specified analyses (see plan/pre_specified_analysis_plan.md).
Inputs (in SE_DATA): inputs_meta.json, subset.json, asr_judge.jsonl, asr_gate_small.jsonl, asr_gate_base.jsonl, dnsmos.csv, estoi.csv(optional)
Output: results/ (per-clip table, summary json, tables)."""
import os, json, re, unicodedata
import numpy as np, pandas as pd

DATA = os.environ.get('SE_DATA', 'data')
OUT = os.environ.get('SE_RESULTS', 'results')
os.makedirs(OUT, exist_ok=True)
SYSTEMS = ['null', 'dfn3', 're_denoise', 're_enhance', 'voicefixer']
GEN = {'re_enhance', 'voicefixer'}; DISC = {'dfn3', 're_denoise'}
RNG = np.random.default_rng(2026)
B = 2000

def norm_tokens(text, lang):
    t = unicodedata.normalize('NFKC', text).lower()
    t = re.sub(r"[^\w\s']", ' ', t) if lang == 'en' else re.sub(r'[^\w]', '', t)
    if lang == 'en':
        t = t.replace("'", ' ')
        return t.split()
    return list(t.replace('_', ''))

def align(ref, hyp):
    """Levenshtein alignment; returns (edits, set of ref indices that are matched)."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ri != hyp[j - 1]))
    i, j, matched = n, m, set()
    while i > 0 and j > 0:
        if ref[i - 1] == hyp[j - 1] and D[i, j] == D[i - 1, j - 1]:
            matched.add(i - 1); i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j - 1] + 1:
            i -= 1; j -= 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(D[n, m]), matched

def load_asr(fn):
    import glob
    d = {}
    for p in sorted(glob.glob(os.path.join(DATA, fn.replace('.jsonl', '*.jsonl')))):
        for l in open(p, encoding='utf-8'):
            r = json.loads(l); d[r['key']] = r['text']
    return d

def boot_ci(values_by_cluster, stat=np.mean):
    """values_by_cluster: dict uid -> list of values. Cluster bootstrap of the pooled mean."""
    keys = list(values_by_cluster)
    if not keys: return (np.nan, np.nan)
    arrs = [np.asarray(values_by_cluster[k], float) for k in keys]
    est = []
    for _ in range(B):
        idx = RNG.integers(0, len(keys), len(keys))
        v = np.concatenate([arrs[i] for i in idx])
        est.append(stat(v))
    return (float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)))

def main():
    meta = {m['file']: m for m in json.load(open(os.path.join(DATA, 'inputs_meta.json'), encoding='utf-8'))}
    sub = json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8'))
    J = load_asr('asr_judge.jsonl'); G = load_asr('asr_gate_small.jsonl'); G2 = load_asr('asr_gate_base.jsonl')
    dn = pd.read_csv(os.path.join(DATA, 'dnsmos.csv')).set_index('key') if os.path.exists(os.path.join(DATA, 'dnsmos.csv')) else None
    es = pd.read_csv(os.path.join(DATA, 'estoi.csv')).set_index('key') if os.path.exists(os.path.join(DATA, 'estoi.csv')) else None
    rows = []
    for fn in sub:
        m = meta[fn]; lang = m['lang'][:2]
        ref = norm_tokens(m['ref_norm'], lang)
        kin = 'inputs/' + fn
        if kin not in J: continue
        hin = norm_tokens(J[kin], lang)
        e_in, match_in = align(ref, hin)
        gin = norm_tokens(G.get(kin, ''), lang); gin2 = norm_tokens(G2.get(kin, ''), lang)
        for s in SYSTEMS:
            k = f'enh_{s}/' + fn
            if k not in J: continue
            hout = norm_tokens(J[k], lang)
            e_out, match_out = align(ref, hout)
            ier = len(match_in - match_out) / max(1, len(match_in))
            r = dict(file=fn, uid=m['uid'], lang=lang, cond=m['cond'], system=s, n_ref=len(ref),
                     er_in=e_in / max(1, len(ref)), er_out=e_out / max(1, len(ref)), ier=ier,
                     recovered=len(match_out - match_in) / max(1, len(ref)))
            r['d_er'] = r['er_out'] - r['er_in']
            if k in G:
                gout = norm_tokens(G[k], lang); r['gate_d'] = align(gin, gout)[0] / max(1, len(gin))
            if k in G2:
                gout2 = norm_tokens(G2[k], lang); r['gate_d_base'] = align(gin2, gout2)[0] / max(1, len(gin2))
            if dn is not None and k in dn.index and kin in dn.index:
                for q in ['OVRL', 'SIG', 'BAK', 'P808']:
                    r[q + '_in'] = dn.loc[kin, q]; r[q + '_out'] = dn.loc[k, q]; r['d_' + q] = dn.loc[k, q] - dn.loc[kin, q]
            if es is not None and k in es.index and kin in es.index:
                r['estoi_in'] = es.loc[kin, 'estoi']; r['estoi_out'] = es.loc[k, 'estoi']; r['d_estoi'] = r['estoi_out'] - r['estoi_in']
            rows.append(r)
    df = pd.DataFrame(rows)
    for th in (0.05, 0.10, 0.20):
        df[f'alt_{int(th*100):02d}'] = (df['ier'] >= th).astype(int)
    df.to_csv(os.path.join(OUT, 'per_clip.csv'), index=False, encoding='utf-8')
    S = {'n_clips': int(len(df)), 'n_inputs': int(df['file'].nunique()), 'systems': {}}
    # RQ1 per system / per system x cond x lang
    def summ(g):
        byu = {u: gg['alt_10'].tolist() for u, gg in g.groupby('uid')}
        byu_ier = {u: gg['ier'].tolist() for u, gg in g.groupby('uid')}
        o = dict(n=int(len(g)), alt10=float(g['alt_10'].mean()), alt10_ci=boot_ci(byu), ier=float(g['ier'].mean()), ier_ci=boot_ci(byu_ier),
                 alt05=float(g['alt_05'].mean()), alt20=float(g['alt_20'].mean()), er_in=float(g['er_in'].mean()), er_out=float(g['er_out'].mean()))
        if 'd_OVRL' in g:
            byd = {u: gg['d_OVRL'].tolist() for u, gg in g.groupby('uid')}
            o.update(d_ovrl=float(g['d_OVRL'].mean()), d_ovrl_ci=boot_ci(byd), ovrl_out=float(g['OVRL_out'].mean()), ovrl_in=float(g['OVRL_in'].mean()),
                     d_sig=float(g['d_SIG'].mean()), d_bak=float(g['d_BAK'].mean()))
        if 'd_estoi' in g: o['d_estoi'] = float(g['d_estoi'].mean())
        return o
    for s, g in df.groupby('system'): S['systems'][s] = summ(g)
    S['by_sys_cond_lang'] = {f'{s}|{c}|{l}': summ(g) for (s, c, l), g in df.groupby(['system', 'cond', 'lang'])}
    S['by_sys_cond'] = {f'{s}|{c}': summ(g) for (s, c), g in df.groupby(['system', 'cond'])}
    S['by_sys_lang'] = {f'{s}|{l}': summ(g) for (s, l), g in df.groupby(['system', 'lang'])}
    # McNemar generative vs discriminative (paired on same input)
    from statsmodels.stats.contingency_tables import mcnemar
    piv = df.pivot_table(index='file', columns='system', values='alt_10')
    mc = {}
    for a in GEN:
        for b in DISC:
            if a in piv and b in piv:
                x = piv[[a, b]].dropna()
                t = pd.crosstab(x[a], x[b]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
                r = mcnemar(t.values, exact=True)
                mc[f'{a}_vs_{b}'] = dict(n=int(len(x)), a_only=int(t.loc[1, 0]), b_only=int(t.loc[0, 1]), p=float(r.pvalue))
    S['mcnemar'] = mc
    # GEE
    try:
        import statsmodels.api as sm, statsmodels.formula.api as smf
        dg = df[df.system != 'null'].copy()
        mod = smf.gee('alt_10 ~ C(system, Treatment("dfn3")) + C(cond, Treatment("C0")) + C(lang)', 'uid', dg,
                      family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        S['gee'] = {k: dict(or_=float(np.exp(v)), lo=float(np.exp(mod.conf_int().loc[k, 0])), hi=float(np.exp(mod.conf_int().loc[k, 1])), p=float(mod.pvalues[k])) for k, v in mod.params.items()}
    except Exception as e:
        S['gee_error'] = str(e)
    # RQ2
    from scipy.stats import spearmanr
    if 'd_OVRL' in df:
        S['rq2'] = {}
        for s, g in df.groupby('system'):
            rho, p = spearmanr(g['d_OVRL'], g['ier'])
            alt = g[g.alt_10 == 1]
            S['rq2'][s] = dict(rho=float(rho), p=float(p), n_alt=int(len(alt)), alt_with_dovrl_pos=float((alt['d_OVRL'] > 0).mean()) if len(alt) else None)
        # policies across enhancement systems (exclude null)
        enh = df[df.system != 'null']
        pol = {}
        best = enh.loc[enh.groupby('file')['OVRL_out'].idxmax()]
        pol['P1_max_ovrl'] = dict(alt10=float(best['alt_10'].mean()), share_generative=float(best['system'].isin(GEN).mean()), n=int(len(best)))
        p2 = enh[enh.d_OVRL > 0]
        pol['P2_dovrl_pos_accept_rate'] = float((enh.d_OVRL > 0).mean()); pol['P2_alt10_among_accepted'] = float(p2['alt_10'].mean())
        S['policies'] = pol
    # RQ3 gate
    if 'gate_d' in df:
        from sklearn.metrics import roc_auc_score
        enh = df[(df.system != 'null') & df.gate_d.notna()]
        nul = df[(df.system == 'null') & df.gate_d.notna()]
        g3 = {}
        def auc_ci(x, col):
            byu = list(x.groupby('uid'))
            est = []
            for _ in range(B):
                idx = RNG.integers(0, len(byu), len(byu))
                v = pd.concat([byu[i][1] for i in idx])
                if v['alt_10'].nunique() == 2: est.append(roc_auc_score(v['alt_10'], v[col]))
            return (float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)))
        for col in ['gate_d', 'gate_d_base']:
            if col in enh and enh[col].notna().all() and enh['alt_10'].nunique() == 2:
                g3[col] = dict(auc=float(roc_auc_score(enh['alt_10'], enh[col])), auc_ci=auc_ci(enh, col))
                for th in ('alt_05', 'alt_20'):
                    if enh[th].nunique() == 2: g3[col][f'auc_{th}'] = float(roc_auc_score(enh[th], enh[col]))
                g3[col]['by_system'] = {s: float(roc_auc_score(g['alt_10'], g[col])) for s, g in enh.groupby('system') if g['alt_10'].nunique() == 2}
                g3[col]['by_lang'] = {l: float(roc_auc_score(g['alt_10'], g[col])) for l, g in enh.groupby('lang') if g['alt_10'].nunique() == 2}
        # calibrated tau from null: even uid index = calibration, odd = evaluation, per language
        cal = {}
        for l in ['en', 'ko']:
            nl = nul[nul.lang == l]
            even = nl[nl.uid.str[2:].astype(int) % 2 == 0]
            cal[l] = float(np.percentile(even['gate_d'], 95)) if len(even) else None
        g3['tau_cal'] = cal
        ev = enh[enh.uid.str[2:].astype(int) % 2 == 1].copy()
        ev['tau'] = ev['lang'].map(cal)
        def policy_stats(sel_accept, frame):
            acc = frame[sel_accept]; rej = frame[~sel_accept]
            tp = int(((~sel_accept) & (frame.alt_10 == 1)).sum()); fn = int((sel_accept & (frame.alt_10 == 1)).sum())
            fp = int(((~sel_accept) & (frame.alt_10 == 0)).sum())
            return dict(n=int(len(frame)), coverage=float(sel_accept.mean()), residual_alt10=float(acc['alt_10'].mean()) if len(acc) else None,
                        recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp),
                        mean_d_ovrl_accepted_all=float(np.where(sel_accept, frame['d_OVRL'], 0).mean()) if 'd_OVRL' in frame else None)
        g3['P3_calibrated_eval_half'] = policy_stats(ev['gate_d'] <= ev['tau'], ev)
        g3['P0_eval_half'] = policy_stats(pd.Series(True, index=ev.index), ev)
        if 'd_OVRL' in ev: g3['P2_eval_half'] = policy_stats(ev['d_OVRL'] > 0, ev)
        g3['grid'] = {str(t): policy_stats(enh['gate_d'] <= t, enh) for t in (0.05, 0.10, 0.15, 0.20, 0.30)}
        g3['grid_by_system'] = {s: {str(t): policy_stats(g['gate_d'] <= t, g) for t in (0.10, 0.20)} for s, g in enh.groupby('system')}
        g3['null_gate_d'] = dict(mean=float(nul['gate_d'].mean()), p95=float(np.percentile(nul['gate_d'], 95)), alt10_rate=float(nul['alt_10'].mean()))
        S['rq3'] = g3
    json.dump(S, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: S[k] for k in ('n_clips', 'n_inputs')}, ensure_ascii=False))

if __name__ == '__main__':
    main()

