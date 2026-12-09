# -*- coding: utf-8 -*-
"""Facts for AUTHOR CHECK items raised in R1 (values only; no new hypotheses)."""
import os, json, glob
import numpy as np, pandas as pd
from analysis import norm_tokens, align, load_asr, DATA, OUT
from sklearn.metrics import roc_auc_score
meta = {m['file']: m for m in json.load(open(os.path.join(DATA, 'inputs_meta.json'), encoding='utf-8'))}
sub = json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8'))
df = pd.read_csv(os.path.join(OUT, 'per_clip.csv'), keep_default_na=False, na_values=[''])
J = load_asr('asr_judge.jsonl'); G = load_asr('asr_gate_small.jsonl')
V = {}
# matched tokens in input
mi = []
for fn in sub:
    lang = meta[fn]['lang'][:2]; ref = norm_tokens(meta[fn]['ref_norm'], lang)
    _, m = align(ref, norm_tokens(J['inputs/' + fn], lang)); mi.append(len(m))
mi = np.array(mi); V['matched_tokens_input'] = dict(min=int(mi.min()), n_lt5=int((mi < 5).sum()), n_zero=int((mi == 0).sum()), median=float(np.median(mi)))
V['ref_tokens'] = {l: dict(median=float(np.median([len(norm_tokens(meta[f]['ref_norm'], l)) for f in sub if f.startswith(l)])), min=int(min(len(norm_tokens(meta[f]['ref_norm'], l)) for f in sub if f.startswith(l)))) for l in ('en', 'ko')}
# sample comparison 100 vs 30 (clean durations)
allc = [m for m in meta.values() if m['cond'] == 'C0']
for l in ('en_us', 'ko_kr'):
    a = [m['dur_s'] for m in allc if m['lang'] == l]; s = [m['dur_s'] for m in allc if m['lang'] == l and int(m['uid'][2:]) < 30]
    V[f'dur_{l}'] = dict(all100_mean=float(np.mean(a)), sub30_mean=float(np.mean(s)))
# sentence-id overlap between languages in the subset
sid = {l: set(m['fleurs_sid'] for m in allc if m['lang'] == l and int(m['uid'][2:]) < 30) for l in ('en_us', 'ko_kr')}
V['sid_overlap_en_ko'] = len(sid['en_us'] & sid['ko_kr'])
V['gender_subset'] = {l: dict(pd.Series([m['gender'] for m in allc if m['lang'] == l and int(m['uid'][2:]) < 30]).value_counts()) for l in ('en_us', 'ko_kr')}
# error types (S/D/I) of judge transcripts of outputs vs reference, altered outputs only
def sdi(ref, hyp):
    n, m = len(ref), len(hyp); D = np.zeros((n + 1, m + 1), dtype=np.int32); D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, Dl, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += int(ref[i - 1] != hyp[j - 1]); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1: Dl += 1; i -= 1
        else: I += 1; j -= 1
    return S, Dl, I
et = {}
for s, g in df[(df.system != 'null') & (df.alt_10 == 1)].groupby('system'):
    tot = np.zeros(3)
    for _, r in g.iterrows():
        lang = r['lang']; ref = norm_tokens(meta[r['file']]['ref_norm'], lang)
        tot += np.array(sdi(ref, norm_tokens(J[f"enh_{s}/" + r['file']], lang)))
        tot -= np.array(sdi(ref, norm_tokens(J['inputs/' + r['file']], lang)))
    et[s] = dict(delta_sub=int(tot[0]), delta_del=int(tot[1]), delta_ins=int(tot[2]), n=int(len(g)))
V['error_type_delta_altered'] = et
# AUROC on odd half
enh = df[(df.system != 'null') & df.gate_d.notna()]
odd = enh[enh.uid.str[2:].astype(int) % 2 == 1]
V['auc_odd_half'] = float(roc_auc_score(odd.alt_10, odd.gate_d))
# percentile of pre-specified split in random splits
R1 = json.load(open(os.path.join(OUT, 'r1_analyses.json'), encoding='utf-8'))
# recompute 200 splits quickly to get distributions
RNG = np.random.default_rng(7); uids = sorted(df.uid.unique()); nul = df[df.system == 'null']
covs, taus_en = [], []
for _ in range(200):
    cal = []
    for l in ('en', 'ko'):
        lu = [u for u in uids if u.startswith(l)]; cal += list(RNG.choice(lu, len(lu) // 2, replace=False))
    cal = set(cal)
    tau = {l: np.percentile(nul[(nul.lang == l) & nul.uid.isin(cal)]['gate_d'], 95) for l in ('en', 'ko')}
    ev = enh[~enh.uid.isin(cal)]; acc = ev['gate_d'] <= ev['lang'].map(tau); covs.append(acc.mean()); taus_en.append(tau['en'])
V['prespecified_split_percentile'] = dict(coverage_pct_rank=float(np.mean(np.array(covs) < 0.615) * 100), tau_en_pct_rank=float(np.mean(np.array(taus_en) < 0.1111) * 100), max_cov=float(np.max(covs)))
# CPU vs GPU label change on the clips transcribed both ways
cpu = {}
for p in glob.glob(os.path.join(DATA, 'cpu_int8_asr_judge*.jsonl')):
    for l in open(p, encoding='utf-8'):
        try: x = json.loads(l); cpu[x['key']] = x['text']
        except Exception: pass
ch = 0; tot = 0
for k in cpu:
    d, fn = k.split('/')
    if d == 'inputs' or k not in J or ('inputs/' + fn) not in cpu: continue
    lang = fn[:2]; ref = norm_tokens(meta[fn]['ref_norm'], lang)
    def ier(Tin, Tout):
        _, a = align(ref, norm_tokens(Tin, lang)); _, b = align(ref, norm_tokens(Tout, lang)); return len(a - b) / max(1, len(a))
    l1 = ier(J['inputs/' + fn], J[k]) >= 0.1; l2 = ier(cpu['inputs/' + fn], cpu[k]) >= 0.1; tot += 1; ch += int(l1 != l2)
V['cpu_gpu_label_changes'] = dict(n_output_clips_with_both=tot, label_changes=ch)
# ASR timing on GPU
for name in ('asr_judge.jsonl', 'asr_gate_small.jsonl', 'asr_gate_base.jsonl'):
    secs = []; durs = []
    for l in open(os.path.join(DATA, name), encoding='utf-8'):
        x = json.loads(l); fn = x['key'].split('/')[1]; secs.append(x['sec']); durs.append(meta[fn]['dur_s']); dev = x.get('device')
    V['rtf_' + name] = dict(device=dev, rtf_median=float(np.median(np.array(secs) / np.array(durs))), n=len(secs))
# RT60 of simulated rooms (regenerate 5 RIRs with the same generator)
try:
    import pyroomacoustics as pra
    from prepare import rir_classroom
    rng = np.random.default_rng(1); rts = []
    for _ in range(5):
        h = rir_classroom(rng); rts.append(float(pra.experimental.measure_rt60(h, fs=16000)))
    V['rt60_measured'] = dict(values=rts, mean=float(np.mean(rts)))
except Exception as e:
    V['rt60_error'] = str(e)
json.dump(V, open(os.path.join(OUT, 'r2_values.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
print(json.dumps(V, indent=1, ensure_ascii=False, default=float))
