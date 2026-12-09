# -*- coding: utf-8 -*-
"""Markdown tables from results/summary.json and per_clip.csv (numbers are copied, not retyped)."""
import os, json
import pandas as pd, numpy as np
RES = os.environ.get('SE_RESULTS', 'results')
S = json.load(open(os.path.join(RES, 'summary.json'), encoding='utf-8'))
df = pd.read_csv(os.path.join(RES, 'per_clip.csv'), keep_default_na=False, na_values=[''])
LAB = {'null': 'Null control', 'dfn3': 'DeepFilterNet3', 're_denoise': 'RE denoiser', 're_enhance': 'RE enhancer', 'voicefixer': 'VoiceFixer'}
TYPE = {'null': '-', 'dfn3': 'Discriminative', 're_denoise': 'Discriminative', 're_enhance': 'Generative', 'voicefixer': 'Generative'}
order = ['null', 'dfn3', 're_denoise', 're_enhance', 'voicefixer']
pc = lambda x: f'{100*x:.1f}'
ci = lambda c: f'[{100*c[0]:.1f}, {100*c[1]:.1f}]'
out = []
out.append('Table 2. Content alteration and quality change per system (all 240 inputs; 95% cluster-bootstrap CIs in brackets).\n')
out.append('| System | Type | Altered, IER ≥ 0.10 (%) | Mean IER (%) | ER input → output (%) | ΔOVRL | ΔSIG | ΔBAK | ΔESTOI |')
out.append('|-|-|-|-|-|-|-|-|-|')
for s in order:
    d = S['systems'][s]
    out.append(f"| {LAB[s]} | {TYPE[s]} | {pc(d['alt10'])} {ci(d['alt10_ci'])} | {pc(d['ier'])} {ci(d['ier_ci'])} | {pc(d['er_in'])} → {pc(d['er_out'])} | "
               f"{d['d_ovrl']:+.2f} [{d['d_ovrl_ci'][0]:+.2f}, {d['d_ovrl_ci'][1]:+.2f}] | {d['d_sig']:+.2f} | {d['d_bak']:+.2f} | {d.get('d_estoi', float('nan')):+.3f} |")
out.append('\nTable 3. Altered rate (%, IER ≥ 0.10) by condition and language.\n')
conds = ['C0', 'N', 'R', 'B']
out.append('| System | ' + ' | '.join(f'{c} en | {c} ko' for c in conds) + ' |')
out.append('|-|' + '-|' * 8)
for s in order:
    row = [LAB[s]]
    for c in conds:
        for l in ('en', 'ko'):
            row.append(pc(S['by_sys_cond_lang'][f'{s}|{c}|{l}']['alt10']))
    out.append('| ' + ' | '.join(row) + ' |')
out.append('\nTable 4. Acceptance policies over the four enhancers.\n')
r3 = S['rq3']; pol = S['policies']
out.append('| Policy | Evaluated on | Coverage (%) | Altered among accepted (%) | Recall of altered (%) | Precision (%) | Mean ΔOVRL kept |')
out.append('|-|-|-|-|-|-|-|')
def prow(name, on, d):
    return f"| {name} | {on} | {pc(d['coverage'])} | {pc(d['residual_alt10'])} | {pc(d['recall'])} | {pc(d['precision'])} | {d['mean_d_ovrl_accepted_all']:+.2f} |"
out.append(prow('P0 accept all', 'odd-index half', r3['P0_eval_half']))
out.append(prow('P2 ΔOVRL > 0', 'odd-index half', r3['P2_eval_half']))
out.append(prow(f"P3 gate, calibrated τ (en {r3['tau_cal']['en']:.3f}, ko {r3['tau_cal']['ko']:.3f})", 'odd-index half', r3['P3_calibrated_eval_half']))
for t in ('0.1', '0.2', '0.3'):
    out.append(prow(f'P3 gate, τ = {float(t):.2f}', 'all', r3['grid'][t]))
out.append(f"\nP1 (highest OVRL among enhancers per input): altered {pc(pol['P1_max_ovrl']['alt10'])}% of {pol['P1_max_ovrl']['n']} selected outputs; generative share {pc(pol['P1_max_ovrl']['share_generative'])}%.")
open(os.path.join(RES, 'tables.md'), 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print('\n'.join(out))

