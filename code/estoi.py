# -*- coding: utf-8 -*-
"""ESTOI of every subset input/output against the clean original (C0 input of the same utterance). Secondary metric."""
import os, json, glob
import numpy as np, soundfile as sf, pandas as pd
from pystoi import stoi
DATA = os.environ.get('SE_DATA', 'data')
sub = json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8'))
dirs = ['inputs'] + [d for d in os.listdir(DATA) if d.startswith('enh_') and not d.endswith('_pilot')]
rows = []
for d in dirs:
    for fn in sub:
        p = os.path.join(DATA, d, fn)
        if not os.path.exists(p): continue
        clean, sr = sf.read(os.path.join(DATA, 'inputs', fn.split('_')[0] + '_C0.wav'), dtype='float64')
        y, _ = sf.read(p, dtype='float64')
        n = min(len(clean), len(y))
        rows.append(dict(key=f'{d}/{fn}', estoi=float(stoi(clean[:n], y[:n], sr, extended=True))))
pd.DataFrame(rows).to_csv(os.path.join(DATA, 'estoi.csv'), index=False)
print('estoi', len(rows))
