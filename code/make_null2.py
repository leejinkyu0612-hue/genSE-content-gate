# -*- coding: utf-8 -*-
"""Second content-preserving null control (added in review round 2): 2 ms delay and -3 dB gain."""
import json, os
import numpy as np, soundfile as sf
DATA = os.environ.get('SE_DATA', 'data')
sub = json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8'))
od = os.path.join(DATA, 'enh_null2'); os.makedirs(od, exist_ok=True)
for fn in sub:
    x, sr = sf.read(os.path.join(DATA, 'inputs', fn), dtype='float32'); d = int(0.002 * sr)
    sf.write(os.path.join(od, fn), np.concatenate([np.zeros(d, dtype=np.float32), x[:-d]]) * (10 ** (-3 / 20)), sr, subtype='PCM_16')
print('null2', len(sub))
