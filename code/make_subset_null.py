# -*- coding: utf-8 -*-
"""Write the pre-specified analysis subset (first 30 utterance IDs per language x 4 conditions)
and the content-preserving null control (1 ms delay, -1 dB gain) for every subset input."""
import json, os
import numpy as np, soundfile as sf
DATA = os.environ.get('SE_DATA', 'data')
meta = json.load(open(os.path.join(DATA, 'inputs_meta.json'), encoding='utf-8'))
sub = [m['file'] for m in meta if int(m['uid'][2:]) < 30]
json.dump(sub, open(os.path.join(DATA, 'subset.json'), 'w', encoding='utf-8'))
od = os.path.join(DATA, 'enh_null'); os.makedirs(od, exist_ok=True)
for fn in sub:
    x, sr = sf.read(os.path.join(DATA, 'inputs', fn), dtype='float32')
    d = int(0.001 * sr)
    y = np.concatenate([np.zeros(d, dtype=np.float32), x[:-d]]) * (10 ** (-1 / 20))
    sf.write(os.path.join(od, fn), y, sr, subtype='PCM_16')
print('subset', len(sub))

