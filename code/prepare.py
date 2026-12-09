# -*- coding: utf-8 -*-
"""Sample FLEURS dev utterances and create lecture-like degraded inputs.

Conditions (pre-specified):
  C0 clean      : original recording (peak-normalised), no degradation
  N  noise      : HVAC-like pink noise + same-language babble, SNR 5 dB
  R  reverb     : classroom-like room (image method, RT60 ~0.8 s) + pink noise, SNR 20 dB
  B  bandlimit  : 4 kHz low-pass (8th-order Butterworth) + pink noise, SNR 15 dB
Usage: python prepare.py --n_per_lang 100 --seed 2026
"""
import argparse, csv, json, os, hashlib
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve

DATA = os.environ.get('SE_DATA', 'data')
FLE = os.path.join(DATA, 'fleurs')
OUT = os.path.join(DATA, 'inputs')
SR = 16000

def load_tsv(lang):
    rows = []
    with open(os.path.join(FLE, f'{lang}_dev.tsv'), encoding='utf-8') as f:
        for r in csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE):
            rows.append(dict(sid=r[0], file=r[1], raw=r[2], norm=r[3], nsamp=int(r[5]), gender=r[6]))
    return rows

def pink_noise(n, rng):
    # Voss-McCartney-like via FFT shaping (1/f power)
    w = rng.standard_normal(n)
    X = np.fft.rfft(w)
    f = np.arange(len(X)); f[0] = 1
    X = X / np.sqrt(f)
    y = np.fft.irfft(X, n)
    return y / (np.std(y) + 1e-12)

def mix_snr(s, n, snr_db):
    ps = np.mean(s ** 2) + 1e-12; pn = np.mean(n ** 2) + 1e-12
    g = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return s + g * n

def rir_classroom(rng, rt60=0.8):
    import pyroomacoustics as pra
    room_dim = [9.0, 7.0, 3.0]
    e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
    room = pra.ShoeBox(room_dim, fs=SR, materials=pra.Material(e_absorption), max_order=max_order)
    src = [1.5 + rng.uniform(-0.3, 0.3), 3.5 + rng.uniform(-0.5, 0.5), 1.6]
    mic = [src[0] + 3.0, src[1] + rng.uniform(-0.5, 0.5), 1.2]
    room.add_source(src); room.add_microphone(mic)
    room.compute_rir()
    h = np.array(room.rir[0][0], dtype=np.float64)
    return h / (np.max(np.abs(h)) + 1e-12)

def norm_peak(x, peak=0.9):
    m = np.max(np.abs(x)) + 1e-12
    return x * (peak / m)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n_per_lang', type=int, default=100); ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--min_s', type=float, default=5.0); ap.add_argument('--max_s', type=float, default=15.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    meta = []
    sos = butter(8, 4000, btype='low', fs=SR, output='sos')
    for li, lang in enumerate(['en_us', 'ko_kr']):
        rng = np.random.default_rng(a.seed + li)
        rows = [r for r in load_tsv(lang) if a.min_s * SR <= r['nsamp'] <= a.max_s * SR and os.path.exists(os.path.join(FLE, 'dev', r['file']))]
        # one recording per sentence id
        by_sid = {}
        for r in rows: by_sid.setdefault(r['sid'], []).append(r)
        sids = sorted(by_sid); rng.shuffle(sids)
        chosen_sids = sids[:a.n_per_lang]
        pool_sids = sids[a.n_per_lang:]  # babble sources, disjoint from targets
        babble_files = [by_sid[s][0]['file'] for s in pool_sids[:40]]
        for k, s in enumerate(chosen_sids):
            r = by_sid[s][rng.integers(len(by_sid[s]))]
            x, sr = sf.read(os.path.join(FLE, 'dev', r['file']), dtype='float64')
            if x.ndim > 1: x = x.mean(1)
            assert sr == SR
            x = norm_peak(x - np.mean(x), 0.5)
            uid = f"{lang[:2]}{k:03d}"
            n = len(x)
            # babble: 4 random pool utterances summed
            bab = np.zeros(n)
            for bf in rng.choice(babble_files, 4, replace=False):
                b, _ = sf.read(os.path.join(FLE, 'dev', bf), dtype='float64')
                if b.ndim > 1: b = b.mean(1)
                b = np.tile(b, int(np.ceil(n / len(b))) + 1)
                off = rng.integers(0, len(b) - n)
                seg = b[off:off + n]; bab += seg / (np.std(seg) + 1e-12)
            bab /= (np.std(bab) + 1e-12)
            pink = pink_noise(n, rng)
            hvac_babble = np.sqrt(2/3) * pink + np.sqrt(1/3) * bab
            conds = {}
            conds['C0'] = x.copy()
            conds['N'] = mix_snr(x, hvac_babble, 5.0)
            h = rir_classroom(rng)
            rev = fftconvolve(x, h)[:n]
            conds['R'] = mix_snr(rev, pink_noise(n, rng), 20.0)
            bl = sosfilt(sos, x)
            conds['B'] = mix_snr(bl, pink_noise(n, rng), 15.0)
            for c, y in conds.items():
                y = norm_peak(y, 0.5)
                fn = f"{uid}_{c}.wav"
                sf.write(os.path.join(OUT, fn), y.astype(np.float32), SR, subtype='PCM_16')
                meta.append(dict(uid=uid, lang=lang, cond=c, file=fn, fleurs_sid=r['sid'], fleurs_file=r['file'],
                                 gender=r['gender'], dur_s=round(n / SR, 3), ref_norm=r['norm'], ref_raw=r['raw']))
    with open(os.path.join(DATA, 'inputs_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print('inputs', len(meta), 'utts', len(meta) // 4)

if __name__ == '__main__':
    main()

