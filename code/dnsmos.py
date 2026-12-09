# -*- coding: utf-8 -*-
"""DNSMOS P.835 (SIG/BAK/OVRL) + P.808 scoring, adapted verbatim from microsoft/DNS-Challenge DNSMOS/dnsmos_local.py
(non-personalised polynomial fit, 9.01 s windows, 1 s hop). Output: dnsmos.csv with one row per wav.
Usage: python dnsmos.py --dirs inputs enh_dfn3 ... --out dnsmos.csv"""
import argparse, glob, os, concurrent.futures
import numpy as np, soundfile as sf, librosa, onnxruntime as ort, pandas as pd

DATA = os.environ.get('SE_DATA', 'data')
TOOLS = os.environ.get('SE_TOOLS', 'tools')
SR = 16000; INPUT_LENGTH = 9.01
p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
so = ort.SessionOptions(); so.intra_op_num_threads = 2
sess = ort.InferenceSession(os.path.join(TOOLS, 'sig_bak_ovr.onnx'), so)
p808 = ort.InferenceSession(os.path.join(TOOLS, 'model_v8.onnx'), so)

def melspec(audio):
    m = librosa.feature.melspectrogram(y=audio, sr=SR, n_fft=321, hop_length=160, n_mels=120)
    return ((librosa.power_to_db(m, ref=np.max) + 40) / 40).T

def score(fp):
    aud, fs = sf.read(fp, dtype='float64')
    if aud.ndim > 1: aud = aud.mean(1)
    if fs != SR: aud = librosa.resample(aud, orig_sr=fs, target_sr=SR)
    L = int(INPUT_LENGTH * SR)
    audio = aud
    while len(audio) < L: audio = np.append(audio, audio)
    hops = int(np.floor(len(audio) / SR) - INPUT_LENGTH) + 1
    S, B, O, P = [], [], [], []
    for i in range(hops):
        seg = audio[int(i * SR): int((i + INPUT_LENGTH) * SR)]
        if len(seg) < L: continue
        s, b, o = sess.run(None, {'input_1': seg.astype('float32')[None, :]})[0][0]
        p = p808.run(None, {'input_1': melspec(seg[:-160]).astype('float32')[None, :, :]})[0][0][0]
        S.append(p_sig(s)); B.append(p_bak(b)); O.append(p_ovr(o)); P.append(p)
    return dict(key=os.path.basename(os.path.dirname(fp)) + '/' + os.path.basename(fp), SIG=float(np.mean(S)), BAK=float(np.mean(B)), OVRL=float(np.mean(O)), P808=float(np.mean(P)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    outp = os.path.join(DATA, a.out)
    done = set(pd.read_csv(outp)['key']) if os.path.exists(outp) else set()
    files = []
    for d in a.dirs: files += sorted(glob.glob(os.path.join(DATA, d, '*.wav')))
    import json
    SUB = set(json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8')))
    files = [f for f in files if os.path.basename(f) in SUB]
    files = [f for f in files if os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f) not in done]
    rows = []
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(score, files): rows.append(r)
    df = pd.DataFrame(rows)
    if os.path.exists(outp): df = pd.concat([pd.read_csv(outp), df])
    df.to_csv(outp, index=False); print('scored', len(rows), 'total', len(df))

if __name__ == '__main__':
    main()


