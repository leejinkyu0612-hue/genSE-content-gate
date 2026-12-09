# -*- coding: utf-8 -*-
"""Run torch-based enhancers on CPU.
systems:
  re_denoise : Resemble-Enhance denoiser only (discriminative UNet)
  re_enhance : Resemble-Enhance enhancer (latent conditional flow matching + vocoder); library defaults nfe=32, midpoint, lambd=0.5, tau=0.5
  voicefixer : VoiceFixer mode 0 (analysis ResUNet + neural vocoder)
Outputs are resampled to 16 kHz mono PCM16 and length-matched to the input (pad/trim) so that ASR/DNSMOS see equal durations.
Usage: python enhance_torch.py --system re_enhance --shard 0 --nshards 2 --threads 5 [--nfe 32 --tau 0.5 --lambd 0.5 --tag ...]"""
import argparse, glob, os, sys, time, json, types
import numpy as np, soundfile as sf

DATA = os.environ.get('SE_DATA', 'data')
from pathlib import Path
import pathlib
pathlib.PosixPath = pathlib.WindowsPath  # checkpoint pickles PosixPath objects
RUN_DIR = Path(os.environ.get('SE_TOOLS', 'tools')) / 'resemble_repo' / 'enhancer_stage2'

def fit_len(y, n):
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--system', required=True); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--threads', type=int, default=5); ap.add_argument('--nfe', type=int, default=32); ap.add_argument('--tau', type=float, default=0.5)
    ap.add_argument('--lambd', type=float, default=0.5); ap.add_argument('--solver', default='midpoint'); ap.add_argument('--tag', default='')
    ap.add_argument('--subset', default=''); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    import torch, torchaudio
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    out_dir = os.path.join(DATA, 'enh_' + a.system + (('_' + a.tag) if a.tag else ''))
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA, 'inputs', '*.wav')))
    if a.subset:
        keep = set(json.load(open(a.subset, encoding='utf-8')))
        files = [f for f in files if os.path.basename(f) in keep]
    files = [f for i, f in enumerate(files) if i % a.nshards == a.shard]
    log = open(os.path.join(out_dir, f'_timing_shard{a.shard}.jsonl'), 'a', encoding='utf-8')
    if a.system.startswith('re_'):
        from resemble_enhance.enhancer.inference import denoise, enhance
    elif a.system == 'voicefixer':
        from voicefixer import VoiceFixer
        vf = VoiceFixer()
    for f in files:
        dst = os.path.join(out_dir, os.path.basename(f))
        if os.path.exists(dst): continue
        x, sr = sf.read(f, dtype='float32'); n = len(x)
        t0 = time.time()
        if a.system.startswith('re_'):
            dwav = torch.from_numpy(x)
            if a.system == 're_denoise':
                y, osr = denoise(dwav, sr, 'cpu', run_dir=RUN_DIR)
            else:
                y, osr = enhance(dwav, sr, 'cpu', nfe=a.nfe, solver=a.solver, lambd=a.lambd, tau=a.tau, run_dir=RUN_DIR)
            y = y.detach().cpu()
            if osr != 16000: y = torchaudio.functional.resample(y, osr, 16000)
            y = y.numpy()
        elif a.system == 'voicefixer':
            tmp_out = dst + '.vf.wav'
            vf.restore(input=f, output=tmp_out, cuda=False, mode=0)
            y, osr = sf.read(tmp_out, dtype='float32'); os.remove(tmp_out)
            if y.ndim > 1: y = y.mean(1)
            if osr != 16000:
                y = torchaudio.functional.resample(torch.from_numpy(y), osr, 16000).numpy()
        y = fit_len(np.asarray(y, dtype=np.float32), n)
        m = np.max(np.abs(y)) + 1e-9
        if m > 0.99: y = y * (0.99 / m)
        sf.write(dst, y, 16000, subtype='PCM_16')
        log.write(json.dumps(dict(file=os.path.basename(f), sec=round(time.time() - t0, 3), dur=round(n / sr, 3))) + '\n'); log.flush()

if __name__ == '__main__':
    main()




