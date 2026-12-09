# -*- coding: utf-8 -*-
"""Independent (non-Whisper) judge ASR: wav2vec 2.0 CTC, greedy decoding, CPU.
English: facebook/wav2vec2-large-960h-lv60-self (Apache-2.0); Korean: kresnik/wav2vec2-large-xlsr-korean (Apache-2.0).
Added after review round 1 (post hoc robustness check). Output: asr_w2v.jsonl (same key format as asr.py). Resumable."""
import os, json, glob, time, argparse
import numpy as np, soundfile as sf, torch
from transformers import AutoProcessor, AutoModelForCTC
DATA = os.environ.get('SE_DATA', 'data')
ap = argparse.ArgumentParser(); ap.add_argument('--threads', type=int, default=10); ap.add_argument('--dirs', nargs='+', required=True)
a = ap.parse_args(); torch.set_num_threads(a.threads)
M = {'en': 'facebook/wav2vec2-large-960h-lv60-self', 'ko': 'kresnik/wav2vec2-large-xlsr-korean'}
REV = {'en': 'refs/pr/5', 'ko': None}  # safetensors weights (en: open PR #5 conversion of the same checkpoint)
models = {l: (AutoProcessor.from_pretrained(m), AutoModelForCTC.from_pretrained(m, revision=REV[l], use_safetensors=True).eval()) for l, m in M.items()}
sub = set(json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8')))
outp = os.path.join(DATA, 'asr_w2v.jsonl')
done = set()
if os.path.exists(outp):
    for l in open(outp, encoding='utf-8'):
        try: done.add(json.loads(l)['key'])
        except Exception: pass
with open(outp, 'a', encoding='utf-8') as fo:
    for d in a.dirs:
        for f in sorted(glob.glob(os.path.join(DATA, d, '*.wav'))):
            if os.path.basename(f) not in sub: continue
            if int(os.path.basename(f)[2:5]) % 2 == 1: continue  # robustness subset: even utterance index only (30 of 60 utterances)
            key = d + '/' + os.path.basename(f)
            if key in done: continue
            lang = 'en' if os.path.basename(f).startswith('en') else 'ko'
            proc, mod = models[lang]
            x, sr = sf.read(f, dtype='float32')
            t0 = time.time()
            with torch.inference_mode():
                inp = proc(x, sampling_rate=sr, return_tensors='pt')
                ids = mod(inp.input_values).logits.argmax(-1)
                text = proc.batch_decode(ids)[0]
            fo.write(json.dumps(dict(key=key, text=text, sec=round(time.time() - t0, 3), model=M[lang]), ensure_ascii=False) + '\n'); fo.flush()


