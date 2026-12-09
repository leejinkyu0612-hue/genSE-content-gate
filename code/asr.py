# -*- coding: utf-8 -*-
"""Transcribe wav files with faster-whisper on CPU (deterministic decoding).
Usage: python asr.py --model large-v3-turbo --dirs inputs enh_dfn3 ... --out asr_turbo.jsonl --threads 10
Language is forced from the file name prefix (en/ko). Greedy decoding, temperature 0,
condition_on_previous_text False, no VAD, so that ASR settings are identical for every system.
Resumable: skips files already in the output jsonl."""
import argparse, json, os, time, glob
from faster_whisper import WhisperModel

DATA = os.environ.get('SE_DATA', 'data')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--dirs', nargs='+', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--threads', type=int, default=10)
    ap.add_argument('--compute_type', default='int8'); ap.add_argument('--device', default='cpu'); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    outp = os.path.join(DATA, a.out)
    done = set()
    if os.path.exists(outp):
        for l in open(outp, encoding='utf-8'):
            try: done.add(json.loads(l)['key'])
            except Exception: pass
    if a.device == 'cuda' and os.environ.get('SE_CUDA_DLL'):
        os.environ['PATH'] = os.environ['SE_CUDA_DLL'] + os.pathsep + os.environ['PATH']
    m = WhisperModel(a.model, device=a.device, compute_type=a.compute_type, cpu_threads=a.threads, num_workers=1)
    files = []
    for d in a.dirs:
        files += sorted(glob.glob(os.path.join(DATA, d, '*.wav')))
    SUB = set(json.load(open(os.path.join(DATA, 'subset.json'), encoding='utf-8')))
    files = [f for f in files if os.path.basename(f) in SUB]
    files = [f for i, f in enumerate(files) if i % a.nshards == a.shard]
    with open(outp, 'a', encoding='utf-8') as fo:
        for f in files:
            key = os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f)
            if key in done: continue
            lang = 'en' if os.path.basename(f).startswith('en') else 'ko'
            t0 = time.time()
            segs, info = m.transcribe(f, language=lang, beam_size=1, best_of=1, temperature=0.0,
                                      condition_on_previous_text=False, vad_filter=False, without_timestamps=True)
            text = ' '.join(s.text.strip() for s in segs).strip()
            fo.write(json.dumps(dict(key=key, text=text, sec=round(time.time() - t0, 3), model=a.model, device=a.device, compute_type=a.compute_type), ensure_ascii=False) + '\n'); fo.flush()

if __name__ == '__main__':
    main()



