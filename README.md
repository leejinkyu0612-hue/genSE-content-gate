# Enhancement-induced ASR errors and a reference-free transcript-consistency gate

Replication package for the manuscript "Automatic speech recognition errors induced by speech enhancement: A reference-free transcript-consistency gate" (J. Lee).

## Timeline
- `plan/pre_specified_analysis_plan.md` was committed before the main runs (commit 8fa656f, 2026-12-09 11:09 KST).
- `plan/deviations.md` lists every deviation from the plan (ASR hardware/precision change, process restarts) with the time and reason.
- Main runs and results: commit 6a086ef. Review-round (post hoc) analyses: commits 93db32e and later.

## Data
FLEURS dev split, `en_us` and `ko_kr` (CC BY 4.0), from https://huggingface.co/datasets/google/fleurs. Audio is not redistributed. `code/prepare.py` (seed 2026) recreates the degraded inputs; `data/inputs_meta.json` and `data/subset.json` list the utterances, conditions and the 240-input analysis sample.

## Pipeline
1. `code/prepare.py` - degraded inputs (clean, noisy, reverberant, bandwidth-limited) and the null controls (`make_subset_null.py`, `make_null2.py`).
2. `code/enhance_torch.py`, `code/run_dfn3.ps1` - Resemble-Enhance (denoiser, enhancer), VoiceFixer and DeepFilterNet3 outputs (CPU).
3. `code/asr.py` - faster-whisper judge (large-v3-turbo) and gate (small, base) transcripts; `code/asr_w2v.py` - independent wav2vec 2.0 judge.
4. `code/dnsmos.py`, `code/estoi.py` - DNSMOS P.835 and ESTOI.
5. `code/analysis.py`, `code/exploratory.py` - main results (`results/summary.json`, `results/per_clip.csv`, `results/tables.md`).
6. `code/analysis_r1.py`, `code/analysis_r2.py`, `code/analysis_r3.py`, `code/r2_values.py` - post hoc analyses reported in the manuscript (`results/r1_analyses.json`, `results/r2_analyses.json`, `results/r3_analyses.json`).
7. `code/make_tables.py`, `figures/make_figures.py` - tables and Figures 1-4 (`figures/`).

`data/` holds all transcripts (`asr_*.jsonl`), DNSMOS and ESTOI scores, the repeated-seed run and the partial CPU int8 transcripts kept for the precision check. `supplementary/Online_Resource_1.md` is the online resource of the manuscript.
