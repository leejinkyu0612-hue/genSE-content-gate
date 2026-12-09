# Deviations from the pre-specified plan (commit 8fa656f, 2026-12-09 11:09 KST)

1. ASR hardware and precision (decided 2026-12-09 13:15 KST, before any analysis of outcomes).
   - Plan: judge and gate ASR on CPU with int8 weights.
   - Change: judge (large-v3-turbo) and gate (small, base) ASR were run on a local GPU (NVIDIA RTX 3070) with float16 weights. Decoding settings (greedy, temperature 0, no previous-text conditioning, no VAD, forced language) are unchanged.
   - Reason: on the shared workstation the CPU judge ASR ran at about 1.6–2.8 clips per minute because of concurrent jobs and memory paging (about 88 GB committed on 32 GB RAM), which would have required more than 10 hours for the 1,440 judge transcriptions.
   - Handling: the 79 transcripts already produced on CPU int8 were not used in the analysis; all clips were re-transcribed on GPU. The 79 CPU transcripts are kept (cpu_int8_asr_judge_partial.jsonl) and their agreement with the GPU transcripts is reported as a check of precision sensitivity.
   - Enhancement models were not affected: all enhancers ran on CPU as planned.

2. Process restarts (no change to settings).
   - Enhancement jobs were restarted twice (tool session timeout at about 11:43 KST; merging the two Resemble-Enhance enhancer workers into one at 12:42 KST because of memory paging). Scripts skip existing outputs. Because the Resemble-Enhance enhancer is stochastic and the random state depends on processing order, outputs are a single stochastic run per input with process-level seed 0.
