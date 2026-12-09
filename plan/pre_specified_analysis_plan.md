# Pre-specified analysis plan (committed before main runs)

Study: Content alteration by generative speech enhancement on lecture-like degraded speech, and a reference-free transcript-consistency gate.
Date: 2026-12-09. Author: Jinkyu Lee. Status: fixed before the main enhancement/ASR runs. Pilot runs on 4 clips (en000_C0, en000_N, ko000_N, ko000_R) were done before this commit to measure CPU run time and to check that the pipeline produces transcripts; the 8 pilot transcripts of two systems were seen. The sample-size decision below follows from the measured run times (Resemble-Enhance enhancer about 3.3x real time; large-v3-turbo int8 about 0.8-1.0x real time on 8 threads).

## Research questions
- RQ1. Under lecture-like degradations, do generative enhancers introduce more transcription errors relative to their own input than discriminative/signal-level enhancers? (English and Korean)
- RQ2. Is the change in non-intrusive quality (DNSMOS P.835 OVRL) associated with content alteration, and how many content-altered outputs would a quality-score acceptance rule pass?
- RQ3. How well does a reference-free transcript-consistency gate detect content-altered outputs, and what coverage/risk does it give compared with quality-based acceptance rules?

## Data
- FLEURS dev split, en_us and ko_kr (CC BY 4.0). Utterances 5–15 s, one recording per sentence ID, 100 per language drawn and degraded with seed 2026 (prepare.py). Babble sources are disjoint sentence IDs of the same language.
- Analysis sample (fixed by CPU budget): the first 30 utterance IDs per language in the seeded random order (en000–en029, ko000–ko029) × 4 conditions = 240 inputs, used for every system so that all comparisons are fully paired. The remaining prepared inputs are not analysed.
- Conditions: C0 clean; N pink noise (2/3 power) + 4-talker babble (1/3) at 5 dB SNR; R image-method classroom 9×7×3 m, RT60 0.8 s, 3 m source–mic distance + pink noise 20 dB SNR; B 4 kHz 8th-order Butterworth low-pass + pink noise 15 dB SNR. Peak-normalised to 0.5.

## Systems
- Discriminative / signal-level: DeepFilterNet3 (deep-filter 0.5.6 binary, default settings); Resemble-Enhance denoiser module.
- Generative: Resemble-Enhance enhancer (library defaults nfe=32, midpoint solver, lambd=0.5, tau=0.5); VoiceFixer (mode 0).
- Null control: input with 1 ms delay and −1 dB gain (content-preserving by construction) to estimate ASR variability.
- All outputs are resampled to 16 kHz and trimmed/padded to the input length.

## ASR and text normalisation
- Judge ASR (labels): faster-whisper large-v3-turbo, int8, CPU, greedy, temperature 0, condition_on_previous_text=False, no VAD, language forced.
- Gate ASR: faster-whisper small with the same settings. Sensitivity: faster-whisper base.
- Normalisation: English lowercase, punctuation removed, whitespace collapsed, word tokens. Korean: punctuation and whitespace removed, character tokens.

## Outcomes
- ER: WER (en) / CER (ko) of the judge transcript against the FLEURS normalised reference.
- IER (primary): among reference tokens correctly recognised (aligned as match) in the judge transcript of the input, the fraction that are not matched in the judge transcript of the output.
- Content-altered label (primary): IER ≥ 0.10. Sensitivity: 0.05 and 0.20.
- Quality: DNSMOS P.835 OVRL (primary), SIG, BAK, P.808; ΔOVRL = output − input. ESTOI vs clean original (secondary).

## Gate
- d = edit distance(gate-ASR(output), gate-ASR(input)) / max(1, tokens in gate-ASR(input)). Accept output if d ≤ τ.
- τ calibration (primary): 95th percentile of d for the null control, computed on a calibration half (even utterance index) and evaluated on the other half (odd index), per language. Fixed τ grid {0.05, 0.10, 0.15, 0.20, 0.30} also reported.
- Policies: P0 always accept; P1 choose the output with the highest OVRL among systems; P2 accept if ΔOVRL > 0; P3 gate (fallback = input).

## Analyses (confirmatory)
- RQ1: altered rate and mean IER per system × condition × language with utterance-cluster bootstrap 95% CI (2,000 resamples); McNemar tests for paired generative vs discriminative contrasts on the shared subset; logistic GEE (exchangeable, clustered by utterance): altered ~ system + condition + language.
- RQ2: Spearman ρ between ΔOVRL and IER per system; share of altered outputs with ΔOVRL > 0; altered rate of P1 and P2.
- RQ3: AUROC of d for the altered label (bootstrap CI); precision, recall, coverage and residual altered rate per policy.
- Anything else is labelled exploratory/post hoc.

## Hypotheses (direction)
- H1: generative systems have higher altered rates than discriminative systems, at least in N and B.
- H2: altered outputs frequently show ΔOVRL > 0.
- H3: the gate's AUROC is above 0.5 and P3 has a lower residual altered rate than P1/P2.
These are directional expectations from prior work; null or opposite results will be reported.


