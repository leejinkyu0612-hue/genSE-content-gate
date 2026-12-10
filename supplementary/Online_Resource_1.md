# Online Resource 1 (supplementary material)

Online Resource 1 accompanies "Quality up, recognition down? Enhancement-induced ASR errors and a reference-free transcript-consistency gate for speech enhancement". All values are taken from the run logs and result files of the repository; analyses marked post hoc were added after the main results were known. Table and section numbers refer to the main text unless prefixed with S.

### S1. Implementation details, numerical precision and cost
**Enhancers.** DeepFilterNet3 was run with the deep-filter 0.5.6 Windows executable at its default settings (attenuation limit 100 dB) without the delay-compensation option (-D, --compensate-delay). The Resemble-Enhance denoiser was called as denoise(dwav, sr, 'cpu') and the enhancer as enhance(dwav, sr, 'cpu', nfe=32, solver='midpoint', lambd=0.5, tau=0.5) with the enhancer_stage2 weights from the ResembleAI/resemble-enhance repository on Hugging Face; these are the defaults of this function and may differ from those of other front ends of the package. VoiceFixer was called with restore, mode 0, on CPU. The Resemble-Enhance and VoiceFixer outputs (44.1 kHz) were resampled to 16 kHz with torchaudio.functional.resample (default windowed-sinc interpolation), and all outputs were trimmed or zero-padded to the input length.

**DNSMOS.** Scores follow dnsmos_local.py of the DNS Challenge: 9.01 s windows with 1 s hop, repetition of clips shorter than one window, non-personalized polynomial calibration of each window's prediction, and averaging of the calibrated window scores.

**Recognizers and precision.** All judge and gate transcripts used in the analyses were produced with float16 inference on an NVIDIA GeForce RTX 3070 GPU (8 GB) instead of the planned int8 CPU inference. Of 98 clips transcribed in both configurations, 77.6% of judge transcripts were identical after normalization (mean token difference 2.2%); only 3 of them were enhanced outputs, and none changed its flag.

**Cost.** The median real-time factor (RTF) of the recognizers on the GPU was 0.055 for large-v3-turbo and small and 0.026 for base; in a CPU int8 pilot with 8 threads, large-v3-turbo ran at about 0.8–1.0 times real time. On the shared CPU workstation, measured while other jobs were running, the median RTF was 0.58 for the Resemble-Enhance denoiser, 2.66 for VoiceFixer and 5.81 for the Resemble-Enhance enhancer, and DeepFilterNet3 processed the 240 inputs in 22.5 min.

### S2. Planned McNemar tests and GEE
**McNemar.** For the four paired comparisons of Section 5.2 (Resemble-Enhance enhancer vs. denoiser, Resemble-Enhance enhancer vs. DeepFilterNet3, VoiceFixer vs. Resemble-Enhance denoiser, VoiceFixer vs. DeepFilterNet3), the discordant pairs were 133 vs 0, 97 vs 1, 77 vs 2 and 47 vs 9; all exact p < 10⁻⁶ without correction for clustering. Because the tests treat the 240 inputs as independent, they are anticonservative, and the cluster-bootstrap paired differences of the main text are the primary inference.

**GEE.** With DeepFilterNet3 as reference and adjustment for condition and language, the odds of a flag were 24.3 times higher for the Resemble-Enhance enhancer (95% CI 13.4–44.3), 3.5 times higher for VoiceFixer (2.1–5.9) and 0.10 times as high for the Resemble-Enhance denoiser (0.04–0.28). Relative to clean inputs, the odds were 15.1 times higher for band-limited, 133.1 times higher for noisy and 420.0 times higher for reverberant inputs. Korean inputs did not differ clearly from English inputs (OR 0.52, 95% CI 0.25–1.10), although the different token units limit this comparison. Because the Resemble-Enhance enhancer was flagged for every reverberant input, estimates involving the reverberant condition may be unstable; the reverberant OR indicates only that this condition carried by far the highest risk. The system ORs compare the four specific systems and are not estimates of an effect of generative modeling in general.

### S3. Error types among flagged outputs (post hoc)
Table S1. Increase from input to output in judge-alignment errors, summed over flagged outputs.

| System | Flagged outputs | Substitutions | Deletions | Insertions |
|---|---:|---:|---:|---:|
| DeepFilterNet3 | 46 | 175 | 42 | 26 |
| RE denoiser | 9 | 18 | 1 | 4 |
| VoiceFixer | 84 | 511 | 84 | 57 |
| RE enhancer | 142 | 1,777 | 462 | 2,034 |

For the Resemble-Enhance enhancer, judge transcripts of flagged outputs were on average 1.30 times as long as those of their inputs. These counts concern flagged outputs only, so insertion-only errors in unflagged outputs are not described here.

### S4. Gate thresholds and calibration stability
Table S2. Fixed gate thresholds over all 960 enhanced outputs (no calibration). Columns as in Table 4A.

| τ | Coverage (%) | Flagged among accepted (%) | Recall of flagged (%) | Precision (%) | Mean ΔOVRL kept |
|---|---:|---:|---:|---:|---:|
| 0.05 | 41.1 | 1.5 | 97.9 | 48.7 | +0.17 |
| 0.10 | 51.6 | 1.8 | 96.8 | 58.5 | +0.23 |
| 0.15 | 60.1 | 3.5 | 92.9 | 68.1 | +0.29 |
| 0.20 | 66.0 | 5.5 | 87.5 | 75.5 | +0.35 |
| 0.30 | 73.5 | 9.3 | 76.5 | 84.6 | +0.44 |

**Repeated splits (post hoc).** Over 200 random half-splits of utterances within each language, the median coverage was 49.3% (2.5th–97.5th percentile 36.0–60.4%), the median flagged share among accepted outputs 2.0% (0.7–3.8%) against 29.0% (26.3–32.7%) without the gate, the median recall 96.6% (93.1–98.8%) and the median retained ΔOVRL +0.22 (+0.14 to +0.29). The calibrated thresholds had medians of 0.056 for English (0.036–0.111) and 0.119 for Korean (0.042–0.160). The coverage of the prespecified split (61.5%) was higher than in 99.0% of the splits (maximum 63.8%), and its English threshold (0.111) higher than in 88.5% of them. These ranges describe variability across partitions of the same 60 utterances, with the same babble source pool and room simulation, and are not confidence intervals or external validation.

**Cascade over all inputs (exploratory).** Over all 240 inputs, the cascade P4 had a flagged rate of 4.2% with a mean ΔOVRL of +0.51. It kept the input for 13.3% of inputs (32) and otherwise selected the Resemble-Enhance enhancer for 81 inputs, the Resemble-Enhance denoiser for 59, VoiceFixer for 40 and DeepFilterNet3 for 28. Over all inputs, P1 had a flagged rate of 52.1% with a mean ΔOVRL of +1.21, and always using the Resemble-Enhance denoiser gave 3.8% with +0.41. The held-out values used in the main text are in Table 4B.

### S5. Null controls and false rejection (post hoc)
**Planned null control, held-out half.** With the calibrated thresholds (en 0.111, ko 0.144), the gate rejected 0.8% of the planned null-control clips of the held-out half.

**Second null control.** With a 2 ms delay and −3 dB attenuation, the Whisper judge flagged 1.25% of clips (mean IER 0.57%), and the 95th percentile of the gate score was 0.133, against 0.101 for the planned null control (all 240 clips of each control, pooled over languages). Calibrating on the second null control (calibration half) gave thresholds of 0.111 for English and 0.201 for Korean and, on the held-out half, 66.7% coverage, a flagged share of 4.1% among accepted outputs, 90.1% recall and a retained ΔOVRL of +0.37. Calibrating on both null controls gave 0.111 and 0.172, with 63.8% coverage, a flagged share of 3.6%, 91.6% recall and +0.34.

### S6. Absolute DNSMOS OVRL (post hoc)
Table S3. Mean absolute DNSMOS OVRL and share of clips with OVRL > 3.0 (all 240 inputs per signal).

| Signal | Mean OVRL | OVRL > 3.0 (%) |
|---|---:|---:|
| Input | 2.14 | 20.0 |
| Null control | 2.16 | 22.1 |
| DeepFilterNet3 | 2.97 | 55.8 |
| RE denoiser | 2.55 | 42.1 |
| RE enhancer | 3.33 | 97.5 |
| VoiceFixer | 3.21 | 87.1 |

On the held-out half, 21.7% of the inputs exceeded OVRL 3.0; the output-level filter (OVRL > 3.0) accepted 71.5% of the 480 enhanced outputs, of which 28.6% were flagged (base rate 27.3%), whereas the calibrated gate accepted 61.5%, of which 2.7% were flagged. Only the threshold 3.0 was examined; it is not proposed as a standard. For a given input, the highest absolute OVRL and the highest ΔOVRL select the same output, so P1 needs no separate absolute-score variant; P6 differs from P1 only by falling back to the input when no output exceeds 3.0.

### S7. Independent judge (post hoc)
Table S4. Flag rates (IER ≥ 0.10) on the calibration (even-index) half under the two judges (120 inputs per system).

| Signal | Whisper large-v3-turbo (%) | wav2vec 2.0 (%) | wav2vec 2.0 excess over null (pp) |
|---|---:|---:|---:|
| Null control | 0.0 | 23.3 | — |
| RE denoiser | 5.0 | 25.8 | +2.5 |
| DeepFilterNet3 | 22.5 | 38.3 | +15.0 |
| VoiceFixer | 38.3 | 64.2 | +40.8 |
| RE enhancer | 59.2 | 73.3 | +50.0 |

The wav2vec 2.0 recognizers (English: facebook/wav2vec2-large-960h-lv60-self; Korean: kresnik/wav2vec2-large-xlsr-korean) had input error rates of 29.4% (English) and 35.3% (Korean), against 6.4% for the Whisper judge. Agreement between the judges on enhanced outputs was κ = 0.45. The small-model gate score discriminated wav2vec 2.0 flags with an AUROC of 0.880 (0.940 for Whisper flags of the same clips). With τ calibrated on the null control of the same half (in-sample calibration, independent labels), the gate accepted 52.5% of the 480 enhanced outputs, the wav2vec-flagged share fell from 50.4% to 23.4% among accepted outputs, and 75.6% of wav2vec-flagged outputs were rejected. The held-out half was not transcribed with wav2vec 2.0.

### S8. Repeated generation (post hoc)
The Resemble-Enhance enhancer was run again with seed 1 on 24 inputs from the noisy and band-limited conditions. Both runs were flagged for 70.8% of these inputs, the two runs agreed on 91.7% of flags, and the mean IER was 26.5% and 26.0%. Their judge transcripts differed by 41.3% of tokens on average. The reverberant condition and other settings were not rerun.

### S9. Analysis plan, repository history and post hoc analyses
**Repository history.** The analysis plan (plan/pre_specified_analysis_plan.md) was committed to the private repository as commit 8fa656f at 2026-12-09 11:09:39 KST; according to the run log, the main runs started at 11:10. The main results were committed as 6a086ef and the internal review-stage analyses as 93db32e; the last-stage analyses are stored in r3_analyses.json. The pilot timing measurement (4 clips, 10 threads) was made before the commit and is described in the plan. The commit timestamps document the order of work but do not by themselves prove immutability; the repository history and result-file records are preserved.

**Deviations.** Recognizers ran in float16 on a GPU instead of int8 on a CPU (S1). The IER denominator was restated as |M(x)| instead of the planned max(1, |M(x)|); the two definitions coincide on these data because every input had at least 8 recognized reference tokens (Section 3.2).

**Post hoc analyses.** Pipeline checks and ESTOI; paired cluster-bootstrap differences; exact intervals; error-type counts; stratified and adjusted ΔOVRL analyses; held-out AUROC; condition-wise AUROC; repeated splits; matched-coverage baselines; rejected unflagged outputs; the cascade P4 and the policies P5 and P6; final-output ER; the absolute OVRL filter; held-out null false rejection; the independent judge and its gate evaluation; the second null control; the repeated generation run; and the RT60 measurement.

**Not performed.** ASR-confidence baselines (confidence values were not stored); other quality predictors (NISQA, UTMOS); per-output recovered-token rates; condition-specific paired intervals; held-out evaluation with the independent judge; sensitivity analyses grouping the 7 translated sentence pairs; and listening tests.
