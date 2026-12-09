Table 2. Content alteration and quality change per system (all 240 inputs; 95% cluster-bootstrap CIs in brackets).

| System | Type | Altered, IER ≥ 0.10 (%) | Mean IER (%) | ER input → output (%) | ΔOVRL | ΔSIG | ΔBAK | ΔESTOI |
|-|-|-|-|-|-|-|-|-|
| Null control | - | 0.4 [0.0, 1.2] | 0.4 [0.2, 0.5] | 6.4 → 6.3 | +0.01 [-0.01, +0.03] | -0.00 | +0.02 | -0.006 |
| DeepFilterNet3 | Discriminative | 19.2 [14.2, 24.2] | 6.0 [4.3, 8.3] | 6.4 → 11.6 | +0.82 [+0.78, +0.87] | +0.56 | +1.54 | -0.360 |
| RE denoiser | Discriminative | 3.8 [1.2, 6.7] | 1.4 [1.0, 1.9] | 6.4 → 7.2 | +0.41 [+0.37, +0.45] | +0.33 | +0.65 | +0.026 |
| RE enhancer | Generative | 59.2 [55.4, 63.3] | 34.3 [32.5, 36.4] | 6.4 → 60.0 | +1.19 [+1.15, +1.23] | +0.88 | +1.71 | -0.122 |
| VoiceFixer | Generative | 35.0 [28.7, 41.2] | 11.0 [9.0, 13.1] | 6.4 → 16.7 | +1.06 [+1.02, +1.11] | +0.78 | +1.66 | -0.015 |

Table 3. Altered rate (%, IER ≥ 0.10) by condition and language.

| System | C0 en | C0 ko | N en | N ko | R en | R ko | B en | B ko |
|-|-|-|-|-|-|-|-|-|
| Null control | 0.0 | 0.0 | 3.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DeepFilterNet3 | 0.0 | 3.3 | 30.0 | 6.7 | 53.3 | 46.7 | 10.0 | 3.3 |
| RE denoiser | 0.0 | 0.0 | 6.7 | 6.7 | 10.0 | 0.0 | 3.3 | 3.3 |
| RE enhancer | 0.0 | 6.7 | 96.7 | 90.0 | 100.0 | 100.0 | 46.7 | 33.3 |
| VoiceFixer | 3.3 | 3.3 | 53.3 | 43.3 | 76.7 | 76.7 | 13.3 | 10.0 |

Table 4. Acceptance policies over the four enhancers.

| Policy | Evaluated on | Coverage (%) | Altered among accepted (%) | Recall of altered (%) | Precision (%) | Mean ΔOVRL kept |
|-|-|-|-|-|-|-|
| P0 accept all | odd-index half | 100.0 | 27.3 | 0.0 | 0.0 | +0.87 |
| P2 ΔOVRL > 0 | odd-index half | 96.9 | 28.2 | 0.0 | 0.0 | +0.88 |
| P3 gate, calibrated τ (en 0.111, ko 0.144) | odd-index half | 61.5 | 2.7 | 93.9 | 66.5 | +0.32 |
| P3 gate, τ = 0.10 | all | 51.6 | 1.8 | 96.8 | 58.5 | +0.23 |
| P3 gate, τ = 0.20 | all | 66.0 | 5.5 | 87.5 | 75.5 | +0.35 |
| P3 gate, τ = 0.30 | all | 73.5 | 9.3 | 76.5 | 84.6 | +0.44 |

P1 (highest OVRL among enhancers per input): altered 52.1% of 240 selected outputs; generative share 89.2%.
