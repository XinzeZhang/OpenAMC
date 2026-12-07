# MVRG appendix

- [A1. Transfer under simulated perturbation-path fading](#a1-transfer-under-simulated-perturbation-path-fading)
- [A2. Component ablation](#a2-component-ablation)
- [A3. Gaussian scale and kernel width](#a3-gaussian-scale-and-kernel-width)
- [A4. Complexity and generation time](#a4-complexity-and-generation-time)
- [A5. Gradient-budget comparison and HisarMod2019.1 variability](#a5-gradient-budget-comparison-and-hisarmod20191-variability)

## Evaluation protocol

The follow-up used the stored attack sets from the test splits at SNRs 4, 6, …, 18 dB. RML2016.10b contains 8,000 signals with $L=128$ and 100 signals per SNR–class pair. HisarMod2019.1 contains 1,040 signals with $L=1024$ and five signals per pair. Signal IDs, I/Q samples, labels, and SNRs were verified against the test splits. The evaluation used legacy Nature checkpoints, with AWN as the surrogate and MCDformer, AMC-Net, MCLDNN, MsmcNet, and ResNet as targets. All six models classified every selected clean signal correctly. CTDNN with the historical ReLU classifier activation passed the eligibility check for the same signals. These checks establish a common clean-correct set for the transfer comparisons within each dataset.

Transfer attack success rate (ASR) is the percentage of selected signals misclassified by a target after digital perturbation. The SNR groups have equal sizes within each dataset, so pooling their outcomes gives the same ASR as averaging the per-SNR rates. Every comparison within a dataset uses the same ordered signals and model checkpoints.

The follow-up uses a nominal perturbation-to-signal ratio (PSR) of −10 dB. For the signals $\mathcal{D}_s$ at SNR $s$, the implemented radius is $\epsilon_s=\sqrt{10^{-1}\operatorname{mean}_{x\in\mathcal{D}_s}\lVert x\rVert_2^2}$ and the step size is $\alpha_s=\epsilon_s/T$. Section 2.1 states a radius based on individual signal energy. The archived full-method radii agree with the shared per-SNR convention. At the manuscript smoothing setting, the largest individual PSRs in the follow-up were −9.57 dB on RML2016.10b and −8.37 dB on HisarMod2019.1. The shared per-SNR radius gives each matched method the same absolute perturbation allowance for a given signal.

The default configuration uses $T=30$ iterations, momentum decay $\mu=1$, zero initial perturbation, and $N=20$ neighbors when neighborhood variance tuning (NVT) is enabled. Within each SNR group, the maximum batch size is 256 and the random generators are initialized to $2022+\mathrm{SNR}$ for each condition. Random-width temporal gradient smoothing (TGS) samples one width uniformly from $\{3,5,\ldots,63\}$ at each neighbor evaluation and uses it for both I/Q channels and all signals in the batch. Convolution zero-pads each channel at the ends of the full temporal axis. These settings define the matched ablation and sensitivity comparisons below.

## A1. Transfer under simulated perturbation-path fading

We apply the fading-invariant framework of Zhang et al. (FIM) to each receiver-side method in Table A10 at SNR 10 dB. The receiver perturbations use the same AWN surrogate, five target checkpoints, 30 attack iterations, and nominal PSR −10 dB as the digital-input comparison. For each method, the Neural Inverse Model (NIM) was fitted for 20 epochs on perturbations from 200 RML2016.10b signals and 52 HisarMod2019.1 signals using 200 simulated channels. Calibration was balanced by class. The remaining 800 RML2016.10b and 78 HisarMod2019.1 signals were held out from fitting. Each dataset uses the same split across methods. [Zhang et al., ICASSP 2025](https://doi.org/10.1109/ICASSP49660.2025.10890846)

For evaluation, the same 30 held-out channel realizations per dataset apply path loss, shadowing, and Rayleigh fading to each perturbation before addition to the stored I/Q signal. The faded control sends the receiver-side perturbation through the channel and FIM first applies the fitted NIM. Both channel conditions use the same transmit norm for nonzero perturbations, calibrated from 200 independent pilot draws. The nominal path-loss settings were $K=1$, $d=10$, and $\gamma=2.7$, with up to 10% variation on 29 channel draws. The shadowing scale was 1 dB and the Rayleigh scale was 1. ASR is the fraction of held-out signal–channel pairs misclassified by each target. The receiver-only column in Table A2 evaluates the same signals directly.

Table A1. Transfer ASR (%) with FIM at SNR 10 dB, averaged over 30 held-out channel realizations. Mean gives each of the five target classifiers equal weight. Bold marks the highest result within each dataset.

| Dataset | Method | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RML2016.10b | MVRG | 48.37 | **58.47** | **84.05** | **76.97** | **85.17** | **70.61** |
| RML2016.10b | FEIG | **49.28** | 56.23 | 78.71 | 66.01 | 81.33 | 66.31 |
| RML2016.10b | VT-NI | 41.42 | 51.80 | 77.46 | 70.68 | 81.15 | 64.50 |
| RML2016.10b | FCIAA | 43.15 | 50.24 | 71.69 | 59.86 | 74.79 | 59.95 |
| RML2016.10b | PNGD | 29.22 | 37.69 | 50.83 | 39.88 | 52.29 | 41.98 |
| HisarMod2019.1 | MVRG | **35.68** | **52.95** | **67.01** | **59.23** | 37.65 | **50.50** |
| HisarMod2019.1 | FEIG | 28.12 | 51.58 | 65.81 | 52.86 | **38.50** | 47.38 |
| HisarMod2019.1 | VT-NI | 25.26 | 45.17 | 59.02 | 52.31 | 32.26 | 42.80 |
| HisarMod2019.1 | FCIAA | 30.17 | 45.85 | 62.78 | 48.55 | 29.19 | 43.31 |
| HisarMod2019.1 | PNGD | 30.34 | 45.56 | 62.48 | 48.46 | 32.48 | 43.86 |

Under FIM, FEIG had the highest mean ASR among the baselines on both datasets. On RML2016.10b, MVRG reached 70.61% mean ASR under FIM, 4.29 pp above FEIG (66.31%). It led on four of five targets and 22 of 30 channels (0 ties, 8 losses). The paired 95% interval was +1.95 to +6.47 pp. On HisarMod2019.1, MVRG reached 50.50% mean ASR under FIM, 3.13 pp above FEIG (47.38%). It led on four of five targets and 26 of 30 channels (one tie, three losses). The paired 95% interval was −0.41 to +6.73 pp. The paired bootstrap resampled held-out signals within each modulation class and the 29 jittered channel draws, with the nominal channel held fixed. The resampling kept the methods and targets paired. MVRG also exceeded VT-NI on all 30 channels on both datasets, with mean gains of 6.10 and 7.70 pp, respectively.

Table A2. Mean transfer ASR (%) across five targets for the receiver-only, faded control, and FIM conditions. Received PSR is the mean across channel realizations of the ratio in dB of summed received perturbation energy to summed stored signal energy.

| Dataset | Method | Receiver only | Faded control | FIM | Faded PSR (dB) | FIM PSR (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RML2016.10b | MVRG | 77.08 | 70.49 | 70.61 | −9.61 | −9.61 |
| RML2016.10b | FEIG | 70.03 | 66.07 | 66.31 | −9.61 | −9.61 |
| RML2016.10b | VT-NI | 71.45 | 63.80 | 64.50 | −9.62 | −9.62 |
| RML2016.10b | FCIAA | 64.85 | 59.81 | 59.95 | −9.62 | −9.61 |
| RML2016.10b | PNGD | 44.70 | 41.56 | 41.98 | −9.87 | −9.87 |
| HisarMod2019.1 | MVRG | 53.33 | 50.16 | 50.50 | −9.66 | −9.66 |
| HisarMod2019.1 | FEIG | 49.74 | 47.32 | 47.38 | −9.65 | −9.65 |
| HisarMod2019.1 | VT-NI | 45.64 | 42.09 | 42.80 | −9.67 | −9.66 |
| HisarMod2019.1 | FCIAA | 44.87 | 42.97 | 43.31 | −9.71 | −9.71 |
| HisarMod2019.1 | PNGD | 47.95 | 43.61 | 43.86 | −9.71 | −9.71 |

Mean received PSRs with FIM ranged from −9.87 to −9.61 dB across both datasets. On HisarMod2019.1, FCIAA and PNGD each yielded one zero receiver perturbation, which remained zero in both channel conditions. Adding the NIM changed the MVRG mean ASR by +0.12 pp on RML2016.10b and +0.34 pp on HisarMod2019.1 relative to the faded control. MVRG retained the highest mean ASR with both the faded control and FIM.

Table A3. Paired differences in mean transfer ASR with FIM, computed as MVRG minus each baseline. Wins, ties, and losses compare five-target mean ASR within each of the 30 simulated channels. The paired intervals use 5,000 bootstrap resamples.

| Dataset | Baseline | MVRG mean gap (pp) | Paired 95% interval (pp) | Channel wins/ties/losses |
| --- | --- | ---: | ---: | ---: |
| RML2016.10b | FEIG | +4.29 | +1.95 to +6.47 | 22/0/8 |
| RML2016.10b | VT-NI | +6.10 | +5.05 to +7.17 | 30/0/0 |
| RML2016.10b | FCIAA | +10.66 | +8.59 to +12.59 | 30/0/0 |
| RML2016.10b | PNGD | +28.62 | +26.03 to +31.07 | 30/0/0 |
| HisarMod2019.1 | FEIG | +3.13 | −0.41 to +6.73 | 26/1/3 |
| HisarMod2019.1 | VT-NI | +7.70 | +5.63 to +9.88 | 30/0/0 |
| HisarMod2019.1 | FCIAA | +7.20 | +3.58 to +10.74 | 30/0/0 |
| HisarMod2019.1 | PNGD | +6.64 | +3.12 to +10.27 | 30/0/0 |

## A2. Component ablation

Table A4 reproduces the six submitted rows of Table 4. NLG denotes Nesterov look-ahead gradients. The archived full-method summaries reproduce all five reported ASRs. The historical generation settings remain unverified. The matched comparisons in Table A5 use a single follow-up revision.

Table A4. Submitted transfer ASR (%) on RML2016.10b with AWN as the surrogate at nominal PSR −10 dB. Bold marks the highest ASR for each target.

| Enabled components | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet |
| --- | ---: | ---: | ---: | ---: | ---: |
| None of the three | 47.12 | 57.06 | 77.12 | 64.26 | 80.70 |
| NVT | 37.25 | 44.30 | 70.16 | 77.72 | 74.22 |
| NVT+TGS | 50.34 | 61.18 | 79.55 | 68.54 | 82.94 |
| NLG | 44.18 | 60.22 | 83.43 | 78.49 | 87.00 |
| NLG+NVT | 40.48 | 55.48 | 78.22 | 75.98 | 84.67 |
| NLG+NVT+TGS | **53.81** | **67.07** | **88.74** | **84.85** | **89.80** |

With NLG and NVT enabled, adding TGS increased the submitted ASR by 5.13–13.33 percentage points across the five targets. The full configuration achieved the highest submitted ASR on every target.

The follow-up holds TGS at $\sigma=2$ with random Gaussian widths and tests NVT with NLG disabled and enabled. With NVT enabled, TGS smooths the sampled neighborhood gradients. With NVT disabled, TGS smooths a single gradient at the current iterate or its look-ahead input, with zero neighborhood offset. All conditions use the same momentum accumulation and projection. The resulting contrasts identify the contribution of NVT within each look-ahead setting.

Table A5(a). Follow-up transfer ASR (%) on the same RML2016.10b attack set, with AWN as the surrogate and TGS enabled.

| Enabled components | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet |
| --- | ---: | ---: | ---: | ---: | ---: |
| TGS | 52.33 | 64.31 | 81.83 | 73.45 | 84.50 |
| NVT+TGS | 50.53 | 61.16 | 79.81 | 68.61 | 83.20 |
| NLG+TGS | 49.41 | 63.23 | 86.56 | 82.99 | 88.23 |
| NLG+NVT+TGS | 54.43 | 66.49 | 89.01 | 85.01 | 90.30 |

Table A5(b). Change in ASR when NVT is enabled (percentage points, pp), calculated from paired success counts within each NLG setting.

| NLG setting | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disabled | −1.80 | −3.15 | −2.01 | −4.84 | −1.30 |
| Enabled | +5.01 | +3.26 | +2.45 | +2.03 | +2.08 |

With both NLG and TGS enabled, adding NVT increased ASR by 2.03–5.01 pp across all five targets. This result supports retaining NVT in the full MVRG configuration.

## A3. Gaussian scale and kernel width

The Gaussian scale $\sigma$ determines the rate of decay and the width $K$ sets the truncation radius. Table A6 quantifies truncation as the percentage of the normalized width-63 kernel mass outside the central support, $100\sum_{\lvert r\rvert>(K-1)/2}G_{63,\sigma}[r]$, using Eq. (4). At the manuscript scale $\sigma=2$, 24 of the 31 candidate supports have width at least 17 and contain more than 99.998% of the width-63 Gaussian mass. At $\sigma=4$, width 17 excludes 3.31% of that mass. These values motivate the comparison between short and wide fixed supports across scales.

Table A6. Gaussian mass outside selected central supports and the smallest candidate width that contains at least 99.9% of the width-63 mass.

| Scale $\sigma$ (samples) | Outside $K=5$ (%) | Outside $K=9$ (%) | Outside $K=17$ (%) | Minimum $K$ for ≥99.9% |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9134 | 0.000299 | <0.000001 | 7 |
| 2 (manuscript) | 20.6493 | 2.2984 | 0.001758 | 15 |
| 4 | 53.0898 | 25.9344 | 3.3126 | 27 |

A common fixed Gaussian operator $G$ commutes with neighborhood averaging under the same padding rule, $G(N^{-1}\sum_i q_t^i)=N^{-1}\sum_iGq_t^i$. The experiments smooth each neighbor gradient before averaging and compare fixed widths 5 and 63 with random odd widths 3 through 63 at the prespecified scales $\sigma=1,2,4$. NLG and NVT are active in all conditions. The no-TGS control uses the same update with the convolution omitted. This arrangement tests width selection and the contribution of TGS against matched controls. The mean columns in the contrast panels average the five target differences. A value of 0.00 for a target indicates an exact tie in successful attacks.

Table A7(a). Transfer ASR (%) on RML2016.10b (8,000 signals, $L=128$).

| Scale $\sigma$ | Width policy | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Fixed width 5 | 53.10 | 67.11 | 88.99 | 84.78 | 90.13 |
| 1 | Fixed width 63 | 53.23 | 67.10 | 89.09 | 84.13 | 90.11 |
| 1 | Random widths | 53.35 | 67.10 | 88.83 | 84.68 | 90.10 |
| 2 | Fixed width 5 | 53.36 | 66.61 | 88.96 | 84.68 | 89.78 |
| 2 | Fixed width 63 | 54.14 | 66.74 | 88.91 | 85.01 | 90.05 |
| 2 | Random widths | 54.43 | 66.49 | 89.01 | 85.01 | 90.30 |
| 4 | Fixed width 5 | 53.56 | 66.54 | 88.94 | 84.45 | 89.90 |
| 4 | Fixed width 63 | 54.36 | 67.04 | 89.41 | 84.95 | 89.95 |
| 4 | Random widths | 54.65 | 67.13 | 89.35 | 85.36 | 89.95 |
| — | No TGS | 52.59 | 66.94 | 89.43 | 83.69 | 90.30 |

Table A7(b). Random-width ASR minus the ASR of the indicated reference (pp) on RML2016.10b.

| Scale $\sigma$ | Reference | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet | Mean |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Fixed width 5 | +0.25 | −0.01 | −0.16 | −0.10 | −0.03 | −0.01 |
| 1 | Fixed width 63 | +0.13 | 0.00 | −0.26 | +0.55 | −0.01 | +0.08 |
| 2 | Fixed width 5 | +1.06 | −0.13 | +0.05 | +0.34 | +0.53 | +0.37 |
| 2 | Fixed width 63 | +0.29 | −0.25 | +0.10 | 0.00 | +0.25 | +0.08 |
| 4 | Fixed width 5 | +1.09 | +0.59 | +0.41 | +0.91 | +0.05 | +0.61 |
| 4 | Fixed width 63 | +0.29 | +0.09 | −0.06 | +0.41 | 0.00 | +0.15 |
| 2 | No TGS | +1.84 | −0.45 | −0.41 | +1.33 | 0.00 | +0.46 |

At the manuscript scale on RML2016.10b, the Table 4 dataset, random widths increased mean ASR by 0.37 pp over width 5 and 0.08 pp over width 63. MCDformer recorded the largest gains against both fixed widths at this scale. The mean contrast with width 63 stayed positive at all three tested scales on this dataset.

Table A8(a). Transfer ASR (%) on HisarMod2019.1 (1,040 signals, $L=1024$).

| Scale $\sigma$ | Width policy | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Fixed width 5 | 35.19 | 58.75 | 73.08 | 63.56 | 42.88 |
| 1 | Fixed width 63 | 34.62 | 58.46 | 72.50 | 63.56 | 42.60 |
| 1 | Random widths | 36.06 | 58.27 | 71.63 | 62.40 | 42.50 |
| 2 | Fixed width 5 | 34.71 | 57.69 | 72.31 | 62.79 | 42.79 |
| 2 | Fixed width 63 | 34.42 | 58.46 | 71.73 | 61.83 | 42.21 |
| 2 | Random widths | 35.29 | 57.60 | 70.77 | 61.83 | 43.08 |
| 4 | Fixed width 5 | 34.71 | 57.31 | 71.06 | 61.06 | 42.40 |
| 4 | Fixed width 63 | 33.56 | 55.67 | 68.27 | 59.52 | 41.83 |
| 4 | Random widths | 34.90 | 55.58 | 69.62 | 60.87 | 42.60 |
| — | No TGS | 32.50 | 58.56 | 69.13 | 64.04 | 42.02 |

Table A8(b). Random-width ASR minus the ASR of the indicated reference (pp) on HisarMod2019.1.

| Scale $\sigma$ | Reference | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet | Mean |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Fixed width 5 | +0.87 | −0.48 | −1.44 | −1.15 | −0.38 | −0.52 |
| 1 | Fixed width 63 | +1.44 | −0.19 | −0.87 | −1.15 | −0.10 | −0.17 |
| 2 | Fixed width 5 | +0.58 | −0.10 | −1.54 | −0.96 | +0.29 | −0.35 |
| 2 | Fixed width 63 | +0.87 | −0.87 | −0.96 | 0.00 | +0.87 | −0.02 |
| 4 | Fixed width 5 | +0.19 | −1.73 | −1.44 | −0.19 | +0.19 | −0.60 |
| 4 | Fixed width 63 | +1.35 | −0.10 | +1.35 | +1.35 | +0.77 | +0.94 |
| 2 | No TGS | +2.79 | −0.96 | +1.63 | −2.21 | +1.06 | +0.46 |

At $\sigma=2$, mean ASR with random widths was within 0.1 pp of fixed width 63 on both datasets. At $\sigma=4$, random widths increased mean ASR over width 63 by 0.15 pp on RML2016.10b and 0.94 pp on HisarMod2019.1. MCDformer achieved higher ASR with random widths than with either fixed width at every tested scale on both datasets. ResNet showed the same advantage on both datasets at the manuscript scale.

Against the no-TGS controls, adding random-width TGS at $\sigma=2$ raised mean ASR by 0.46 pp on each dataset. MCDformer showed the largest gain on both datasets, with increases of 1.84 pp on RML2016.10b and 2.79 pp on HisarMod2019.1. This paired comparison supports the use of TGS at the manuscript setting.

## A4. Complexity and generation time

**MVRG.** Substituting $v_t$ into $d_t=q_t^0+v_t$ in Eq. (5) cancels the base gradient $q_t^0$ and leaves the mean of the $N$ smoothed neighborhood gradients. Evaluating this simplified update requires $TN$ input gradients per signal. Let $C_g(L)$ be the cost of one surrogate forward pass and input-gradient evaluation for a signal of length $L$. Direct convolution over the two I/Q channels costs $O(LK_{\max})$ per neighborhood gradient for maximum kernel width $K_{\max}$. With momentum accumulation and projection linear in $L$, the analytical cost per signal is

$$
O\!\left(TN\left[C_g(L)+LK_{\max}\right]\right).
$$

**FEIG.** The method obtains frequency-domain augmentations at each interpolation point using inverse fast Fourier transforms and evaluates an input gradient at each augmented point. With $M$ points per iteration, the per-signal arithmetic cost is $O(TM[C_g(L)+L\log L])$. The follow-up uses $M=20$. [Meng et al., IEEE TIFS, 2025](https://ieeexplore.ieee.org/document/10937210/)

**FCIAA.** The evaluated implementation estimates a cutoff from an initial Fourier analysis and filters one input gradient per iteration. With fixed filter order 15, the per-signal arithmetic cost is $O(L\log L+T[C_g(L)+L])$. The native spectral estimation and filtering run on the CPU. [Chen et al., IEEE Communications Letters, 2024](https://doi.org/10.1109/LCOMM.2024.3482552)

**PNGD.** Its diagonal Fisher approximation uses one predictive-score derivative in addition to one attack-loss derivative per iteration. The corresponding per-signal cost is $O(T[2C_g(L)+L])$. [Nasr et al., IEEE Internet of Things Journal, 2024](https://doi.org/10.1109/JIOT.2024.3439440)

**VT-NI.** Each iteration computes one base gradient and $N=20$ neighborhood gradients. Its per-signal arithmetic cost is $O(T[(N+1)C_g(L)+NL])$. It provides a neighborhood-based control at the same executed gradient count as the evaluated MVRG implementation. [Wang and He, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Enhancing_the_Transferability_of_Adversarial_Attacks_Through_Variance_Tuning_CVPR_2021_paper.pdf)

Table A9(a). Analytical input-derivative counts per signal at 30 iterations. The MVRG row follows the simplified Eq. (5).

| Method | Derivatives per iteration | Derivatives per signal |
| --- | ---: | ---: |
| MVRG, Eq. (5) | 20 | 600 |
| FEIG, 20 points | 20 | 600 |
| FCIAA | 1 | 30 |
| PNGD, including Fisher derivative | 2 | 60 |
| VT-NI, 20 neighbors | 21 | 630 |

The FEIG comparison matches the 600-gradient analytical count of simplified Eq. (5). Algorithm 1 as written explicitly evaluates the base gradient. The timed MVRG implementation also evaluates it because the current base gradient is combined with the previous iteration's correction. This yields 630 executed gradients, matching VT-NI. FCIAA and PNGD provide comparisons with smaller per-iteration derivative budgets.

**Measured generation time.** The evaluated MVRG and NI implementations each used 30 iterations under PyTorch 2.7.1 with CUDA 12.8. For each dataset, both ran on the same NVIDIA GeForce RTX 5060 Ti and the same SNR 10 dB batch. Two warm-up calls preceded five synchronized measurements per method. Timing starts from inputs already on the GPU and includes the native attack call through the final application of the perturbation bound. This common interval isolates generation time from data loading and target scoring.

Table A9(b). Synchronized generation time in seconds for the evaluated MVRG and NI implementations. The time ratio is the MVRG median divided by the NI median.

| Dataset | $L$ | Batch size | MVRG median (range) | NI median (range) | Median ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| RML2016.10b | 128 | 256 | 1.2167 (1.1933–1.2291) | 0.0600 (0.0595–0.0600) | 20.3× |
| HisarMod2019.1 | 1,024 | 130 | 6.4063 (6.4041–6.4068) | 0.3061 (0.3059–0.3063) | 20.9× |

For the expanded benchmark, all five implementations ran on the same physical RTX 5060 Ti within each dataset. We timed the native generation call on the same GPU-resident SNR 10 dB batch with 256 RML2016.10b signals or 130 HisarMod2019.1 signals. Two warm-up calls preceded five synchronized measurements per method. FCIAA's internal device–host copies and CPU filters are included. PNGD used vectorized Fisher derivatives in the instrumented passes. The resulting times measure the cost of generating bounded perturbations on the same batch.

Table A9(c). Synchronized generation time in seconds at 30 iterations. Relative time divides each median by the MVRG median on that dataset.

| Dataset | Method | Median (range), s | Relative time |
| --- | --- | ---: | ---: |
| RML2016.10b | MVRG | 1.2136 (1.2037–1.2185) | 1.000× |
| RML2016.10b | FEIG | 1.5270 (1.5255–1.5399) | 1.258× |
| RML2016.10b | FCIAA | 1.0798 (1.0749–1.0823) | 0.890× |
| RML2016.10b | PNGD | 0.1840 (0.1833–0.1866) | 0.152× |
| RML2016.10b | VT-NI | 1.1582 (1.1531–1.1715) | 0.954× |
| HisarMod2019.1 | MVRG | 6.3842 (6.3833–6.3867) | 1.000× |
| HisarMod2019.1 | FEIG | 7.3670 (7.3617–7.3741) | 1.154× |
| HisarMod2019.1 | FCIAA | 0.9468 (0.9401–0.9485) | 0.148× |
| HisarMod2019.1 | PNGD | 0.6523 (0.6521–0.6524) | 0.102× |
| HisarMod2019.1 | VT-NI | 6.3790 (6.3728–6.3800) | 0.999× |

FCIAA and PNGD had shorter generation times with fewer derivatives per iteration. At 630 executed derivatives per signal, MVRG and VT-NI had similar generation times on HisarMod2019.1 (6.384 vs. 6.379 s). Against FEIG, MVRG improved mean transfer ASR and cut the median generation time by 20.5% on RML2016.10b and 13.3% on HisarMod2019.1.

## A5. Gradient-budget comparison and HisarMod2019.1 variability

The archived FEIG runs for Table 2 used 10 outer iterations. The historical MVRG settings remain unverified. The follow-up supplies a separate 30-iteration comparison. MVRG and FEIG share the 600-gradient analytical count under simplified Eq. (5). In execution, MVRG, FEIG, and VT-NI use 630, 600, and 630 gradients per signal, respectively (A4).

Table A10 combines both datasets under one protocol. All methods used 30 outer iterations, AWN as the surrogate, the same five targets, and the same ordered signals and per-SNR radius at nominal PSR −10 dB within each dataset. MVRG, FEIG, and VT-NI used 20 neighborhood or interpolation points per iteration. VT-NI used a neighborhood scale of $1.5\epsilon_s$, where $\epsilon_s$ is the shared bound on the generated perturbation. Fresh HisarMod2019.1 runs of MVRG and FEIG reproduced every previous target prediction.

Table A10. Transfer ASR (%) in the matched 30-iteration AWN comparison. Mean is the average over five targets. Bold marks the highest ASR within each dataset.

| Dataset | Method | MCDformer | AMC-Net | MCLDNN | MsmcNet | ResNet | Mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RML2016.10b | MVRG | **54.43** | **66.49** | **89.01** | **85.01** | **90.30** | **77.05** |
| RML2016.10b | FEIG | 50.66 | 63.20 | 82.01 | 69.90 | 84.35 | 70.03 |
| RML2016.10b | FCIAA | 44.81 | 56.53 | 75.36 | 63.73 | 79.29 | 63.94 |
| RML2016.10b | PNGD | 39.80 | 50.23 | 67.23 | 56.01 | 70.64 | 56.78 |
| RML2016.10b | VT-NI | 45.36 | 61.09 | 82.49 | 75.43 | 87.01 | 70.28 |
| HisarMod2019.1 | MVRG | **35.29** | **57.60** | **70.77** | **61.83** | **43.08** | **53.71** |
| HisarMod2019.1 | FEIG | 30.87 | 50.10 | 64.71 | 54.23 | 37.88 | 47.56 |
| HisarMod2019.1 | FCIAA | 28.75 | 47.79 | 60.10 | 51.15 | 31.44 | 43.85 |
| HisarMod2019.1 | PNGD | 29.13 | 48.56 | 60.00 | 50.38 | 32.40 | 44.10 |
| HisarMod2019.1 | VT-NI | 27.21 | 45.38 | 60.29 | 52.69 | 39.23 | 44.96 |

MVRG achieved the highest ASR for all five targets on both datasets. At the same executed gradient count as VT-NI, MVRG increased mean ASR by 6.77 pp on RML2016.10b and 8.75 pp on HisarMod2019.1.

On the fresh HisarMod2019.1 comparison, the mean gain over FEIG was +6.15 pp with a 95% paired bootstrap interval of +4.63 to +7.63 pp at seed 2022. We resampled 20,000 times within the 208 SNR–class cells, keeping all five outcomes paired per signal. The previous three-seed sweep on these same 1,040 signals gave gains of +5.46 to +6.15 pp.
