# Experiment guide

The original numeric IDs are stable across experiment runners, saved results and analysis scripts. The 18 experiments below use seeds 71, 74, 77, 101, 104, 107, 131, 134, 137 and 149. The [paper figures](manuscript/figures/paper/README.md) start at 00, so `paper_fig00` is Figure 1. The [diagnostic gallery](manuscript/figures/diagnostics/README.md) has its own numbering from 01 to 28.

## Where to start

| Paper | Data and verification |
|---|---|
| §§3–4 | [Environment](decoy/environment.py), [win register](decoy/win_register.py), [joint training](decoy/multi_training.py), [shared settings](experiments_new/_common.py) |
| §5 and Table 1 | Experiments 01–05, 07, 10 and 18, Studies 02, 04 and 05. Compare 04 and 15 at 250k for unilateral adaptation. |
| §6 | Studies 06–08 and the last-unit replay in [Study 09](results/deep_studies/study_09/README.md) |
| §7 and Table 2 | Experiments 13, 16–18, the [frozen-Trader comparison](results/deep_studies/transfer_500k.csv) and the exact-budget experiment |
| §8 | Experiments 09, 11 and 14 |
| §9 | [Timing checks](results/deep_studies/c_budget_support/c_timing_stats.csv), [lookup rates](results/new_runs/c_budget_100k/c_cells.csv) and [replay estimates](results/deep_studies/study_09/tables/estimates.csv) |

## Experiments

Each numbered link opens the runner. The last column links to the observations used for analysis. Summary JSON files sit next to the CSVs. Time measurements depend on the machine.

| ID | Design | Results |
|---|---|---|
| [01](experiments_new/new_01_frozen_q.py) | Q-learning against scripted Traders, 500k | [CSV](results/new_runs/new_01_frozen_q/new_01_frozen_q_per_seed.csv) |
| [02](experiments_new/new_02_frozen_mc.py) | Sample-average Monte Carlo against scripted Traders, 500k | [CSV](results/new_runs/new_02_frozen_mc/new_02_frozen_mc_per_seed.csv) |
| [03](experiments_new/new_03_main_joint.py) | Joint Q-learning with an adaptive Investigator step size, 500k | [CSV](results/new_runs/new_03_main_joint/new_03_main_joint_per_seed.csv) |
| [04](experiments_new/new_04_fresh_inv_500k.py) | Fresh Q Investigator against the final frozen Traders from 03, 500k | [CSV](results/new_runs/new_04_fresh_inv_500k/new_04_fresh_inv_500k_per_seed.csv) |
| [05](experiments_new/new_05_crossplay_10x10.py) | All 100 pairings of the final policies from 03, 5,000 episodes each | [CSV](results/new_runs/new_05_crossplay_10x10/new_05_crossplay_10x10_pairs.csv) |
| [06](experiments_new/new_06_win_register_off.py) | Joint Q-learning without register advice, using [base Trickster payoffs](manuscript/figures/diagnostics/metrics.md#win-register), 500k | [CSV](results/new_runs/new_06_win_register_off/new_06_win_register_off_per_seed.csv) |
| [07](experiments_new/new_07_fixed_alpha_joint.py) | Fixed-step joint Q-learning, 500k | [CSV](results/new_runs/new_07_fixed_alpha_joint/new_07_fixed_alpha_joint_per_seed.csv) |
| [08](experiments_new/new_08_reward_x_epsilon.py) | Four timeout penalties crossed with two exploration schedules, 100k | [CSV](results/new_runs/new_08_reward_x_epsilon/new_08_reward_x_epsilon_per_seed.csv) |
| [09](experiments_new/new_09_dynamics_ablation.py) | Ornstein–Uhlenbeck, independent draws and static signals, 100k | [CSV](results/new_runs/new_09_dynamics_ablation/new_09_dynamics_ablation_per_seed.csv) |
| [10](experiments_new/new_10_baselines_and_bayes.py) | Four role-blind rules against frozen Traders from 03, including sequential Bayes | [CSV](results/new_runs/new_10_baselines_and_bayes/vs_new_03/new_10_baselines_vs_new_03_per_seed.csv) |
| [11](experiments_new/new_11_mechanics_and_reward_ablations.py) | Seven mechanics and payoff changes relative to the OU condition in 09, 100k | [CSV](results/new_runs/new_11_mechanics_and_reward_ablations/new_11_ablations_per_seed.csv) |
| [12](experiments_new/new_12_behavioral_diagnostics.py) | Focus, register and behavioural diagnostics against 03 using the corrected Trader observation index | [CSV](results/new_runs/new_12_behavioral_diagnostics_fixed/new_12_behavioral_diagnostics_per_seed.csv) |
| [13](experiments_new/new_13_mitigation_fsp_timescale.py) | Two [separate controls](manuscript/figures/diagnostics/metrics.md#learner-crossover) with historical opponents or unequal fixed step sizes, 100k | [CSV](results/new_runs/new_13_mitigation_fsp_timescale/new_13_mitigation_per_seed.csv) |
| [14](experiments_new/new_14_coadapt_vs_bayes.py) | Traders trained against two fixed inference rules, 100k | [CSV](results/new_runs/new_14_coadapt_vs_bayes/new_14_coadapt_vs_bayes_per_seed.csv) |
| [15](experiments_new/new_15_reverse_br_traders.py) | Fresh Fraudster against the other final policies from 03, 250k on a 500k exploration schedule. The original run was stopped early and is exploratory. | [CSV](results/new_runs/new_15_reverse_br_traders/new_15_unilateral_250k_per_seed.csv) |
| [16](experiments_new/new_16_joint_mc_const_alpha.py) | Constant-step Monte Carlo on both sides, 100k | [CSV](results/new_runs/new_16_joint_mc_const_alpha/new_16_joint_mc_per_seed.csv) |
| [17](experiments_new/new_17_mc_vs_q_crossover.py) | Q/MC and MC/Q crossover cells, 100k | [CSV](results/new_runs/new_17_mc_vs_q_crossover/new_17_crossover_per_seed.csv) |
| [18](experiments_new/new_18_final_polish_mc_500k.py) | Matched Q/Q at 100k and a separate MC/Q run at 500k | [CSV](results/new_runs/new_18_final_polish_mc_500k/new_18_final_polish_per_seed.csv) |
| [Budget](experiments_new/c_budget.py) | Repeat the four 100k cells with the exact Investigator budget. Trader keys stay clipped. | [CSV](results/new_runs/c_budget_100k/c_per_seed.csv) |

## Studies

Run these from the repository root as Python modules. Studies 01 and 02 use the saved per-seed results. The other policy analyses need trusted locally trained checkpoints. The Study 09 estimates can also be regenerated directly from the included compressed episodes.

| Study | Analysis |
|---|---|
| 01 · [statistical armor](scripts/analysis/study_01_statistical_armor.py) | Paired contrasts, corrections, equivalence tests and reward-by-exploration analysis |
| 02 · [metagame and crossplay](scripts/analysis/study_02_metagame_and_crossplay.py) | Cross-play, residual matrices and metagame analysis |
| 03 · [qtable geometry and churn](scripts/analysis/study_03_qtable_geometry_and_churn.py) | Legal-action margins, policy changes and register traces |
| 04 · [quantized bayes decomposition](scripts/analysis/study_04_quantized_bayes_decomposition.py) | Model-informed comparisons with continuous and binned evidence |
| 05 · [cross checkpoint red queen](scripts/analysis/study_05_cross_checkpoint_red_queen.py) | Cross-play at six training checkpoints |
| 06 · [timeout forensics and lesions](scripts/analysis/study_06_timeout_forensics_and_lesions.py) | Timeout trajectories, transitions and feature removal |
| 07 · [indist social lesion](scripts/analysis/study_07_indist_social_lesion.py) | Reply resampling and changes in lookup misses |
| 08 · [q calibration audit](scripts/analysis/study_08_q_calibration_audit.py) | Learned action values and realised discounted returns |
| 09 · [estimates](scripts/analysis/study_09_estimates.py) · [frozen replay](scripts/analysis/study_09_frozen_replay.py) | Frozen opponents, final votes and two-unit decisions |

The [cross-play test](tests/test_paper_results.py) enumerates all 3,628,800 assignments of Trader groups to Investigators for the paper's exact comparison. Study 02 separately reports a Monte Carlo permutation estimate based on 10,000 draws. The two calculations have different resolutions.

The [budget analysis](scripts/analysis/c_budget_stats.py) computes the two parts of the detection change within seed and Trader rule. The [timing replay](scripts/analysis/c_budget_timing.py) can draw its early Investigator, late Investigator and Trader group from different runs. In that order, C means clipped and E means exact. The early window starts at three or more remaining units. The estimate in §7.2 compares ECC with CCC.

## Diagnostic plots

Run `python scripts/reproduce.py gallery` to rebuild the [28 graphs](manuscript/figures/diagnostics/README.md) from the included results. The [formula guide](manuscript/figures/diagnostics/metrics.md) explains the quantities, comparisons and statistical tests. Click any graph to open the individual PDF.

| Figures | Plotting code | Inputs |
|---|---|---|
| 01–12 | [Learning and cross-play](scripts/plots/gallery_part1_core_and_metagame.py) | Runs 01–07, 10 and corrected 12, Studies 02 and 04–06 |
| 13–24 | [Ablations, traces and statistics](scripts/plots/gallery_part2_ablations_traces_and_stats.py) | Runs 03–04, 06–09 and 11, Studies 01 and 03, sampled training traces |
| 25–28 | [Learner and response comparisons](scripts/plots/gallery_part3_extensions.py) | Runs 03–04, 09 and 13–18, Studies 06–07 |

The three scripts share [plot styling](scripts/plots/paper_style.py) and the [combined PDF builder](scripts/plots/combine_gallery_pdf.py) places two previews on each of 14 pages. The individual PDFs retain the original plot detail. The Markdown index, captions and formula guide are maintained alongside the diagnostic figures.

Figures 17 and 23 use two compact extracts at 1,000-episode intervals. [Register](results/figure_data/register.csv) keeps the Investigator step size and the leading side’s predicted probability for run 03. [Catch rates](results/figure_data/catch_rates.csv) keeps the training-bin detection rate for runs 01, 03 and 04. The first end-of-episode checks that qualified for advice come from [the run 03 summary](results/new_runs/new_03_main_joint/new_03_summary.json). The [extractor](scripts/plots/gallery_data.py) copies the original decimal strings and checks every seed and interval.

To render new diagnostic plots from a completed training and studies run, execute the following from the repository root. The output stays inside `build/training/manuscript/figures/diagnostics/`. The annotations and captions describe the published runs. Recheck those labels before interpreting plots from a modified experiment.

```bash
(
  cd build/training
  python -m scripts.plots.gallery_data
  python -m scripts.plots.gallery_part1_core_and_metagame
  python -m scripts.plots.gallery_part2_ablations_traces_and_stats
  python -m scripts.plots.gallery_part3_extensions
  python -m scripts.plots.combine_gallery_pdf
)
```

## Full runs

The bundled results support the default checks and plots. Full training is optional. It requires several GB for checkpoints, logs and intermediate tables. Use a Linux environment and keep assertions enabled.

```bash
python scripts/reproduce.py train --workers 4
python scripts/reproduce.py studies --workers 4
```

1. Training starts with 03 and 07 so the scripted baselines can record paired comparisons. The runner then executes 01, 02, 04–06 and 08–18 in order. The budget experiment reuses the clipped cells from 16–18 and trains four exact-budget cells.
2. Training copies the source into `build/training/` once. Repeating the command there through the same root launcher reuses the saved code and completed jobs. For a new configuration, use a fresh checkout. The budget runner has an 895-second timer per invocation. Repeat the training command if the timer expires. Completed budget pairs are cached.
3. Studies read the generated checkpoints, run the nine analyses, regenerate [transfer](scripts/analysis/replay_transfer.py) and budget results, and check the new data against both tables. Some study scripts use their own process pools. The transfer, timing and episode exporters require new output paths to avoid overwriting prior replays.
4. To draw figures from the newly generated results, run the following inside `build/training/` after the studies finish.

```bash
python -m scripts.plots.make_paper_figures
python -m scripts.plots.make_paper_fig00_overview
latexmk -cd -pdf -halt-on-error -outdir=build manuscript/main.tex
```

The original checkpoint format includes pickled NumPy objects. Load only trusted checkpoints. The public results contain CSV, JSON and a gzip-compressed CSV. No pickled models are needed for the default checks.
