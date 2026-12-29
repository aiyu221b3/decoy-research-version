# Decoy · 28 diagnostic figures

[All figures in one PDF](decoy_diagnostics.pdf) · [Formula guide](metrics.md) · [Experiment guide](../../../MANIFEST.md) · [Paper figures](../../../manuscript/figures/paper/README.md)

**Where to start**

For the main finding, compare [how episodes end](#figure-04), [what follows an accusation](#figure-10) and [what changes with the learning rule](#figure-25). These numbers refer to this gallery. The paper has its own figure numbers.

**Reading the graphs**

F is the fraction of episodes where the Fraudster is caught. TO is the fraction ending without a vote. CondF is accuracy among votes cast. Differences between percentages are in percentage points (pp). A 500k checkpoint follows 500,000 training episodes. Click a graph for the individual PDF.

## Figure index

| Figures | Question |
|---|---|
| [01–04 · Learning and decisions](#figure-01) | How often does the Investigator find the Fraudster, and how often does it vote? |
| [05–09 · Partners and training time](#figure-05) | What changes when the Investigator faces another group or an earlier checkpoint? |
| [10–12 · Inside a timeout](#figure-10) | Where does the budget go, and what changes when information is removed? |
| [13–19 · Rules and incentives](#figure-13) | Which behaviours change with the rewards, the win register or the market? |
| [20–24 · Inside the policies](#figure-20) | What do actions, observations and learned values tell us? |
| [25–28 · Changing the learners](#figure-25) | What happens when only one side changes how it learns? |

To rebuild the gallery, run `python scripts/reproduce.py gallery` from the repository root. The [plotting scripts](../../../scripts/plots/) use the included [results](../../../results/).

## Figure 01

**Learning against different Traders**

The first two Investigators train against scripted Traders. Compare the joint run with the fresh Investigator trained against Traders frozen at 500k. The right panel compares the two stationary learning rules.

[![Learning against different Traders](fig01_learning_curves_500k.png)](fig01_learning_curves_500k.pdf)

[PNG](fig01_learning_curves_500k.png) · [PDF](fig01_learning_curves_500k.pdf) · [Formula](metrics.md#learning-rules) · [Run 01](../../../results/new_runs/new_01_frozen_q) · [Run 02](../../../results/new_runs/new_02_frozen_mc) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Run 10](../../../results/new_runs/new_10_baselines_and_bayes/vs_new_03) · [Index](#figure-index)

## Figure 02

**Detection across policies**

Each line follows a frozen Trader group. For each group, the pool maximum selects the best observed score among ten Investigators in run 05. Selecting and scoring on the same trials can make this estimate optimistic. Fresh BR is a new Investigator trained for 500k episodes against that group.

The pool mean of 83.928% exceeds the plotted joint baseline from run 03 (74.637%) by 9.29 pp. Comparing it with the separate run 05 diagonal (74.424%) gives 9.50 pp. The fresh response averages 90.792%, another 6.86 pp above the pool mean.

[![Detection across policies](fig02_exploitability_staircase_raincloud.png)](fig02_exploitability_staircase_raincloud.pdf)

[PNG](fig02_exploitability_staircase_raincloud.png) · [PDF](fig02_exploitability_staircase_raincloud.pdf) · [Formula](metrics.md#outcomes-and-rewards) · [Run 01](../../../results/new_runs/new_01_frozen_q) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Run 05](../../../results/new_runs/new_05_crossplay_10x10) · [Run 10](../../../results/new_runs/new_10_baselines_and_bayes/vs_new_03) · [Study 04](../../../scripts/analysis/study_04_quantized_bayes_decomposition.py) · [Index](#figure-index)

## Figure 03

**Where the detection gap appears**

Read from the continuous rule to the joint policy. Each drop compares neighbouring policies. The percentages depend on this order, and the continuous re-evaluation uses 2,000 episodes per seed.

[![Where the detection gap appears](fig03_fourway_error_waterfall.png)](fig03_fourway_error_waterfall.pdf)

[PNG](fig03_fourway_error_waterfall.png) · [PDF](fig03_fourway_error_waterfall.pdf) · [Formula](metrics.md#likelihood-scores) · [Study 04](../../../scripts/analysis/study_04_quantized_bayes_decomposition.py) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Index](#figure-index)

## Figure 04

**How episodes end**

Separate wrong votes against the Innocent or Trickster from episodes that end without a vote. A policy can be accurate on the votes it casts and still miss many Fraudsters.

[![How episodes end](fig04_outcome_composition_stacked.png)](fig04_outcome_composition_stacked.pdf)

[PNG](fig04_outcome_composition_stacked.png) · [PDF](fig04_outcome_composition_stacked.pdf) · [Formula](metrics.md#outcomes-and-rewards) · [Run 01](../../../results/new_runs/new_01_frozen_q) · [Run 02](../../../results/new_runs/new_02_frozen_mc) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Run 06](../../../results/new_runs/new_06_win_register_off) · [Run 07](../../../results/new_runs/new_07_fixed_alpha_joint) · [Run 10](../../../results/new_runs/new_10_baselines_and_bayes/vs_new_03) · [Index](#figure-index)

## Figure 05

**All 100 partner combinations**

Each row fixes an Investigator and each column fixes a Trader group. The diagonal reunites training partners. The final panel subtracts the catch rate predicted from the other pairings.

[![All 100 partner combinations](fig05_crossplay_10x10_heatmaps.png)](fig05_crossplay_10x10_heatmaps.pdf)

[PNG](fig05_crossplay_10x10_heatmaps.png) · [PDF](fig05_crossplay_10x10_heatmaps.pdf) · [Formula](metrics.md#cross-play) · [Run 05](../../../results/new_runs/new_05_crossplay_10x10) · [Study 02](../../../scripts/analysis/study_02_metagame_and_crossplay.py) · [Index](#figure-index)

## Figure 06

**A familiar group versus nine others**

Each point subtracts one Investigator’s mean against its other nine groups from its result against its own group. The stacked bars separate variation by Investigator, Trader group and original pairing.

[![A familiar group versus nine others](fig06_crossplay_diag_vs_offdiag_and_vardecomp.png)](fig06_crossplay_diag_vs_offdiag_and_vardecomp.pdf)

[PNG](fig06_crossplay_diag_vs_offdiag_and_vardecomp.png) · [PDF](fig06_crossplay_diag_vs_offdiag_and_vardecomp.pdf) · [Formula](metrics.md#cross-play) · [Run 05](../../../results/new_runs/new_05_crossplay_10x10) · [Study 02](../../../scripts/analysis/study_02_metagame_and_crossplay.py) · [Index](#figure-index)

## Figure 07

**Ranking and grouping learned policies**

The bars show how often the ranking process visits each Investigator under four selection strengths. Nearby points in the projection have similar measured behaviours. Colour shows concealment and size reflects self-play detection.

[![Ranking and grouping learned policies](fig07_metagame_alpharank_and_seed_pca.png)](fig07_metagame_alpharank_and_seed_pca.pdf)

[PNG](fig07_metagame_alpharank_and_seed_pca.png) · [PDF](fig07_metagame_alpharank_and_seed_pca.pdf) · [Formula](metrics.md#policy-profiles) · [Study 02](../../../scripts/analysis/study_02_metagame_and_crossplay.py) · [Index](#figure-index)

## Figure 08

**Policies at six training checkpoints**

Follow a row to hold Investigator training time fixed while the Traders change. The three panels distinguish detection, timeout and accuracy among votes.

[![Policies at six training checkpoints](fig08_red_queen_6x6_heatmaps.png)](fig08_red_queen_6x6_heatmaps.pdf)

[PNG](fig08_red_queen_6x6_heatmaps.png) · [PDF](fig08_red_queen_6x6_heatmaps.pdf) · [Formula](metrics.md#cross-play) · [Study 05](../../../scripts/analysis/study_05_cross_checkpoint_red_queen.py) · [Index](#figure-index)

## Figure 09

**Which side improved over time**

The circles mark checkpoints with the same amount of training on both sides. The paired contrasts name the side that changes. Compare the 500k Investigator against 250k and 500k Traders to isolate that particular time window.

[![Which side improved over time](fig09_red_queen_profiles_and_contrasts.png)](fig09_red_queen_profiles_and_contrasts.pdf)

[PNG](fig09_red_queen_profiles_and_contrasts.png) · [PDF](fig09_red_queen_profiles_and_contrasts.pdf) · [Formula](metrics.md#cross-play) · [Study 05](../../../scripts/analysis/study_05_cross_checkpoint_red_queen.py) · [Index](#figure-index)

## Figure 10

**What follows an accusation**

Read across a row for the next action when a successor exists. The last panel counts paid actions in timeouts. Its cross-play comparison uses one shifted Trader group per seed.

[![What follows an accusation](fig10_timeout_forensics_transitions.png)](fig10_timeout_forensics_transitions.pdf)

[PNG](fig10_timeout_forensics_transitions.png) · [PDF](fig10_timeout_forensics_transitions.pdf) · [Formula](metrics.md#timeouts-and-perturbations) · [Study 06](../../../scripts/analysis/study_06_timeout_forensics_and_lesions.py) · [Index](#figure-index)

## Figure 11

**Removing information at evaluation**

Compare the change in detection with the extra unseen table lookups beside it. Erasing a feature can also move the Investigator to a key it never learnt.

[![Removing information at evaluation](fig11_causal_channel_lesions.png)](fig11_causal_channel_lesions.pdf)

[PNG](fig11_causal_channel_lesions.png) · [PDF](fig11_causal_channel_lesions.pdf) · [Formula](metrics.md#timeouts-and-perturbations) · [Study 06](../../../scripts/analysis/study_06_timeout_forensics_and_lesions.py) · [Index](#figure-index)

## Figure 12

**Focus and concealment under accusation**

On the left, −0.96 units of concealment corresponds to a decrease of 9.64 pp before rounding. The centre panel disables FOCUS at evaluation. The right panel groups Fraudster actions by whether the Fraudster was the current target. The latter is an observed association.

[![Focus and concealment under accusation](fig12_coadaptive_ambush_and_new12.png)](fig12_coadaptive_ambush_and_new12.pdf)

[PNG](fig12_coadaptive_ambush_and_new12.png) · [PDF](fig12_coadaptive_ambush_and_new12.pdf) · [Formula](metrics.md#timeouts-and-perturbations) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Run 12](../../../results/new_runs/new_12_behavioral_diagnostics_fixed) · [Index](#figure-index)

## Figure 13

**Seven changes to the game**

Each point compares a modified game with the 100k OU baseline for the same seed. Diamonds mark contrasts that pass the Holm correction across the 56 ablation tests.

[![Seven changes to the game](fig13_ablations_forest_7x4.png)](fig13_ablations_forest_7x4.pdf)

[PNG](fig13_ablations_forest_7x4.png) · [PDF](fig13_ablations_forest_7x4.pdf) · [Formula](metrics.md#uncertainty-and-testing) · [Run 09](../../../results/new_runs/new_09_dynamics_ablation) · [Run 11](../../../results/new_runs/new_11_mechanics_and_reward_ablations) · [Study 01](../../../scripts/analysis/study_01_statistical_armor.py) · [Index](#figure-index)

## Figure 14

**What the Fraudster earns by signalling**

Compare profit multipliers 0, 1 and 2. Read the change in concealment alongside the information in market bins, detection and timeouts. The lines connect three tested settings.

[![What the Fraudster earns by signalling](fig14_profit_vs_stealth_phase_curve.png)](fig14_profit_vs_stealth_phase_curve.pdf)

[PNG](fig14_profit_vs_stealth_phase_curve.png) · [PDF](fig14_profit_vs_stealth_phase_curve.pdf) · [Formula](metrics.md#market-signals) · [Run 09](../../../results/new_runs/new_09_dynamics_ablation) · [Run 11](../../../results/new_runs/new_11_mechanics_and_reward_ablations) · [Index](#figure-index)

## Figure 15

**Voting and accuracy under different rewards**

Each small marker is a seed. The left panel pairs timeouts with accuracy among votes. The right pairs FOCUS use with detection. These are the policies observed under the tested rewards.

[![Voting and accuracy under different rewards](fig15_reward_shaping_pareto.png)](fig15_reward_shaping_pareto.pdf)

[PNG](fig15_reward_shaping_pareto.png) · [PDF](fig15_reward_shaping_pareto.pdf) · [Formula](metrics.md#outcomes-and-rewards) · [Run 09](../../../results/new_runs/new_09_dynamics_ablation) · [Run 11](../../../results/new_runs/new_11_mechanics_and_reward_ablations) · [Index](#figure-index)

## Figure 16

**Changing the register and rewards or fixing the step size**

Run 06 switches off both register advice and the special Trickster payoff. The right panel shows the 500k means under each reward rule. The difference cannot isolate advice or establish a welfare loss. Run 07 changes the Investigator step size separately.

[![Changing the register and rewards or fixing the step size](fig16_winregister_and_fixed_alpha_controls.png)](fig16_winregister_and_fixed_alpha_controls.pdf)

[PNG](fig16_winregister_and_fixed_alpha_controls.png) · [PDF](fig16_winregister_and_fixed_alpha_controls.pdf) · [Formula](metrics.md#win-register) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 06](../../../results/new_runs/new_06_win_register_off) · [Run 07](../../../results/new_runs/new_07_fixed_alpha_joint) · [Index](#figure-index)

## Figure 17

**When the register first qualifies to give advice**

The first panel smooths the Investigator step size over 25 logged samples. The percentages at each bound use the unsmoothed samples. The second panel tracks confidence in the leading side. The last shows the first end-of-episode check that met the advice criteria in each seed. A reward commitment also requires a Trickster reply.

[![When the register first qualifies to give advice](fig17_alpha_and_winregister_traces.png)](fig17_alpha_and_winregister_traces.pdf)

[PNG](fig17_alpha_and_winregister_traces.png) · [PDF](fig17_alpha_and_winregister_traces.pdf) · [Formula](metrics.md#win-register) · [Training traces](../../../results/figure_data/register.csv) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Index](#figure-index)

## Figure 18

**Timeout penalties and exploration**

Each cell combines a timeout reward with an exploration schedule. Compare the two columns within a row, then follow a column across penalties. The eight timeout means span 15.75–22.63%. The minimum for each schedule occurs at a timeout reward of −3, with 15.75% for fixed exploration and 18.05% for scheduled exploration.

[![Timeout penalties and exploration](fig18_reward_x_epsilon_grid.png)](fig18_reward_x_epsilon_grid.pdf)

[PNG](fig18_reward_x_epsilon_grid.png) · [PDF](fig18_reward_x_epsilon_grid.pdf) · [Formula](metrics.md#uncertainty-and-testing) · [Run 08](../../../results/new_runs/new_08_reward_x_epsilon) · [Study 01](../../../scripts/analysis/study_01_statistical_armor.py) · [Index](#figure-index)

## Figure 19

**Changing market dynamics**

The OU process carries a latent value forward. IID redraws it each tick and STATIC holds a draw for one episode. At 100k the [paired equivalence tests](../../../results/deep_studies/study_01_equivalence_tost.csv) support detection differences within ±5 pp for both IID and STATIC versus OU. Neither contrast meets the ±3 or ±2 pp criterion. These tests cover detection only.

[![Changing market dynamics](fig19_dynamics_ablation.png)](fig19_dynamics_ablation.pdf)

[PNG](fig19_dynamics_ablation.png) · [PDF](fig19_dynamics_ablation.pdf) · [Formula](metrics.md#market-signals) · [Run 09](../../../results/new_runs/new_09_dynamics_ablation) · [Index](#figure-index)

## Figure 20

**What each Trader does**

Read the market and social panels separately for each role. A change in the frequency of a reply can occur alongside a change in how often the Investigator elicits one.

[![What each Trader does](fig20_dual_channel_policy_anatomy.png)](fig20_dual_channel_policy_anatomy.pdf)

[PNG](fig20_dual_channel_policy_anatomy.png) · [PDF](fig20_dual_channel_policy_anatomy.pdf) · [Formula](metrics.md#information-in-actions) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Run 06](../../../results/new_runs/new_06_win_register_off) · [Run 11](../../../results/new_runs/new_11_mechanics_and_reward_ablations) · [Index](#figure-index)

## Figure 21

**Which signals distinguish the roles**

Mutual information measures how much observing a signal reduces uncertainty about role. Jensen–Shannon divergence compares two roles’ action distributions. The right panel checks the effect of giving the Trickster target information.

[![Which signals distinguish the roles](fig21_information_theoretic_anatomy.png)](fig21_information_theoretic_anatomy.pdf)

[PNG](fig21_information_theoretic_anatomy.png) · [PDF](fig21_information_theoretic_anatomy.pdf) · [Formula](metrics.md#information-in-actions) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Run 06](../../../results/new_runs/new_06_win_register_off) · [Run 09](../../../results/new_runs/new_09_dynamics_ablation) · [Run 11](../../../results/new_runs/new_11_mechanics_and_reward_ablations) · [Index](#figure-index)

## Figure 22

**How the preferred action changes**

The first panel compares table size with the gap between the leading legal actions. The others compare greedy choices across training time and across policies on shared keys.

[![How the preferred action changes](fig22_qtable_geometry_and_churn.png)](fig22_qtable_geometry_and_churn.pdf)

[PNG](fig22_qtable_geometry_and_churn.png) · [PDF](fig22_qtable_geometry_and_churn.pdf) · [Formula](metrics.md#values-and-policy-changes) · [Study 03](../../../scripts/analysis/study_03_qtable_geometry_and_churn.py) · [Index](#figure-index)

## Figure 23

**The last 100,000 training episodes**

Each point in the first panel uses the endpoint of a 1,000-episode bin, from 401k through 500k. The thin lines show seeds 71, 74 and 77. The thick lines average all ten seeds, including exploration. The other panels remove a fitted trend before measuring volatility and the association between neighbouring bins.

[![The last 100,000 training episodes](fig23_plateau_oscillations_and_training_bins.png)](fig23_plateau_oscillations_and_training_bins.pdf)

[PNG](fig23_plateau_oscillations_and_training_bins.png) · [PDF](fig23_plateau_oscillations_and_training_bins.pdf) · [Formula](metrics.md#values-and-policy-changes) · [Training traces](../../../results/figure_data/catch_rates.csv) · [Study 03](../../../scripts/analysis/study_03_qtable_geometry_and_churn.py) · [Index](#figure-index)

## Figure 24

**Practical equivalence and effect sizes**

Compare the full 90% interval with the chosen equivalence band. On the right, horizontal position measures a standardised paired difference and height reflects the unadjusted paired test. The off-scale Trickster reward contrast uses the two different payoff rules in [Figure 16](#figure-16).

[![Practical equivalence and effect sizes](fig24_equivalence_tost_and_volcano.png)](fig24_equivalence_tost_and_volcano.pdf)

[PNG](fig24_equivalence_tost_and_volcano.png) · [PDF](fig24_equivalence_tost_and_volcano.pdf) · [Formula](metrics.md#uncertainty-and-testing) · [Study 01](../../../scripts/analysis/study_01_statistical_armor.py) · [Index](#figure-index)

## Figure 25

**Changing the Investigator and Trader learners**

The middle panel crosses Q-learning and constant-step Monte Carlo at 100k. The Q/Q cell uses run 18. The OU bar on the right uses run 09. The [run 13 controls](metrics.md#learner-crossover) sample historical Trader groups or use unequal fixed step sizes. Switching to MC changes bootstrapping, the policy used to form the target and the return horizon together.

[![Changing the Investigator and Trader learners](fig25_mitigation_and_mc_q_crossover.png)](fig25_mitigation_and_mc_q_crossover.pdf)

[PNG](fig25_mitigation_and_mc_q_crossover.png) · [PDF](fig25_mitigation_and_mc_q_crossover.pdf) · [Formula](metrics.md#learner-crossover) · [Run 09](../../../results/new_runs/new_09_dynamics_ablation) · [Run 13](../../../results/new_runs/new_13_mitigation_fsp_timescale) · [Run 16](../../../results/new_runs/new_16_joint_mc_const_alpha) · [Run 17](../../../results/new_runs/new_17_mc_vs_q_crossover) · [Run 18](../../../results/new_runs/new_18_final_polish_mc_500k) · [Index](#figure-index)

## Figure 26

**Traders facing a fixed likelihood rule**

The Traders learn while the decision rule stays fixed. The lines in the middle panel are ten-seed means. The diamond marks seed 137 under the three-bin rule at 100k, with 40.66% concealment and 97.45% detection. More signalling does not establish deliberate surrender.

[![Traders facing a fixed likelihood rule](fig26_coadapt_vs_online_bayes.png)](fig26_coadapt_vs_online_bayes.pdf)

[PNG](fig26_coadapt_vs_online_bayes.png) · [PDF](fig26_coadapt_vs_online_bayes.pdf) · [Formula](metrics.md#likelihood-scores) · [Run 09](../../../results/new_runs/new_09_dynamics_ablation) · [Run 14](../../../results/new_runs/new_14_coadapt_vs_bayes) · [Run 17](../../../results/new_runs/new_17_mc_vs_q_crossover) · [Index](#figure-index)

## Figure 27

**Training one side at a time**

The middle panel compares 250k episodes of Investigator training and 250k of Fraudster training against a common joint 500k reference. The exploratory Fraudster run stopped halfway through its planned 500k schedule. Mean concealment changed from 26.34% to 26.25% of market ticks. The paired test gives p = 0.97, which does not establish equivalence.

[![Training one side at a time](fig27_reverse_br_asymmetric_exploitability.png)](fig27_reverse_br_asymmetric_exploitability.pdf)

[PNG](fig27_reverse_br_asymmetric_exploitability.png) · [PDF](fig27_reverse_br_asymmetric_exploitability.pdf) · [Formula](metrics.md#learner-crossover) · [Run 03](../../../results/new_runs/new_03_main_joint) · [Run 04](../../../results/new_runs/new_04_fresh_inv_500k) · [Run 15](../../../results/new_runs/new_15_reverse_br_traders) · [Index](#figure-index)

## Figure 28

**Resampling social responses**

Pair resampling replaces the reply kind and target together. Kind resampling retains the target and draws a non-neutral kind for targeted replies. Both can create unfamiliar combinations with other fields. The right panel reports the increase in lookup misses in percentage points, including 12.2 points for fresh Q under pair resampling.

[![Resampling social responses](fig28_indist_social_permutation_lesion.png)](fig28_indist_social_permutation_lesion.pdf)

[PNG](fig28_indist_social_permutation_lesion.png) · [PDF](fig28_indist_social_permutation_lesion.pdf) · [Formula](metrics.md#timeouts-and-perturbations) · [Study 06](../../../scripts/analysis/study_06_timeout_forensics_and_lesions.py) · [Study 07](../../../scripts/analysis/study_07_indist_social_lesion.py) · [Index](#figure-index)
