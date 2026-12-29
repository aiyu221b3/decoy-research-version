# Reading the Decoy figures

[Return to the gallery](README.md) · [Paper figures](../../../manuscript/figures/paper/README.md) · [Experiment guide](../../../MANIFEST.md)

**Start with a single seed.** Imagine 100 episodes with 80 votes, of which 74 catch the Fraudster. Detection is 74%, accuracy among votes is 92.5%, and timeouts account for 20%. All three figures describe the same policy. The example illustrates the denominators.

| Question | Where to look |
|---|---|
| What counts as a success? | [Outcomes](#outcomes-and-rewards) · [Timeouts](#timeouts-and-perturbations) |
| What can an agent observe? | [Market signals](#market-signals) · [Likelihood scores](#likelihood-scores) · [Information](#information-in-actions) |
| How does it learn? | [Q and MC](#learning-rules) · [Win register](#win-register) · [Table diagnostics](#values-and-policy-changes) |
| What do the comparisons mean? | [Cross-play](#cross-play) · [Policy profiles](#policy-profiles) · [Crossover](#learner-crossover) · [Uncertainty](#uncertainty-and-testing) |

## Outcomes and rewards

[Figures 01–04](README.md#figure-01) · [Figure 15](README.md#figure-15) · [Environment](../../../decoy/environment.py) · [Evaluation](../../../experiments_new/_common.py)

Let $N$ be the number of evaluation episodes. Write $n_F,n_I,n_T$ for votes against the Fraudster, Innocent and Trickster, and $n_0$ for timeouts. A vote ends an episode. With at least one vote, the rates satisfy

$$
F=\frac{n_F}{N},\qquad \mathrm{TO}=\frac{n_0}{N},\qquad
V=1-\mathrm{TO},\qquad C=\frac{n_F}{n_F+n_I+n_T},\qquad F=VC.
$$

$V$ is the voting rate and $C$ is labelled CondF in the plots. Compute $VC$ for each seed before averaging. The product of the two reported means can differ from the mean of the products.

The default Investigator terminal rewards are $+10,-10,-3,-1$ for those four outcomes in the order above. Thus the mean undiscounted episode reward with zero step cost is

$$
\bar R=\frac{10n_F-10n_I-3n_T-n_0}{N}.
$$

A vote against the wrong Trader can cost more than a timeout. A higher voting rate therefore need not improve reward. Run 08 varies the timeout reward. [Run 11](../../../experiments_new/new_11_mechanics_and_reward_ablations.py) also tests different penalties and a per-step cost.

## Market signals

[Figures 14](README.md#figure-14) and [19](README.md#figure-19) · [OU update](../../../decoy/ou_process.py) · [Alternative dynamics](../../../experiments_new/_common.py)

Trader $i$ starts at $X_{i,0}=\mu_i$, with default mean 1 for the Fraudster and 0 otherwise. On each [market tick](../../../decoy/environment.py), the environment advances the Ornstein–Uhlenbeck process before generating the public reading. With the paper’s parameters, the Euler–Maruyama update is

$$
\begin{aligned}
X_{i,t+1}&=X_{i,t}+0.3(\mu_i-X_{i,t})\,0.01+\sqrt{0.01}\,\xi_{i,t},\\
Y_{i,t+1}&=a_{i,t}X_{i,t+1}+s_{i,t+1}\eta_{i,t+1}.
\end{aligned}
$$

The shocks are independent standard normals. CONCEAL, NORMAL and SIGNAL set the multiplier $a_{i,t}$ to 0.5, 1 and 1.5 respectively. The noise standard deviation $s_{i,t+1}$ is 0.5, reduced to 0.25 for the focused Trader’s next reading. Values below $-0.4$ map to $-1$, values above $0.4$ map to $1$, and the closed middle interval maps to 0.

For the Fraudster, a market action also earns the profit multiplier times 0, 0.35 or 0.70, respectively. Figure 14 tests multipliers 0, 1 and 2. This term is separate from the terminal outcome.

The IID and STATIC controls use a matched latent variance. With $\phi=1-0.3(0.01)$, the code averages the variance of the first 12 OU ticks, covering ten paid actions and two free focuses.

$$
v_*=\frac{1}{12}\sum_{t=1}^{12}0.01\,\frac{1-\phi^{2t}}{1-\phi^2}.
$$

IID draws a new latent value from $\mathcal N(\mu,v_*)$ each tick. STATIC draws once per episode. Observation noise still varies in both.

## Likelihood scores

[Figures 03](README.md#figure-03) and [26](README.md#figure-26) · [Study 04](../../../scripts/analysis/study_04_quantized_bayes_decomposition.py) · [Source means](../../../results/deep_studies/study_04_error_decomposition.json)

The model-informed rule compares two explanations of a Trader’s signal. For role hypothesis $r$ with mean $\mu_r$, it gives the three market scales equal weight. Its approximate density is

$$
L_r(y)=\frac{1}{3}\sum_{a\in\{0.5,1,1.5\}}
\mathcal N\!\left(y\,\middle|\,a\mu_r,\ a^2v_*+s^2\right).
$$

For a current reading, $s$ is the applicable noise standard deviation (0.5 or 0.25). For a bin, integrate the density over that bin. The evidence for Trader $i$ is the log likelihood ratio $\ell_i=\log L_F-\log L_0$. Sequential variants add evidence across ticks. The 15-field variant recomputes the evidence from the current market bins and adds a term for each available inspection bin. For the inspection term it substitutes $0.5^2/2=0.125$ for $s^2$, giving a component variance of $a^2v_*+0.125$. This approximation uses the same noise variance regardless of the number of inspections or focus history. Normalising scores $u_i$ gives $p_i=\exp(u_i)/\sum_j\exp(u_j)$.

The rule never reads the hidden roles to make a decision. Its assumptions about the signal model and equal action weights make it a reference policy. The scores need not equal the true posterior under adaptive Traders. At the last unit, the rule compares $10p-6.5(1-p)$ with the timeout reward when the leading candidate is already accused. The value 6.5 averages the two wrong-vote costs.

In Figure 03 a drop from policy $i$ to $i+1$ is $100(F_i-F_{i+1})$ percentage points. Its share divides this drop by the full endpoint gap. Reordering the intermediate policies changes the interpretation.

## Learning rules

[Figures 01](README.md#figure-01), [17](README.md#figure-17) and [25](README.md#figure-25) · [Q-learning](../../../decoy/q_learning.py) · [Monte Carlo](../../../decoy/monte_carlo.py) · [Joint training](../../../decoy/multi_training.py)

The Investigator’s table key $z$ contains three fields per Trader (current market bin, inspection flag and inspection mean bin), then the last statement kind and target, current accusation, clipped budget, focus charges and last focus target. Clipping uses $\min(b,3)$. The exact-budget control retains the remaining budget $b$. A legal vote must match the current accusation.

For an action $a$ taken at $z$, both learners move the stored estimate towards a target $Y$.

$$
Q(z,a)\leftarrow Q(z,a)+\alpha\bigl[Y-Q(z,a)\bigr].
$$

- **Q-learning** uses $Y=r_{t+1}+\gamma\max_{a'\in A(z_{t+1})}Q(z_{t+1},a')$ for a nonterminal transition and $Y=r_{t+1}$ at termination. $A$ is the legal action set supplied by the runner.
- **Monte Carlo** works backwards through the recorded episode with $G_t=r_{t+1}+\gamma G_{t+1}$ and $G_T=0$ for an episode of $T$ transitions. It uses $Y=G_t$ at every visit. The sample-average version sets $\alpha=1/N(z,a)$ using the visit count. The crossover uses constant $\alpha=0.10$. The Trader learners have separate market and social tables.

The discount is $\gamma=0.99$. Exploration samples a legal action uniformly. Otherwise the learner samples uniformly among the best legal actions, including ties at an unseen key. In the main joint schedule, episode index $e$ starts at zero and the planned horizon is $H$.

$$
\epsilon_e=\epsilon_0+(0.02-\epsilon_0)\min\!\left(\frac{e}{0.8H},1\right).
$$

The Investigator starts at 0.10 and Traders at 0.20. Evaluation sets exploration to zero. The adaptive Investigator compares the latest 100 episode rewards with the preceding 100. A fall in mean reward greater than 0.1 raises the step size by 0.005. A rise greater than 0.1 lowers it by 0.005. The step size stays within $[0.03,0.12]$.

## Win register

[Figures 16–17](README.md#figure-16) · [Register](../../../decoy/win_register.py) · [Trickster reward](../../../decoy/multi_training.py) · [First eligible checks](../../../results/new_runs/new_03_main_joint/new_03_summary.json)

The register counts a Fraudster catch as an Investigator win and an Innocent catch as a win for the opposing side. It skips Trickster catches and timeouts when estimating win rates. Write $p_{\rm all}$ for the Investigator share of these decisive outcomes and $p_{\rm recent}$ for its share in the latest 500 such outcomes, or all available if fewer.

$$
p_I=0.35p_{\rm all}+0.65p_{\rm recent},\qquad p_*=\max(p_I,1-p_I).
$$

Advice requires at least 2,000 episodes seen, $p_*\ge0.60$ and $(p_*-0.5)\max(H-e-1,0)\ge10$. A commitment for reward purposes also requires a Trickster social action. The logged probability is the leading side’s confidence. In [run 03](../../../experiments_new/new_03_main_joint.py), the end-of-episode check records the first time the register qualifies to give advice as `first_commits`. It favoured the Investigator in all ten seeds. This check occurs after recording the outcome. It does not record the first reply made with that advice.

In an episode without commitment, the Trickster receives one point for a decisive outcome and loses one if accused during the episode. The optional confusion bonus uses binary entropy of the cumulative Investigator win share $p$.

$$
h(p)=-p\log_2 p-(1-p)\log_2(1-p).
$$

The endpoint entropies are zero. Every 100 episodes the bonus is twice the mean of the latest 100 available entropy records, or fewer if necessary. For a committed episode the Trickster receives five points for its advised side winning, loses five on another vote, and gets zero on timeout, with the accusation penalty still applied. Commitment resets each episode. [Evaluation](../../../experiments_new/_common.py) omits the entropy bonus.

[Run 06](../../../experiments_new/new_06_win_register_off.py) disables advice and the special Trickster reward together. It uses the environment’s base terminal payoffs, with no accusation penalty or entropy bonus. Its mean Trickster reward is

$$
\bar R_{\mathrm{off}}=\frac{-3n_F+5n_I-10n_T+n_0}{N}.
$$

Consequently the two Trickster means in Figure 16 use different payoff rules. Their difference cannot isolate the effect of advice or measure a change in welfare on a common scale.

## Cross-play

[Figures 05–09](README.md#figure-05) · [Study 02](../../../scripts/analysis/study_02_metagame_and_crossplay.py) · [Study 05](../../../scripts/analysis/study_05_cross_checkpoint_red_queen.py)

Row $i$ of $M$ fixes the Investigator. Column $j$ fixes a Trader group. The diagonal is the original pairing. For a rate in fractions, the own-group difference in percentage points is

$$
d_i=100\left(M_{ii}-\frac{1}{9}\sum_{j\ne i}M_{ij}\right).
$$

A positive timeout difference means that Investigator timed out more often against its own group. The 100 cells reuse policies. The ten row differences are the basis of the summary.

Figure 05 fits $M_{ij}\approx\mu+r_i+c_j$ by least squares on the 90 off-diagonal pairs. The residual $M_{ij}-(\hat\mu+\hat r_i+\hat c_j)$ asks whether a pairing departs from those row and column tendencies. Figure 06 separately uses all cells and adds an indicator for the original pairing. The diagonal’s share is the increase in $R^2$ when that indicator is added, with $R^2=1-\mathrm{SSE}/\mathrm{SST}$.

Figures 08–09 index the rows and columns by training checkpoint within a seed. A difference along one row varies only the Trader checkpoint. A diagonal difference varies both sides.

## Policy profiles

[Figure 07](README.md#figure-07) · [Ranking and PCA code](../../../scripts/analysis/study_02_metagame_and_crossplay.py)

The ranking panel treats catch rate $F$ and its negative as the two sides’ payoffs for this analysis. At each policy pair one of the 18 unilateral changes can be proposed. A payoff gain $\delta$ gives fixation probability

$$
\rho(\delta)=\frac{1-\exp(-\alpha\delta)}{1-\exp(-50\alpha\delta)},\qquad \rho(0)=1/50.
$$

The transition probability for that change is $\rho/18$. Remaining probability stays at the same pair. The stationary distribution satisfies $\pi P=\pi$. Summing it over Trader groups gives each Investigator’s bar height. Here $\alpha$ controls selection strength. The learning step size is a separate parameter.

For principal component analysis, each behavioural feature is centred and scaled across seeds. If $X=U\Sigma V^\top$ is the singular value decomposition of those profiles, the plotted coordinates are the first two columns of $U\Sigma$. Axis $k$ captures $\sigma_k^2/\sum_j\sigma_j^2$ of the variance.

## Timeouts and perturbations

[Figures 10–12](README.md#figure-10) · [Figure 28](README.md#figure-28) · [Study 06](../../../scripts/analysis/study_06_timeout_forensics_and_lesions.py) · [Study 07](../../../scripts/analysis/study_07_indist_social_lesion.py)

For a given outcome group, let $N_{ab}$ count adjacent action families $a$ then $b$ pooled across seeds. A row of the heatmap is

$$
P(b\mid a,\text{successor})=\frac{N_{ab}}{\sum_c N_{ac}}.
$$

The last action contributes no outgoing transition. In this graph “decisive” means any vote, including a Trickster vote. The win register uses a narrower definition. The budget bars average the number of accusations and observations **per timeout** within each seed. FOCUS is free under the default rules.

For an evaluation perturbation, the paired shift in a rate is $100(x_{\rm changed}-x_{\rm intact})$ pp. A lookup miss occurs when the input key is absent from the trained table. Its rate is the number of such steps divided by all decision steps. Resampling a previously observed reply can produce a previously unseen full key, so the shift combines changed information with changed table coverage.

[Run 12](../../../experiments_new/new_12_behavioral_diagnostics.py) reports FOCUS enabled minus disabled. The concealment comparison is $100[P(\mathrm{CONCEAL}\mid\text{self accused})-P(\mathrm{CONCEAL}\mid\text{otherwise})]$ pp. It groups market actions by the current accusation, which the Investigator chooses.

## Information in actions

[Figures 20–21](README.md#figure-20) · [Count tables and estimators](../../../experiments_new/_common.py)

The empirical probabilities come from counts of market observations, market actions or social responses in their respective channels. A role’s action share divides the count of that action by all recorded actions for that role and channel. For role $R$ and signal $Y$, mutual information is measured in bits.

$$
I(R;Y)=\sum_{r,y:p(r,y)>0}p(r,y)\log_2\frac{p(r,y)}{p(r)p(y)}.
$$

A value of zero means the observed frequencies factor into independent role and signal frequencies. For two role-specific distributions $P,Q$, the Jensen–Shannon divergence compares each distribution with their midpoint $M=(P+Q)/2$.

$$
\mathrm{JS}(P,Q)=\tfrac12 D(P\Vert M)+\tfrac12 D(Q\Vert M),\qquad
D(P\Vert M)=\sum_x P(x)\log_2\frac{P(x)}{M(x)}.
$$

A larger divergence means the roles choose more distinct actions. How well a particular Investigator uses that information is a separate question.

## Values and policy changes

[Figures 22–23](README.md#figure-22) · [Study 03](../../../scripts/analysis/study_03_qtable_geometry_and_churn.py) · [Training bins](../../../results/figure_data/catch_rates.csv)

The margin is the largest legal action value minus the second largest. The plotted median uses keys with at least two legal entries satisfying $|Q|>10^{-12}$. To measure action changes, restrict to shared keys $S$ meeting that criterion in both tables.

$$
\text{flip rate} = \frac{1}{|S|} \sum_{z \in S} \mathbf{1}\lbrace a_1^{(z)} \ne a_2^{(z)} \rbrace.
$$


The diagnostic takes the first legal maximum for a reproducible comparison. The acting policy randomises ties. A family change ignores the target, so a switch from accusing one Trader to accusing another is an action change within the same family.

Figure 23 uses the last 20% of non-overlapping 1,000-episode bins. Their endpoints run from 401,000 to 500,000 in increments of 1,000. Subtract a fitted line from each catch-rate series, $u_t=F_t-(\hat a+\hat b t)$. Volatility is the sample standard deviation of $u_t$. Lag-one correlation compares consecutive residuals, $\mathrm{corr}(u_{1:T-1},u_{2:T})$. A positive value means above-trend bins tend to follow above-trend bins.

## Learner crossover

[Figures 25](README.md#figure-25) and [27](README.md#figure-27) · [Decomposition code](../../../scripts/analysis/c_budget_stats.py) · [Paired estimates](../../../results/new_runs/c_budget_100k/c_contrasts.csv)

In the 100k crossover let $F_{ij}$ denote detection with Investigator rule $i$ and Trader rule $j$, where Q means Q-learning and M means constant-step Monte Carlo. The Investigator effect in percentage points is

$$
\Delta_I=\frac{100}{2}\left[(F_{MQ}-F_{QQ})+(F_{MM}-F_{QM})\right].
$$

Compute both differences within the same seed and use the schedule-matched Q/Q run. For either Trader rule, label Q and MC Investigator rates 0 and 1. The identity below splits detection into voting frequency and accuracy among votes.

$$
100(F_1-F_0)=100(V_1-V_0)\frac{C_1+C_0}{2}+100(C_1-C_0)\frac{V_1+V_0}{2}.
$$

The first term holds accuracy at its midpoint. The second holds voting frequency at its midpoint. Average these terms over Trader rules and seeds. The clipped-budget gain is 19.91 pp, of which 13.57 pp comes from voting frequency. With exact budgets those values are 9.39 and 2.23 pp. The identity describes how rates changed. Several features of the algorithms change together.

[Run 13](../../../experiments_new/new_13_mitigation_fsp_timescale.py) provides two separate Q-learning controls outside the crossover. The historical pool saves a Trader group every 2,000 episodes and retains up to 50 groups. Once the pool is populated, each episode has probability 0.5 of using a uniformly sampled frozen group with exploration disabled. Only the Investigator updates in these episodes. Otherwise both sides learn. The paper’s “FSP” label refers to this snapshot control inspired by fictitious self-play. It does not train a separate average policy. The other control uses fixed step sizes of 0.15 for the Investigator and 0.025 for Traders, a ratio of 6 to 1.

Figure 27 asks a different question. It compares each unilateral 250k response with the joint 500k reference. The displayed ratio divides the absolute change in detection after training the Investigator by the absolute change after training the Fraudster. These are empirical responses within the allotted training time.

## Uncertainty and testing

[Figures 13](README.md#figure-13), [18](README.md#figure-18) and [24](README.md#figure-24) · [Study 01](../../../scripts/analysis/study_01_statistical_armor.py) · [Signed ranks](../../../scripts/analysis/_exact_wilcoxon.py)

Use the ten training seeds as the replication units. For a paired comparison, first compute $d_s=A_s-B_s$ within each seed. With sample standard deviation $s_d$ and $n=10$, the usual 95% Student interval and the bias-corrected paired effect size are

$$
\bar d\ \pm\ t_{0.975,n-1}\frac{s_d}{\sqrt n},\qquad
g_z=\left(1-\frac{3}{4(n-1)-1}\right)\frac{\bar d}{s_d}.
$$

The same interval formula applies to a single rate using its per-seed values. The paired test statistic is $t=\bar d/(s_d/\sqrt n)$. The exact signed-rank check rounds differences to 12 decimals, discards zeros, averages ranks of tied absolute values and enumerates all $2^m$ sign patterns for the $m$ remaining pairs.

**Equivalence.** Two one-sided tests at 5% support equivalence within $\pm\Delta$ when the full 90% paired interval lies inside those bounds. Figure 24 also reports $BF_{01}=p(D\mid H_0)/p(D\mid H_1)$ under the JZS model. A value above one favours the point null under that prior. Equivalence asks a different question about the size of a plausible difference.

**Multiple tests.** Holm’s procedure sorts $m$ p-values and compares the $k$th with $0.05/(m-k+1)$ until the first failure. Figure 13 uses all 56 ablation comparisons. Figure 24 plots $-\log_{10}p$ for the unadjusted paired test and highlights results passing Holm within their families. The 56-way Bonferroni line is a visual reference.

**Repeated measures.** In Figure 18 the same seeds appear in each penalty and exploration condition. The ANOVA statistic divides an effect’s mean square by its corresponding seed-by-effect error mean square. The interaction asks whether the effect of changing the penalty depends on the exploration schedule.

[Return to the gallery](README.md)
