# Study 09 · Frozen opponents and two-unit decisions

These are post hoc evaluations of existing Decoy policies. All ten training seeds
are reused. The episode count is 280,000, including a reconstruction of the
20,000 episodes in Study 06. No policy or win register was updated.

[Supplementary PDF](../../../manuscript/supplement/frozen_checks.pdf) ·
[LaTeX source](../../../manuscript/supplement/frozen_checks.tex) ·
[Per-seed cells](tables/cells.csv) · [Estimates](tables/estimates.csv)

## Recompute the results

From the repository root, the following command reads the compressed episode
records. It requires Python, NumPy, pandas and SciPy and writes nothing.

~~~bash
python3 -B scripts/analysis/study_09_estimates.py
~~~

To re-evaluate the policies, use the trusted local checkpoints listed below.
Their NumPy files contain pickled objects. Both commands write only to new paths.
This run used Python 3.11.18, NumPy 2.4.6, pandas 3.0.3 and SciPy 1.17.1.

~~~bash
out=$(mktemp -d)
python3 -B scripts/analysis/study_09_frozen_replay.py --workers 6 --out "$out/episodes.csv.gz" &&
python3 -B scripts/analysis/study_09_estimates.py --episodes "$out/episodes.csv.gz" --save-dir "$out/tables" &&
diff -u results/deep_studies/study_09/tables/cells.csv "$out/tables/cells.csv" &&
diff -u results/deep_studies/study_09/tables/estimates.csv "$out/tables/estimates.csv"
~~~

The standalone supplement uses its own pagination. To
compile a fresh copy without replacing the supplied PDF, run the following
from the repository root.

~~~bash
out=$(mktemp -d)
pdflatex -halt-on-error -output-directory="$out" manuscript/supplement/frozen_checks.tex
~~~

## Design and checkpoints

Each cell contains 2,000 episodes per seed. The seeds are 71, 74, 77, 101, 104,
107, 131, 134, 137 and 149. Policies at evaluation use zero exploration and
uniform tie-breaking among legal maximisers. Trader groups carry their own
market and social tables and frozen win register. Oracle targeting is off.
The replay uses the default Decoy environment, with ten paid actions, two
free focuses, no step cost and a 20-tick limit.

| Panel | Q Investigator source | MC Investigator source | Episodes |
|---|---|---|---:|
| study06 | new_03 at 500k, adaptive Q | — | 20,000 |
| repeat | Same as study06, new evaluation streams | — | 20,000 |
| 100k_Q | new_18, q_inv__q_trd_100k | new_17, mc_inv__q_trd | 80,000 |
| 100k_MC | new_17, q_inv__mc_trd | new_16 | 80,000 |
| 500k_Q | new_07 | new_18, mc_inv__q_trd_500k | 80,000 |

In the last three panels the suffix is the Trader learning rule. The two
Investigator policies each face both Trader groups from the same panel and seed.
The **traders_trained_with** column identifies the Investigator that trained
with that group. Within a panel, episode and seed, all four pairings restart
eight matching random streams. Policies may diverge after the shared start.
The first two panels use the original Study 06 stream convention. The repeat
offsets the environment seed by 200,000,000 and the agent seeds by 2,000,000.

## Reading the tables

Each record in **episodes.csv.gz** contains the panel, training seed, pairing,
zero-based episode number, seat roles, terminal outcome, Investigator reward,
accusation count, legal vote target just before the last action, accusation
proposed at two units, and the three contemporaneous market bins. Seat numbers
are 0–2. A target of -1 means absent. Bins are blank outside the trigger.
F, I and T denote Fraudster, Innocent and Trickster. X denotes timeout.
Roles are recorded after an episode ends and are used only for scoring.

**Table S1.** In the estimates, the first symbol of Q_MC denotes a Q Investigator
and the second denotes Traders trained with an MC Investigator. Within each
Trader learning rule, the two shared-opponent contrasts are MC_Q minus Q_Q
and MC_MC minus Q_MC. Their average is **common**. The diagonal difference
MC_MC minus Q_Q is **own**. Their difference, **partner_change**, describes
sensitivity to the mixture of partners at evaluation. Training histories
still differ. The paper's 19.91 pp estimate uses a separate evaluation.

**Figure S1.** For each matched comparison split F = VC into the midpoint
accuracy times the change in voting frequency and the midpoint voting frequency
times the change in accuracy. Average the terms within training seed before
computing intervals. The 100k estimates weight the two Trader rules equally.
At 500k only Q Traders are available. This is an arithmetic decomposition.

**Table S2 and Figure S2.** Whenever the original policy proposes an accusation
at two units, keep the original target, choose a uniform seat, or choose a seat
with the highest recorded market bin. Require a vote against that seat on the
next step. Apply the rule also to trajectories that would have voted anyway.
Outside this trigger all three policies retain the factual outcome. The
trigger cannot occur twice. Roles do not change, a vote costs one unit,
and no intervening reply can invalidate that vote. Thus the target alone
determines the terminal payoff. Average over eligible seats exactly, with
uniform weight for ties. Conditional accuracy is the ratio of expected
catches to votes within each seed. Reward is undiscounted per episode.

The original replay has 5,843 triggers and 3,534 averted timeouts. Changing
the target can also spoil a previously correct vote. The columns ending in
**gain_from_timeouts**, **gain_from_errors** and **lost_correct** are expected
counts and can be fractional. The last-unit check separately conditions on
timeouts with a legal vote. All 3,996 original timeouts qualified. In the
repeat, three of 3,905 timeouts had no legal vote. The two-unit analysis
includes all episodes in both samples.

Rates use percent, changes in rates use percentage points, and half-widths are
95% Student-t intervals over ten training seeds. The tables provide unadjusted
paired t and exact two-sided Wilcoxon signed-rank tests, sign counts and the
range of leave-one-seed-out means. A constant difference has no t-test.
These are exploratory comparisons in a single environment. Neither extra
evaluation episodes nor resampled streams constitute new training seeds.
