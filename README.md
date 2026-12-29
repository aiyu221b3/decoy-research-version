# Decoy

**When Accusations Crowd Out Decisions in Multi-Agent Reinforcement Learning**

[Ayushi Bhattacharya · alphaXiv preprint](https://www.alphaxiv.org/abs/2612.decoy-marl) · [28 diagnostic graphs](manuscript/figures/diagnostics/README.md) · [Formula guide](manuscript/figures/diagnostics/metrics.md) · [Experiment guide](MANIFEST.md) · [Supplement](manuscript/supplement/frozen_checks.pdf)

An Investigator has ten budget units to identify a Fraudster among three Traders. An accusation elicits a reply and sets the only legal vote target. A final accusation can reveal something useful and leave the Investigator unable to vote.

[![The game, observation representation, learning loop and experiments](manuscript/figures/paper/inter/paper_fig00_overview.png)](manuscript/figures/paper/inter/paper_fig00_overview.pdf)

## Explore the figures

The [six paper figures](manuscript/figures/paper/README.md) give the main results. The [diagnostic gallery](manuscript/figures/diagnostics/README.md) adds 28 graphs with short explanations, links to the underlying runs and a [guide to the equations](manuscript/figures/diagnostics/metrics.md). You can also [download all 28 graphs in one PDF](manuscript/figures/diagnostics/decoy_diagnostics.pdf).

| Start with a question | Graphs |
|---|---|
| Where do the ten budget units go? | [Action transitions and timeouts](manuscript/figures/diagnostics/README.md#figure-10) |
| Is a familiar Trader group harder to play against? | [All 100 pairings](manuscript/figures/diagnostics/README.md#figure-05) |
| When can the register first advise the Trickster? | [Win register traces](manuscript/figures/diagnostics/README.md#figure-17) |
| What changes when the Investigator learns from full returns? | [Learning-rule comparison](manuscript/figures/diagnostics/README.md#figure-25) · [Detection decomposition](manuscript/figures/diagnostics/metrics.md#learner-crossover) |

## Reproduce the results

Run from the repository root. The tested setup uses Python 3.11 on Linux. The training and budget scripts use POSIX multiprocessing. Use Linux or WSL for the complete workflow.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce.py check
```

The last command includes pytest, environment and action checks, a verification of both main tables, paired comparisons, and a reconstruction of the supplementary estimates from 280,000 archived evaluation episodes. It uses the small results in this repository. No model downloads are required.

| Command | Purpose |
|---|---|
| `python scripts/reproduce.py smoke` | Run all 18 short experiments from scratch, then compare the budget implementation with the reference learners. |
| `python scripts/reproduce.py figures` | Regenerate all six paper figures under `build/figures/inter/` using the bundled data and static Inter fonts. |
| `python scripts/reproduce.py gallery` | Rebuild the 28 diagnostic graphs, Markdown gallery and combined PDF in `build/figures/diagnostics/`. |
| `python scripts/reproduce.py paper` | Regenerate the paper figures and compile the standalone supplement. 
| `python scripts/reproduce.py train --workers 4` | Run the full experiments and budget ablation in `build/training/`. |
| `python scripts/reproduce.py studies --workers 4` | Analyse the newly trained policies, run the replays and verify the regenerated results. |

The PDF build requires `latexmk`, pdfLaTeX, and a TeX installation with Libertinus, Inter and TikZ. The other commands need only the Python dependencies. Full training uses millions of episodes and several GB of disk. See [the run order and restart instructions](MANIFEST.md) before starting.

## Reading the results

The Investigator learns from noisy market signals and replies using tabular action values. The table records performance after 500,000 training episodes. Each entry is a ten-seed mean and 95% Student-t interval half-width in percent.

| Investigator and Traders | Fraudster caught | Timeout | Correct among votes |
|---|---:|---:|---:|
| Joint Q-learning, adaptive Investigator step size | 74.64 ± 2.65 | 19.56 ± 2.51 | 92.76 ± 0.71 |
| Fresh Q Investigator against frozen joint Traders | 90.79 ± 1.33 | 6.00 ± 1.09 | 96.58 ± 0.46 |
| Joint constant-step Monte Carlo Investigator and Q Traders | 94.62 ± 0.87 | 2.47 ± 0.20 | 97.02 ± 0.75 |

Per seed, the catch rate equals the voting rate times the fraction correct among votes. Compute that product before averaging across seeds. The 500k runs have different training histories, and Fraudster concealment also changes. [Table 1](manuscript/tables/table1_main_500k.tex) gives the remaining comparisons.

In the [matched 100k crossover](manuscript/tables/table2_crossover_100k.tex), switching the Investigator to Monte Carlo increased detection by 19.91 percentage points, averaged over the two Trader learning rules. More frequent voting accounted for 13.57 points with the default clipped budget. With the [exact budget](results/new_runs/c_budget_100k/c_contrasts.csv), the gain was 9.39 points, of which 2.23 came from more frequent voting. This decomposition describes how the rates changed. Several properties of the learning rule changed together.

## Repository map

- [decoy/](decoy/) contains the environment, observation keys, learners, runners and win register.
- [experiments_new/](experiments_new/) contains the numbered training and evaluation scripts. The experiment IDs match the CSV paths.
- [results/new_runs/](results/new_runs/) contains seed-level results, cross-play matrices and summaries.
- [results/deep_studies/](results/deep_studies/) contains the analyses, budget timing checks and frozen-policy replays.
- [scripts/](scripts/) contains analysis, verification, plotting and reproduction commands.
- [tests/](tests/) checks the implementation and published results.
- [manuscript/](manuscript/) contains the tables, figures, bibliography and supplementary checks.

## Citation

```bibtex
@misc{bhattacharya2026decoy,
  author = {Bhattacharya, Ayushi},
  title  = {Decoy: When Accusations Crowd Out Decisions in Multi-Agent Reinforcement Learning},
  year   = {2026},
  howpublished = {alphaXiv preprint},
  url    = {https://www.alphaxiv.org/abs/2612.decoy-marl}
}
```

The project code is distributed under the [MIT licence](LICENSE). The [Inter fonts](manuscript/fonts/inter_static/OFL.txt) and [bibliography style](manuscript/decoynat.bst) carry their own licence notices.

## Credits

GPT 6.3 Astra for cleaning up the mess to make the repo navigable (removing extra unnecessary tests) which did not end up concerning the paper & writing the repo guides.
