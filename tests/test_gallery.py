import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from scripts.plots import gallery_part1_core_and_metagame as core
from scripts.plots import gallery_part2_ablations_traces_and_stats as controls
from scripts.plots import gallery_part3_extensions as extensions
from scripts.plots.paper_style import rounded


def data(run):
    pattern = "*_pairs.csv" if run == 5 else "*_per_seed.csv"
    path, = core.RUNS.glob(f"new_{run:02}_*/**/{pattern}")
    return pd.read_csv(path)


@pytest.fixture
def plot(monkeypatch):
    figures = []

    def capture(fig, folder, name):
        figures.append(fig)

    for module in (core, controls, extensions):
        monkeypatch.setattr(module, "save_dual", capture)

    def draw(builder, *args):
        builder(*args)
        return figures[-1].axes

    yield draw
    for fig in figures:
        plt.close(fig)


def test_gallery_rounding():
    assert rounded(76.205) == "76.21"
    assert rounded(-0.125, signed=True) == "-0.13"
    assert rounded(-0.0001, signed=True) == "0.00"


def test_pool_gaps_reference_plotted_joint_run(plot):
    quantised = pd.read_csv(core.DEEP / "study_04_quantized_bayes_per_seed.csv")
    args = [data(run) for run in (1, 3, 4, 5, 10)]
    _, ax = plot(core.fig02_exploitability_staircase_raincloud, *args, quantised)
    curves = [line.get_ydata() for line in ax.lines if len(line.get_xdata()) == 3]
    assert len(curves) == 10
    means = np.mean(curves, axis=0)
    np.testing.assert_allclose(means, [74.637, 83.928, 90.792], atol=1e-10)
    labels = [text.get_text().splitlines()[0] for text in ax.texts]
    for delta in np.diff(means):
        assert f"{delta:+.2f} pp" in labels


def test_register_off_uses_base_payoff():
    off = data(6)
    expected = (-3 * off.fraudster_catch_rate + 5 * off.innocent_catch_rate
                - 10 * off.trickster_catch_rate + off.timeout_rate)
    np.testing.assert_allclose(off.trick_rew, expected, rtol=0, atol=1e-12)


def test_timeout_grid_range(plot):
    anova = json.loads((core.DEEP / "study_01_anova_new08.json").read_text())
    _, grid, chart, *_ = plot(controls.fig18_reward_x_epsilon_grid, data(8), anova)
    rates = grid.images[0].get_array()
    assert rates.shape == (4, 2)
    assert f"{rates.min():.2f}–{rates.max():.2f}%" in chart.get_title()


def test_all_focus_samples_visible(plot):
    d9 = data(9)
    _, ax, _ = plot(controls.fig19_dynamics_ablation, d9)
    low, high = ax.get_ylim()
    assert d9[d9.checkpoint == 100000].mean_focuses.between(low, high).all()


def test_training_bins_end_at_logged_episodes(plot):
    stats = pd.read_csv(core.DEEP / "study_03_plateau_oscillations_detrended.csv")
    bins = pd.read_csv(core.ROOT / "results/figure_data/catch_rates.csv")
    ax, *_ = plot(controls.fig23_plateau_oscillations_and_training_bins, stats, bins)
    for line in ax.lines:
        np.testing.assert_array_equal(line.get_xdata(), np.arange(401, 501))


def test_single_seed_concealment_marker(plot):
    d14 = data(14)
    _, ax, _ = plot(extensions.fig26_coadapt_vs_online_bayes, data(9), d14, data(17))
    seed = d14[(d14.condition == "vs_bayes_3bin_seq") & (d14.checkpoint == 100000) & (d14.seed == 137)]
    marker, = ax.collections
    np.testing.assert_allclose(marker.get_offsets(), [[3, 100 * seed.mrk_FRAUDSTER_CONCEAL.item()]])


def test_unilateral_concealment_endpoints(plot):
    d3, d15 = data(3), data(15)
    _, _, ax = plot(extensions.fig27_reverse_br_asymmetric_exploitability, d3, data(4), d15)
    before = 100 * d3[d3.checkpoint == 500000].mrk_FRAUDSTER_CONCEAL.mean()
    after = 100 * d15[d15.checkpoint == 250000].mrk_FRAUDSTER_CONCEAL.mean()
    assert any(f"{before:.2f}% to {after:.2f}%" in text.get_text() for text in ax.texts)
