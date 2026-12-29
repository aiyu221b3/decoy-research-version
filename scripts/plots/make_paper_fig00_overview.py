from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.plots import make_paper_figures as mpf

PAL = mpf.PAL
OUT_DIR = mpf.OUT_DIR

FIG_W, FIG_H = 7.0, 4.05
ASPECT = FIG_W / FIG_H

TINT = {
    "plum_bg":   "#F6F3FB",
    "plum_hdr":  "#ECE5F6",
    "plum_bdr":  "#D7CCE8",
    "plum_dark": "#4B3370",
    "rose_bg":   "#FBF4F6",
    "rose_hdr":  "#F5E4EA",
    "rose_bdr":  "#E5C4D0",
    "rose_dark": "#8C2B4B",
    "teal_bg":   "#F2F9FA",
    "teal_hdr":  "#E2F1F4",
    "teal_bdr":  "#C0DEE4",
    "teal_dark": "#135966",
    "amber_bg":  "#FCF7F0",
    "amber_bdr": "#E9D2B5",
    "amber_dark":"#8F5616",
    "slate_bg":  "#F5F4F7",
    "slate_bdr": "#D8D4E0",
    "card_bg":   "#FFFFFF",
}


def extract_live_metrics():
    d = mpf.load_all_data()
    d3, d4, d16, d17, d18 = d["d3"], d["d4"], d["d16"], d["d17"], d["d18"]

    d18_mc = d18[d18["condition"] == "mc_inv__q_trd_500k"]
    d18_qq = d18[(d18["condition"] == "q_inv__q_trd_100k") & (d18["checkpoint"] == 100000)]
    d17_mq = d17[(d17["condition"] == "mc_inv__q_trd") & (d17["checkpoint"] == 100000)]
    d17_qm = d17[(d17["condition"] == "q_inv__mc_trd") & (d17["checkpoint"] == 100000)]
    d16_mm = d16[d16["checkpoint"] == 100000]

    ckpts = [10000, 25000, 50000, 100000, 250000, 500000]
    q_m, q_ci, mc_m, mc_ci = [], [], [], []
    for ck in ckpts:
        m, ci = mpf.mean_ci95(100.0 * mpf.seed_vec(d3[d3["checkpoint"] == ck], "fraudster_catch_rate"))
        q_m.append(m); q_ci.append(ci)
        m2, ci2 = mpf.mean_ci95(100.0 * mpf.seed_vec(d18_mc[d18_mc["checkpoint"] == ck], "fraudster_catch_rate"))
        mc_m.append(m2); mc_ci.append(ci2)

    fbr_500, _ = mpf.mean_ci95(100.0 * mpf.seed_vec(d4[d4["checkpoint"] == 500000], "fraudster_catch_rate"))
    q_to_500, q_to_ci = mpf.mean_ci95(100.0 * mpf.seed_vec(d3[d3["checkpoint"] == 500000], "timeout_rate"))
    mc_to_500, mc_to_ci = mpf.mean_ci95(100.0 * mpf.seed_vec(d18_mc[d18_mc["checkpoint"] == 500000], "timeout_rate"))

    q_acc_500, _ = mpf.mean_ci95(mpf.seed_vec(d3[d3["checkpoint"] == 500000], "mean_accusations"))
    mc_acc_500, _ = mpf.mean_ci95(mpf.seed_vec(d18_mc[d18_mc["checkpoint"] == 500000], "mean_accusations"))

    qq = 100.0 * mpf.seed_vec(d18_qq, "fraudster_catch_rate")
    qm = 100.0 * mpf.seed_vec(d17_qm, "fraudster_catch_rate")
    mq = 100.0 * mpf.seed_vec(d17_mq, "fraudster_catch_rate")
    mm = 100.0 * mpf.seed_vec(d16_mm, "fraudster_catch_rate")
    main_eff, _ = mpf.mean_ci95(0.5 * (mq + mm) - 0.5 * (qq + qm))

    assert abs(q_m[-1] - 74.64) < 0.05, f"Joint Q 500k F mismatch: {q_m[-1]:.4f}"
    assert abs(mc_m[-1] - 94.62) < 0.05, f"Joint MC/Q 500k F mismatch: {mc_m[-1]:.4f}"
    assert abs(q_to_500 - 19.56) < 0.05, f"Joint Q 500k TO mismatch: {q_to_500:.4f}"
    assert abs(mc_to_500 - 2.47) < 0.05, f"Joint MC/Q 500k TO mismatch: {mc_to_500:.4f}"
    assert abs(fbr_500 - 90.79) < 0.05, f"Fresh BR 500k F mismatch: {fbr_500:.4f}"
    assert abs(q_acc_500 - 5.50) < 0.05, f"Joint Q 500k ACC/ep mismatch: {q_acc_500:.4f}"
    assert abs(mc_acc_500 - 1.67) < 0.05, f"Joint MC/Q 500k ACC/ep mismatch: {mc_acc_500:.4f}"
    assert abs(main_eff - 19.91) < 0.05, f"2x2 main effect mismatch: {main_eff:.4f}"

    return {
        "ckpts": ckpts,
        "q_m": np.array(q_m), "q_ci": np.array(q_ci),
        "mc_m": np.array(mc_m), "mc_ci": np.array(mc_ci),
        "fbr_500": fbr_500,
        "q_f_500": q_m[-1], "q_f_ci": q_ci[-1],
        "mc_f_500": mc_m[-1], "mc_f_ci": mc_ci[-1],
        "q_to_500": q_to_500, "q_to_ci": q_to_ci,
        "mc_to_500": mc_to_500, "mc_to_ci": mc_to_ci,
        "q_acc_500": q_acc_500, "mc_acc_500": mc_acc_500,
        "main_eff": main_eff,
    }


def rbox(ax, x, y, w, h, fc="white", ec=PAL["rule"], lw=0.75, rad=0.012, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1, p2, color=PAL["muted"], lw=0.95, ls="-", ms=7.4, zorder=5):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=0.44,head_width=0.25",
        color=color, linewidth=lw, linestyle=ls,
        mutation_scale=ms, shrinkA=0.0, shrinkB=0.0,
        capstyle="round", joinstyle="round", zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def u_return_arrow(ax, x_start, x_end, y_top, y_bot, color, lw=0.95, dashed=True, ms=7.4, zorder=5):
    ry = min(0.0085, 0.42 * (y_top - y_bot))
    rx = ry / ASPECT
    t1 = np.linspace(0.0, -0.5 * np.pi, 16)
    t2 = np.linspace(-0.5 * np.pi, -np.pi, 16)

    xs = np.concatenate([
        [x_start, x_start],
        (x_start - rx) + rx * np.cos(t1),
        (x_end + rx) + rx * np.cos(t2),
        [x_end],
    ])
    ys = np.concatenate([
        [y_top, y_bot + ry],
        (y_bot + ry) + ry * np.sin(t1),
        (y_bot + ry) + ry * np.sin(t2),
        [y_top - 0.009],
    ])
    ls = (0, (3.0, 2.0)) if dashed else "-"
    ax.plot(xs, ys, color=color, lw=lw, linestyle=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    arrow(ax, (x_end, y_top - 0.010), (x_end, y_top), color=color, lw=lw, ls="-", ms=ms, zorder=zorder + 1)


def c_self_loop(ax, x_edge, y_top, y_bot, x_out, color, lw=1.00, ms=7.2, zorder=5):
    y_mid = 0.5 * (y_top + y_bot)
    ry = 0.5 * (y_top - y_bot)
    rx = ry / ASPECT
    cx = x_out - rx
    theta = np.linspace(0.5 * np.pi, -0.5 * np.pi, 36)

    xs = np.concatenate([[x_edge], cx + rx * np.cos(theta), [x_edge + 0.006]])
    ys = np.concatenate([[y_top],  y_mid + ry * np.sin(theta), [y_bot]])
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    arrow(ax, (x_edge + 0.007, y_bot), (x_edge, y_bot), color=color, lw=lw, ls="-", ms=ms, zorder=zorder + 1)


def icon_lens(ax, cx, cy, r, color):
    sx = 1.0 / ASPECT
    t = np.linspace(0, 2 * np.pi, 48)
    ax.plot(cx - 0.14 * r * sx + 0.62 * r * sx * np.cos(t),
            cy + 0.14 * r + 0.62 * r * np.sin(t),
            color=color, lw=1.25, zorder=6)
    ax.plot([cx + 0.28 * r * sx, cx + 0.80 * r * sx],
            [cy - 0.28 * r, cy - 0.80 * r],
            color=color, lw=1.50, solid_capstyle="round", zorder=6)
    ax.scatter([cx - 0.14 * r * sx], [cy + 0.14 * r], s=5.0, color=color, zorder=6)


def icon_wave(ax, cx, cy, w, h, color):
    xs = np.linspace(cx - w / 2, cx + w / 2, 7)
    ys = cy + np.array([0.0, 0.15, -0.35, 0.55, -0.20, 0.10, 0.0]) * h
    ax.plot(xs, ys, color=color, lw=1.20, solid_capstyle="round", solid_joinstyle="round", zorder=6)


def icon_fork(ax, cx, cy, w, h, color):
    ax.plot([cx - w * 0.45, cx], [cy, cy], color=color, lw=1.15, zorder=6)
    ax.plot([cx, cx + w * 0.42], [cy, cy + h * 0.36], color=color, lw=1.15, zorder=6)
    ax.plot([cx, cx + w * 0.42], [cy, cy - h * 0.36], color=color, lw=1.15, ls="--", zorder=6)
    ax.scatter([cx + w * 0.42, cx + w * 0.42], [cy + h * 0.36, cy - h * 0.36], s=5.5, color=color, zorder=6)


def icon_shield(ax, cx, cy, w, h, color):
    pts = [
        (cx, cy + h * 0.48),
        (cx + w * 0.42, cy + h * 0.26),
        (cx + w * 0.34, cy - h * 0.22),
        (cx, cy - h * 0.50),
        (cx - w * 0.34, cy - h * 0.22),
        (cx - w * 0.42, cy + h * 0.26),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor="none", edgecolor=color, lw=1.15, zorder=6))
    ax.plot([cx - w * 0.15, cx - w * 0.02, cx + w * 0.19],
            [cy - h * 0.02, cy - h * 0.15, cy + h * 0.13], color=color, lw=1.05, zorder=6)


def icon_waterfall(ax, cx, cy, w, h, color):
    bw = w * 0.24
    for i, (yo, bh) in enumerate([(0.05, 0.42), (-0.15, 0.34), (-0.42, 0.30)]):
        ax.add_patch(Rectangle((cx - w * 0.45 + i * w * 0.32, cy + yo * h), bw, bh * h,
                               facecolor=color, alpha=0.35 + 0.25 * i, edgecolor=color, lw=0.75, zorder=6))


def icon_grid(ax, cx, cy, h, color):
    w = h / ASPECT
    cw, ch = w / 3.0, h / 3.0
    for r in range(3):
        for c in range(3):
            a = 0.80 if r == c else 0.18
            ax.add_patch(Rectangle((cx - w / 2 + c * cw, cy - h / 2 + r * ch), cw * 0.84, ch * 0.84,
                                   facecolor=color, alpha=a, edgecolor=color, lw=0.55, zorder=6))


def icon_loop(ax, cx, cy, h, color):
    ry = 0.44 * h
    rx = ry / ASPECT
    t_end = 0.22 * np.pi
    t = np.linspace(t_end, 1.82 * np.pi, 40)
    ax.plot(cx + rx * np.cos(t), cy + ry * np.sin(t), color=color, lw=1.25, solid_capstyle="round", zorder=6)
    tip_x = cx + rx * np.cos(t_end)
    tip_y = cy + ry * np.sin(t_end)
    tail_x = cx + rx * np.cos(t_end + 0.22)
    tail_y = cy + ry * np.sin(t_end + 0.22)
    arrow(ax, (tail_x, tail_y), (tip_x, tip_y), color=color, lw=1.1, ms=6.2, zorder=7)


def icon_crossover(ax, cx, cy, w, h, color):
    ax.plot([cx - w * 0.40, cx + w * 0.40], [cy - h * 0.25, cy + h * 0.35], color=color, lw=1.3, zorder=6)
    ax.plot([cx - w * 0.40, cx + w * 0.40], [cy + h * 0.20, cy - h * 0.32], color=PAL["rose"], lw=1.1, ls="--", zorder=6)
    ax.scatter([cx - w * 0.40, cx + w * 0.40], [cy - h * 0.25, cy + h * 0.35], s=8, color=color, zorder=7)


def build_fig00():
    mpf.configure_inter_style()
    m = extract_live_metrics()

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    cards = [
        (0.010, 0.312, TINT["plum_hdr"], TINT["plum_bdr"], TINT["plum_dark"], "1. Decoy Hidden-Role Game"),
        (0.336, 0.326, TINT["rose_hdr"], TINT["rose_bdr"], TINT["rose_dark"], "2. Budget Aliasing & Learning Rules"),
        (0.676, 0.314, TINT["teal_hdr"], TINT["teal_bdr"], TINT["teal_dark"], "3. 500k Lift & Study Suite"),
    ]
    for cx, cw, hdr_fc, bdr_ec, hdr_tc, title in cards:
        rbox(ax, cx, 0.014, cw, 0.972, fc=TINT["card_bg"], ec=bdr_ec, lw=0.95, rad=0.016, zorder=1)
        rbox(ax, cx + 0.010, 0.916, cw - 0.020, 0.056, fc=hdr_fc, ec="none", lw=0.0, rad=0.010, zorder=2)
        ax.text(cx + cw / 2, 0.944, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=hdr_tc, zorder=3)

    ax.text(0.166, 0.892, "4 Asymmetric Tabular Agents", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["ink"], zorder=3)

    rbox(ax, 0.024, 0.688, 0.104, 0.175, fc=TINT["teal_bg"], ec=TINT["teal_bdr"], lw=0.80, rad=0.010, zorder=2)
    icon_lens(ax, 0.076, 0.828, 0.026, PAL["teal"])
    ax.text(0.076, 0.778, "Investigator", ha="center", va="center", fontsize=6.9, fontweight="bold", color=TINT["teal_dark"], zorder=4)
    ax.text(0.076, 0.728, "1 learner\nfinds Fraudster", ha="center", va="center", fontsize=6.1, color=PAL["muted"], linespacing=1.18, zorder=4)

    arrow(ax, (0.132, 0.793), (0.163, 0.793), color=PAL["teal"], lw=0.95, ms=7.2)
    arrow(ax, (0.163, 0.757), (0.132, 0.757), color=PAL["plum"], lw=0.95, ms=7.2)
    ax.text(0.1475, 0.814, "act", ha="center", va="center", fontsize=6.2, fontweight="bold", color=PAL["teal"])
    ax.text(0.1475, 0.735, "obs", ha="center", va="center", fontsize=6.2, fontweight="bold", color=PAL["plum"])

    traders = [
        (0.810, "Fraudster", "Profit vs. stealth", TINT["rose_bg"], TINT["rose_bdr"], TINT["rose_dark"], PAL["rose"], "wave"),
        (0.749, "Trickster", "Social decoy",       TINT["amber_bg"], TINT["amber_bdr"], TINT["amber_dark"], PAL["amber"], "fork"),
        (0.688, "Innocent",  "Avoids suspicion",     TINT["slate_bg"], TINT["slate_bdr"], PAL["ink"], PAL["slate"], "shield"),
    ]
    for ty, rname, rsub, bg, ec, tc, ic, kind in traders:
        rbox(ax, 0.167, ty, 0.141, 0.053, fc=bg, ec=ec, lw=0.72, rad=0.008, zorder=2)
        if kind == "wave":
            icon_wave(ax, 0.181, ty + 0.0265, 0.017, 0.024, ic)
        elif kind == "fork":
            icon_fork(ax, 0.181, ty + 0.0265, 0.017, 0.024, ic)
        else:
            icon_shield(ax, 0.181, ty + 0.0265, 0.016, 0.026, ic)
        ax.text(0.197, ty + 0.036, rname, ha="left", va="center", fontsize=6.9, fontweight="bold", color=tc, zorder=4)
        ax.text(0.197, ty + 0.0145, rsub,  ha="left", va="center", fontsize=6.2, color=PAL["muted"], zorder=4)

    rbox(ax, 0.024, 0.495, 0.284, 0.168, fc=TINT["plum_bg"], ec=TINT["plum_bdr"], lw=0.75, rad=0.010, zorder=2)
    ax.text(0.166, 0.642, "Dual Observation Channels", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=TINT["plum_dark"], zorder=4)

    rbox(ax, 0.033, 0.510, 0.130, 0.110, fc="white", ec=PAL["rule"], lw=0.65, rad=0.007, zorder=3)
    ax.text(0.098, 0.602, "Market (OU)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=PAL["ink"], zorder=4)
    for yb in (0.556, 0.580):
        ax.plot([0.042, 0.154], [yb, yb], color=PAL["rule"], lw=0.65, ls=":", zorder=4)
    ou_x = np.linspace(0.044, 0.152, 11)
    ou_y = np.array([0.566, 0.573, 0.569, 0.585, 0.578, 0.562, 0.548, 0.558, 0.574, 0.587, 0.581])
    ax.plot(ou_x, ou_y, color=PAL["plum"], lw=1.15, zorder=5)
    ax.text(0.098, 0.525, "3 bins (±0.4)", ha="center", va="center", fontsize=6.2, color=PAL["muted"], zorder=4)

    rbox(ax, 0.171, 0.510, 0.128, 0.110, fc="white", ec=PAL["rule"], lw=0.65, rad=0.007, zorder=3)
    ax.text(0.235, 0.602, "Social Channel", ha="center", va="center", fontsize=6.6, fontweight="bold", color=PAL["ink"], zorder=4)
    for dx, col, lbl in [
        (-0.042, PAL["slate_mid"], "N"),
        (-0.014, PAL["teal"],      "D"),
        ( 0.014, PAL["rose"],      "A"),
        ( 0.042, PAL["amber"],     "S"),
    ]:
        rbox(ax, 0.235 + dx - 0.011, 0.552, 0.022, 0.030, fc=col, ec="none", rad=0.004, zorder=4)
        ax.text(0.235 + dx, 0.567, lbl, ha="center", va="center", fontsize=6.0, fontweight="bold", color="white", zorder=5)
    ax.text(0.235, 0.525, "Last reply type + target", ha="center", va="center", fontsize=5.8, color=PAL["muted"], zorder=4)

    ax.text(0.166, 0.468, "Episode Loop (T ≤ 20, b ≤ 10)", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=PAL["ink"], zorder=3)

    steps = [
        (0.024, 0.080, "OBSERVE /\nFOCUS",  TINT["teal_bg"], TINT["teal_bdr"], TINT["teal_dark"]),
        (0.128, 0.076, "ACCUSE\n(probe)",   TINT["rose_bg"], TINT["rose_bdr"], TINT["rose_dark"]),
        (0.228, 0.080, "VOTE\n(terminal)",  TINT["plum_bg"], TINT["plum_bdr"], TINT["plum_dark"]),
    ]
    for sx, sw, slbl, sfc, sec, stc in steps:
        rbox(ax, sx, 0.368, sw, 0.080, fc=sfc, ec=sec, lw=0.75, rad=0.009, zorder=3)
        ax.text(sx + sw / 2, 0.408, slbl, ha="center", va="center", fontsize=6.0, fontweight="bold",
                color=stc, linespacing=1.18, zorder=4)
    arrow(ax, (0.106, 0.408), (0.126, 0.408), color=PAL["muted"], lw=0.90, ls="--", ms=7.0)
    arrow(ax, (0.206, 0.408), (0.226, 0.408), color=PAL["muted"], lw=0.95, ms=7.2)
    u_return_arrow(ax, x_start=0.184, x_end=0.148, y_top=0.365, y_bot=0.343, color=TINT["rose_dark"], lw=0.90, dashed=False, ms=6.6)
    u_return_arrow(ax, x_start=0.166, x_end=0.064, y_top=0.365, y_bot=0.326, color=PAL["rose"], lw=0.85, dashed=True, ms=6.8)

    ax.text(0.166, 0.302, "No vote by b = 0 or T = 20  →  Timeout", ha="center", va="center",
            fontsize=6.1, color=PAL["muted"], zorder=4)

    ax.plot([0.024, 0.308], [0.275, 0.275], color=PAL["rule"], lw=0.65, zorder=2)
    ax.text(0.166, 0.252, "Controlled Tabular Benchmark", ha="center", va="center",
            fontsize=7.1, fontweight="bold", color=PAL["ink"], zorder=3)
    specs = [
        (0.024, 0.140, "10 Fixed Seeds", "Seeds 71–149",    TINT["plum_bg"], TINT["plum_bdr"]),
        (0.171, 0.140, "500k Episodes",  "6 checkpoints",   TINT["teal_bg"], TINT["teal_bdr"]),
        (0.024, 0.036, "15-Field Inv. Key", "Tabular values", TINT["slate_bg"], TINT["slate_bdr"]),
        (0.171, 0.036, "5k–10k Greedy Eval","Paired tests",    TINT["amber_bg"], TINT["amber_bdr"]),
    ]
    for sx, sy, s1, s2, sfc, sec in specs:
        rbox(ax, sx, sy, 0.137, 0.088, fc=sfc, ec=sec, lw=0.68, rad=0.008, zorder=2)
        ax.text(sx + 0.0685, sy + 0.058, s1, ha="center", va="center", fontsize=6.7, fontweight="bold", color=PAL["ink"], zorder=4)
        ax.text(sx + 0.0685, sy + 0.024, s2, ha="center", va="center", fontsize=6.2, color=PAL["muted"], zorder=4)

    rbox(ax, 0.348, 0.545, 0.302, 0.352, fc=TINT["rose_bg"], ec=TINT["rose_bdr"], lw=0.85, rad=0.012, zorder=2)
    ax.text(0.499, 0.874, "Aliased Budget Key: min(b, 3)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=TINT["rose_dark"], zorder=4)
    ax.text(0.499, 0.840, "Budgets 3–10 share one budget code", ha="center", va="center",
            fontsize=6.3, color=PAL["muted"], zorder=4)

    ax.plot([0.499, 0.499], [0.558, 0.818], color=TINT["rose_bdr"], lw=0.75, ls=":", zorder=3)

    ax.text(0.4235, 0.802, "TD(0) Q-Learning", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=TINT["rose_dark"], zorder=4)

    pill_cx = 0.413
    pill_w = 0.082
    pill_x = pill_cx - pill_w / 2.0
    chip_xs = [0.373, 0.413, 0.453]
    for bx, bl in zip(chip_xs, ["b=10", "b=6", "b=3"]):
        rbox(ax, bx - 0.017, 0.746, 0.034, 0.032, fc="white", ec=TINT["rose_bdr"], lw=0.65, rad=0.005, zorder=3)
        ax.text(bx, 0.762, bl, ha="center", va="center", fontsize=6.0, color=PAL["ink"], zorder=4)
        ax.plot([bx, bx], [0.745, 0.727], color=PAL["rose_light"], lw=0.90, solid_capstyle="round", zorder=4)

    ax.plot([chip_xs[0], chip_xs[-1]], [0.727, 0.727], color=PAL["rose_light"], lw=0.90, solid_capstyle="round", zorder=4)
    arrow(ax, (pill_cx, 0.727), (pill_cx, 0.703), color=PAL["rose"], lw=0.95, ms=7.2, zorder=5)

    rbox(ax, pill_x, 0.656, pill_w, 0.044, fc=PAL["rose"], ec="none", rad=0.008, zorder=4)
    ax.text(pill_cx, 0.678, "s(min(b,3))", ha="center", va="center", fontsize=6.3, fontweight="bold", color="white", zorder=5)

    c_self_loop(ax, x_edge=0.456, y_top=0.688, y_bot=0.668, x_out=0.478, color=TINT["rose_dark"], lw=1.00, ms=7.0, zorder=5)

    ax.text(0.4235, 0.614, "Max-Q backup /\nre-accusation", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=TINT["rose_dark"], linespacing=1.18, zorder=5)
    ax.text(0.4235, 0.568, f"Self-play TO: {mpf.fmt_half_up(m['q_to_500'], 1)}%", ha="center", va="center",
            fontsize=6.3, color=PAL["muted"], zorder=5)

    ax.text(0.5745, 0.802, "Const.-α MC", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=TINT["teal_dark"], zorder=4)

    rbox(ax, 0.514, 0.700, 0.044, 0.044, fc="white", ec=PAL["teal"], lw=0.85, rad=0.008, zorder=4)
    ax.text(0.536, 0.722, "s(3)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=TINT["teal_dark"], zorder=5)

    rbox(ax, 0.591, 0.700, 0.044, 0.044, fc=PAL["teal"], ec="none", rad=0.008, zorder=4)
    ax.text(0.613, 0.722, "$G_t$", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", zorder=5)

    ax.text(0.5745, 0.764, "rollout", ha="center", va="center", fontsize=6.0, color=PAL["muted"], zorder=5)
    arrow(ax, (0.560, 0.722), (0.589, 0.722), color=PAL["ink"], lw=0.95, ms=7.2, zorder=5)
    u_return_arrow(ax, x_start=0.613, x_end=0.536, y_top=0.697, y_bot=0.668, color=PAL["teal"], lw=1.00, dashed=True, ms=7.2, zorder=5)

    ax.text(0.5745, 0.614, "Discounted return\nupdate (no max Q)", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color=TINT["teal_dark"], linespacing=1.18, zorder=5)
    ax.text(0.5745, 0.568, f"Self-play TO: {mpf.fmt_half_up(m['mc_to_500'], 1)}%", ha="center", va="center",
            fontsize=6.3, color=TINT["teal_dark"], zorder=5)

    ax.text(0.499, 0.514, "Co-Training Catch Rate (10k–500k)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["ink"], zorder=3)

    ax_lc = fig.add_axes([0.404, 0.118, 0.238, 0.314])
    mpf.clean_ax(ax_lc, grid_axis="y")
    xs = np.log10(m["ckpts"])

    ax_lc.axhline(m["fbr_500"], color=PAL["slate"], ls="--", lw=0.95, zorder=2)
    ax_lc.text(xs[0] + 0.03, m["fbr_500"] + 2.1, f"Fresh BR ({mpf.fmt_half_up(m['fbr_500'], 1)}%)",
               fontsize=6.3, color=PAL["slate"], va="bottom", ha="left")

    ax_lc.fill_between(xs, m["mc_m"] - m["mc_ci"], m["mc_m"] + m["mc_ci"], color=PAL["teal"], alpha=0.16, lw=0)
    ax_lc.plot(xs, m["mc_m"], color=PAL["teal"], lw=1.65, marker="o", ms=3.5, mfc=PAL["teal"], zorder=4)

    ax_lc.fill_between(xs, m["q_m"] - m["q_ci"], m["q_m"] + m["q_ci"], color=PAL["rose"], alpha=0.14, lw=0)
    ax_lc.plot(xs, m["q_m"], color=PAL["rose"], lw=1.45, ls=":", marker="D", ms=3.2, mfc=PAL["rose"], zorder=3)

    ax_lc.text(xs[-1] + 0.02, m["mc_m"][-1] + 2.2, f"{mpf.fmt_half_up(m['mc_m'][-1], 1)}%",
               fontsize=6.8, fontweight="bold", color=PAL["teal"], ha="right", va="bottom")
    ax_lc.text(xs[-1] + 0.02, m["q_m"][-1] - 3.2, f"{mpf.fmt_half_up(m['q_m'][-1], 1)}%",
               fontsize=6.8, fontweight="bold", color=PAL["rose"], ha="right", va="top")

    ax_lc.set_xlim(np.log10(8500), np.log10(600000))
    ax_lc.set_ylim(54, 104)
    ax_lc.set_xticks([np.log10(10000), np.log10(100000), np.log10(500000)])
    ax_lc.set_xticklabels(["10k", "100k", "500k"], fontsize=6.5)
    ax_lc.set_yticks([60, 75, 90])
    ax_lc.tick_params(axis="y", labelsize=6.5)
    ax_lc.set_ylabel("Catch F (%)", fontsize=6.8, labelpad=2.5)
    ax_lc.set_xlabel("Training episodes (log scale)", fontsize=6.6, labelpad=2.5)

    h_lc = [
        Line2D([0], [0], color=PAL["teal"], lw=1.55, marker="o", ms=3.2),
        Line2D([0], [0], color=PAL["rose"], lw=1.40, ls=":", marker="D", ms=3.0),
    ]
    ax_lc.legend(
        h_lc, ["MC/Q (const. α)", "Joint TD(0) Q"],
        loc="upper center", bbox_to_anchor=(0.48, 1.19),
        ncol=2, frameon=False, fontsize=6.3, handlelength=1.5, handletextpad=0.35, columnspacing=0.80,
        borderpad=0.0, borderaxespad=0.0,
    )

    ax.text(0.833, 0.892, "500k Outcome Shift (n = 10)", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=PAL["ink"], zorder=3)

    ax_db = fig.add_axes([0.756, 0.678, 0.212, 0.156])
    mpf.clean_ax(ax_db, grid_axis="x")
    ax_db.spines["left"].set_visible(False)

    rows = [
        (1.0, m["q_f_500"],  m["mc_f_500"]),
        (0.0, m["q_to_500"], m["mc_to_500"]),
    ]
    for yv, qv, mcv in rows:
        ax_db.plot([qv, mcv], [yv, yv], color=PAL["slate_mid"], lw=1.6, zorder=2)
        ax_db.scatter([qv],  [yv], s=25, color=PAL["rose"], edgecolor="white", linewidth=0.5, zorder=4)
        ax_db.scatter([mcv], [yv], s=27, color=PAL["teal"], edgecolor="white", linewidth=0.5, zorder=5)

    ax_db.text(m["q_f_500"] - 4.0, 1.0, f"{mpf.fmt_half_up(m['q_f_500'], 1)}%",
               ha="right", va="center", fontsize=6.4, fontweight="bold", color=PAL["rose"])
    ax_db.text(m["mc_f_500"], 1.32, f"{mpf.fmt_half_up(m['mc_f_500'], 1)}%",
               ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=PAL["teal"])
    ax_db.text(m["q_to_500"] + 4.0, 0.0, f"{mpf.fmt_half_up(m['q_to_500'], 1)}%",
               ha="left", va="center", fontsize=6.4, fontweight="bold", color=PAL["rose"])
    ax_db.text(m["mc_to_500"] + 3.0, 0.32, f"{mpf.fmt_half_up(m['mc_to_500'], 1)}%",
               ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=PAL["teal"])

    ax_db.set_xlim(-3, 106)
    ax_db.set_ylim(-0.46, 1.66)
    ax_db.set_yticks([0.0, 1.0])
    ax_db.set_yticklabels(["Timeout\nTO", "Catch F"], fontsize=6.4, color=PAL["ink"])
    ax_db.set_xticks([0, 25, 50, 75, 100])
    ax_db.tick_params(axis="x", labelsize=6.3)
    ax_db.tick_params(axis="y", length=0, pad=3.5)
    ax_db.set_xlabel("Greedy evaluation rate (%)", fontsize=6.5, labelpad=2.2)

    h_db = [
        Line2D([0], [0], ls="none", marker="o", ms=4.0, mfc=PAL["rose"], mec="none"),
        Line2D([0], [0], ls="none", marker="o", ms=4.0, mfc=PAL["teal"], mec="none"),
    ]
    ax_db.legend(
        h_db, ["TD(0) Q", "Const.-α MC"],
        loc="upper center", bbox_to_anchor=(0.48, 1.26),
        ncol=2, frameon=False, fontsize=6.3, handletextpad=0.25, columnspacing=0.85,
        borderpad=0.0, borderaxespad=0.0,
    )

    kpi_y = 0.500
    rbox(ax, 0.690, kpi_y, 0.138, 0.070, fc=TINT["teal_bg"], ec=TINT["teal_bdr"], lw=0.72, rad=0.008, zorder=2)
    ax.text(0.759, kpi_y + 0.047, f"+{mpf.fmt_half_up(m['main_eff'], 1)} pp", ha="center", va="center",
            fontsize=7.5, fontweight="bold", color=TINT["teal_dark"], zorder=4)
    ax.text(0.759, kpi_y + 0.018, "MC Inv. effect (100k)", ha="center", va="center",
            fontsize=6.1, color=PAL["muted"], zorder=4)

    rbox(ax, 0.838, kpi_y, 0.138, 0.070, fc=TINT["rose_bg"], ec=TINT["rose_bdr"], lw=0.72, rad=0.008, zorder=2)
    ax.text(0.907, kpi_y + 0.047, f"{mpf.fmt_half_up(m['q_acc_500'], 2)} → {mpf.fmt_half_up(m['mc_acc_500'], 2)}",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=TINT["rose_dark"], zorder=4)
    ax.text(0.907, kpi_y + 0.018, "ACCUSE / ep (500k)", ha="center", va="center",
            fontsize=6.1, color=PAL["muted"], zorder=4)

    ax.plot([0.690, 0.976], [0.474, 0.474], color=PAL["rule"], lw=0.65, zorder=2)
    ax.text(0.833, 0.450, "Empirical Analysis Pillars", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=PAL["ink"], zorder=3)
    ax.text(0.833, 0.418, "18 experiments · 8 studies · 61 unit tests", ha="center", va="center",
            fontsize=6.2, color=PAL["muted"], zorder=3)

    pillars = [
        (0.690, 0.226, "Error Attribution", "4-way gap\nvs. Bayes (Fig. 2)",
         TINT["plum_bg"], TINT["plum_bdr"], TINT["plum_dark"], PAL["plum"], "waterfall"),
        (0.838, 0.226, "Cross-Play", "10×10 seeds &\n6×6 time (Fig. 3)",
         TINT["rose_bg"], TINT["rose_bdr"], TINT["rose_dark"], PAL["rose"], "grid"),
        (0.690, 0.036, "Timeout Forensics", "Loop counts &\nlesions (Fig. 4)",
         TINT["amber_bg"], TINT["amber_bdr"], TINT["amber_dark"], PAL["amber"], "loop"),
        (0.838, 0.036, "Rescue & Payoffs", "2×2 crossover &\nprofit (Figs. 5–6)",
         TINT["teal_bg"], TINT["teal_bdr"], TINT["teal_dark"], PAL["teal"], "crossover"),
    ]
    for px, py, ptitle, psub, pfc, pec, ptc, pic, picon in pillars:
        rbox(ax, px, py, 0.138, 0.172, fc=pfc, ec=pec, lw=0.75, rad=0.010, zorder=2)
        icx, icy = px + 0.069, py + 0.132
        if picon == "waterfall":
            icon_waterfall(ax, icx, icy, 0.026, 0.036, pic)
        elif picon == "grid":
            icon_grid(ax, icx, icy, 0.038, pic)
        elif picon == "loop":
            icon_loop(ax, icx, icy, 0.038, pic)
        else:
            icon_crossover(ax, icx, icy, 0.026, 0.036, pic)
        ax.text(px + 0.069, py + 0.086, ptitle, ha="center", va="center",
                fontsize=6.4, fontweight="bold", color=ptc, zorder=4)
        ax.text(px + 0.069, py + 0.038, psub, ha="center", va="center",
                fontsize=6.1, color=PAL["muted"], linespacing=1.20, zorder=4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "paper_fig00_overview.pdf"
    png_path = OUT_DIR / "paper_fig00_overview.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    mpf.write_markdown_gallery()
    print(f"[saved] {pdf_path} + .png")

    raw = pdf_path.read_bytes()
    has_img = b"/Subtype /Image" in raw or b"/Subtype/Image" in raw
    has_ff2 = b"/FontFile2" in raw
    has_ff3 = b"/FontFile3" in raw
    has_reg = b"Inter-Regular" in raw
    has_bold = b"Inter-Bold" in raw
    ok = (not has_img) and has_ff2 and (not has_ff3) and has_reg and has_bold
    print(f"[check] {pdf_path.name} | raster={has_img} | TrueType(FF2)={has_ff2} | CFF(FF3)={has_ff3} | Inter-Reg={has_reg} | Inter-Bold={has_bold}")
    assert ok, "Figure 1 PDF failed vector/TrueType integrity check!"


if __name__ == "__main__":
    build_fig00()
