#!/usr/bin/env python3
"""
Figures 1-5 and S1-S3 for the revised manuscript, from the outputs of Code_S1_transformation_reml.py.
Usage: python Code_S1_figures.py --results results/ --data Data_Counting_Raw_Calculation.xlsx --out figures/
(arrays.pkl is written by export_arrays.py)
"""
import argparse, os, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": False, "legend.frameon": False,
                     "savefig.dpi": 600, "figure.dpi": 150})
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["raw", "log", "sqrt", "boxcox", "yeojohnson"]
LABEL = {"raw": "Raw", "log": "Log", "sqrt": "Square-root", "boxcox": "Box-Cox", "yeojohnson": "Yeo-Johnson"}
CAT = {"raw": "#257de0", "log": "#f47230", "sqrt": "#00b894", "boxcox": "#f2a600", "yeojohnson": "#ee7fac"}
DASH = {"raw": "-", "log": (0, (4, 1.5)), "sqrt": (0, (1, 1.2)), "boxcox": (0, (6, 1.5, 1, 1.5)), "yeojohnson": (0, (2.5, 1.5))}
YEAR = {2022: "#84b9f3", 2023: "#338ced", 2024: "#1b64be", 2025: "#0e3d7e"}
COMP = ["#257de0", "#f47230", "#00b894"]
TRAITS = ["CTT", "D2G", "HKW"]
TNAME = {"CTT": "CTT (°C d)", "D2G": "D2G (days)", "HKW": "HKW (g)"}
TLONG = {"CTT": "Cumulative thermal time", "D2G": "Days to 50% germination", "HKW": "Hundred-kernel weight"}


def save(fig, out, name):
    for ext in ("jpg", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight",
                    **({"pil_kwargs": {"quality": 95}} if ext == "jpg" else {}))
    plt.close(fig)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


def kde(x, xs):
    return stats.gaussian_kde(x)(xs)


def fig1(arr, out):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for j, t in enumerate(TRAITS):
        raw = arr[t]["raw"]
        ax = axes[0, j]
        for yr in sorted(raw.year.unique()):
            x = raw.loc[raw.year == yr, "y"].values
            if t == "D2G":
                vals, cnt = np.unique(x, return_counts=True)
                ax.plot(vals, cnt / len(x), drawstyle="steps-mid", color=YEAR[yr], lw=1.6, label=str(yr))
            else:
                xs = np.linspace(raw.y.min(), raw.y.max(), 300)
                ax.plot(xs, kde(x, xs), color=YEAR[yr], lw=1.6, label=str(yr))
        ax.set_title(TLONG[t], loc="left", color=TEXT)
        ax.set_xlabel(TNAME[t]); ax.set_ylabel("Share of values" if t == "D2G" else "Density")
        if t == "D2G":
            ax.set_xlim(0, 52)
        ax.set_yticks([]) if t != "D2G" else None
        ax = axes[1, j]
        for name in ORDER:
            y = arr[t]["arrays"][name]["y"]
            z = (y - y.min()) / (y.max() - y.min())
            if t == "D2G":
                h, edges = np.histogram(z, bins=25, range=(0, 1))
                ax.plot((edges[:-1] + edges[1:]) / 2, h / len(z), drawstyle="steps-mid", color=CAT[name], ls=DASH[name], lw=1.5, label=LABEL[name])
            else:
                xs = np.linspace(0, 1, 300)
                ax.plot(xs, kde(z, xs), color=CAT[name], ls=DASH[name], lw=1.5, label=LABEL[name])
        ax.set_xlabel("Rescaled value (0–1)"); ax.set_ylabel("Share of values" if t == "D2G" else "Density")
        if t != "D2G": ax.set_yticks([])
    axes[0, 0].text(-0.18, 1.12, "a", transform=axes[0, 0].transAxes, fontweight="bold", fontsize=11)
    axes[1, 0].text(-0.18, 1.12, "b", transform=axes[1, 0].transAxes, fontweight="bold", fontsize=11)
    h, l = axes[0, 1].get_legend_handles_labels()
    axes[0, 2].legend(h, l, title="Season", fontsize=7, title_fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    h, l = axes[1, 2].get_legend_handles_labels()
    axes[1, 2].legend(h, l, title="Transformation", fontsize=7, title_fontsize=7, loc="upper left",
                      bbox_to_anchor=(1.02, 1.0), handlelength=2.8)
    fig.tight_layout(h_pad=1.6)
    save(fig, out, "Fig 1")


def hbars(ax, labels, values, fmt, highlight=None, xlabel=""):
    ypos = np.arange(len(labels))[::-1]
    cols = ["#257de0" if (highlight is None or i == highlight) else "#9dc8f7" for i in range(len(labels))]
    ax.barh(ypos, values, height=0.6, color=cols, edgecolor="white", linewidth=1)
    ax.set_yticks(ypos); ax.set_yticklabels(labels)
    lo, hi = min(0, min(values)), max(0, max(values))
    span = hi - lo if hi > lo else 1
    for y, v, c in zip(ypos, values, cols):
        if v < 0 and abs(v) > 0.3 * span:
            ax.text(v + 0.02 * span, y, fmt(v), va="center", ha="left", fontsize=7.5,
                    color="white" if c == "#257de0" else TEXT)
        else:
            ax.text(v + (0.015 * span if v >= 0 else -0.015 * span), y, fmt(v), va="center",
                    ha="left" if v >= 0 else "right", fontsize=7.5, color=TEXT)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlim(lo - 0.03 * span * (lo < 0), hi + 0.22 * span * (hi > 0) + 0.03 * span * (hi <= 0))
    ax.set_xlabel(xlabel); grid(ax)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)


def fig2(res, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, t in zip(axes, TRAITS):
        d = res[res.trait == t].set_index("transformation").loc[ORDER]
        dv = (d.AIC - d.loc["raw", "AIC"]).values
        best = int(np.argmin(d.AIC.values))
        hbars(ax, [LABEL[n] for n in ORDER], dv, lambda v: "0" if abs(v) < 0.05 else f"{v:+,.1f}",
              highlight=best, xlabel="ΔAIC vs raw (ML)")
        ax.set_title(TNAME[t].split(" ")[0], loc="left", color=TEXT)
    fig.text(0.01, -0.04, "Negative = better fit than raw. Darker bar = lowest AIC. λ counted in k for Box-Cox and Yeo-Johnson.",
             fontsize=7, color=MUTED)
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "Fig 2")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "NS"


def fig3(res, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, t in zip(axes, TRAITS):
        d = res[res.trait == t].set_index("transformation").loc[ORDER]
        hbars(ax, [LABEL[n] for n in ORDER], d.LRT_chi2.values,
              lambda v, P=dict(zip(d.LRT_chi2.values, d.LRT_P.values)): f"{v:.1f} {stars(P[v])}",
              highlight=None, xlabel="Genotype LRT χ²")
        ax.set_title(TNAME[t].split(" ")[0], loc="left", color=TEXT)
    fig.text(0.01, -0.04, "Boundary-corrected test, P = 0.5 × P(χ²₁ > LRT). * P < 0.05; *** P < 0.001.",
             fontsize=7, color=MUTED)
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "Fig 3")


def fig4(res, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    names = [("sigma2_g", "Genotype (σ²g)"), ("sigma2_gs", "Genotype × season (σ²gs)"), ("sigma2_e", "Residual (σ²e)")]
    for ax, t in zip(axes, TRAITS):
        d = res[res.trait == t].set_index("transformation").loc[ORDER]
        comp = d[["sigma2_g", "sigma2_gs", "sigma2_e"]].fillna(0)
        share = comp.astype(float).div(comp.astype(float).sum(1), axis=0).values
        ypos = np.arange(len(ORDER))[::-1]; left = np.zeros(len(ORDER))
        for k, (col, lab) in enumerate(names):
            if t == "D2G" and col == "sigma2_gs":
                continue
            ax.barh(ypos, share[:, k], left=left, height=0.6, color=COMP[k], edgecolor="white", linewidth=1.5,
                    label=lab if t != "D2G" else None)
            for y, l, s in zip(ypos, left, share[:, k]):
                if k == 0:
                    ax.text(1.03, y, f"{s:.2f}", ha="left", va="center", fontsize=7, color=TEXT)
                elif s > 0.12:
                    ax.text(l + s / 2, y, f"{s:.2f}", ha="center", va="center", fontsize=7, color="white")
            left += share[:, k]
        ax.set_yticks(ypos); ax.set_yticklabels([LABEL[n] for n in ORDER])
        ax.set_xlim(0, 1.17); ax.set_xticks([0, 0.5, 1]); ax.set_xlabel("Share of σ²p")
        ax.text(1.03, len(ORDER) - 0.45, "σ²g", ha="left", va="bottom", fontsize=7, color=MUTED)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.set_title(TNAME[t].split(" ")[0], loc="left", color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=2.2, rect=(0, 0.05, 1, 1))
    save(fig, out, "Fig 4")


def fig5(res, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharex=False)
    for ax, t in zip(axes, TRAITS):
        d = res[res.trait == t].set_index("transformation").loc[ORDER]
        ypos = np.arange(len(ORDER))[::-1]
        ax.errorbar(d.H2.values, ypos, xerr=d.se_H2.values, fmt="o", ms=5, color="#257de0",
                    ecolor="#84b9f3", elinewidth=1.6, capsize=0)
        for y, v in zip(ypos, d.H2.values):
            ax.text(v, y + 0.28, f"{v:.2f}", ha="center", fontsize=7, color=TEXT)
        ax.set_yticks(ypos); ax.set_yticklabels([LABEL[n] for n in ORDER])
        ax.set_xlim(0, 1); ax.set_ylim(-0.6, len(ORDER) - 0.3); ax.set_xlabel("H² (± SE)")
        grid(ax); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.set_title(TNAME[t].split(" ")[0], loc="left", color=TEXT)
    fig.tight_layout(w_pad=2.2)
    save(fig, out, "Fig 5")


def small_multiples(arr, out, name, kind):
    fig, axes = plt.subplots(3, 5, figsize=(9.0, 5.6))
    for i, t in enumerate(TRAITS):
        raw_b = pd.Series(arr[t]["arrays"]["raw"]["blups"])
        for j, n in enumerate(ORDER):
            ax = axes[i, j]; a = arr[t]["arrays"][n]
            if kind == "qq":
                (osm, osr), (sl, ic, _) = stats.probplot(a["std_e"], dist="norm")
                ax.plot(osm, osr, "o", ms=1.8, color="#257de0", alpha=0.6, mec="none")
                ax.plot(osm, sl * osm + ic, color=MUTED, lw=0.9)
                xl, yl = "Theoretical quantile", "Std. residual"
            elif kind == "resid":
                ax.plot(a["fitted"], a["std_e"], "o", ms=1.8, color="#257de0", alpha=0.5, mec="none")
                ax.axhline(0, color=MUTED, lw=0.8)
                for h in (-3, 3):
                    ax.axhline(h, color=MUTED, lw=0.6, ls=(0, (3, 2)))
                xl, yl = "Fitted value", "Std. residual"
            else:
                if n == "raw":
                    ax.axis("off"); ax.text(0.5, 0.5, TLONG[t], ha="center", va="center", fontsize=9, color=TEXT,
                                            transform=ax.transAxes, wrap=True)
                    continue
                b = pd.Series(a["blups"]).reindex(raw_b.index)
                rho = stats.spearmanr(b, raw_b)[0]
                ax.plot(raw_b.values, b.values, "o", ms=2.2, color="#257de0", alpha=0.6, mec="none")
                ax.text(0.04, 0.92, f"ρ = {rho:.4f}", transform=ax.transAxes, fontsize=7.5, color=TEXT)
                xl, yl = "BLUP, raw", "BLUP, transformed"
            if i == 0: ax.set_title(LABEL[n], color=TEXT)
            if j == 0 or (kind == "blup" and j == 1): ax.set_ylabel(f"{t}\n{yl}", fontsize=8)
            if i == 2: ax.set_xlabel(xl, fontsize=8)
            ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    save(fig, out, name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="figures")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    res = pd.read_csv(os.path.join(a.results, "results_main.csv"))
    arr = pickle.load(open(os.path.join(a.results, "arrays.pkl"), "rb"))
    fig1(arr, a.out); fig2(res, a.out); fig3(res, a.out); fig4(res, a.out); fig5(res, a.out)
    small_multiples(arr, a.out, "Fig S1", "qq"); small_multiples(arr, a.out, "Fig S2", "resid")
    small_multiples(arr, a.out, "Fig S3", "blup")
    print("done")
