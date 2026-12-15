#!/usr/bin/env python3
"""
make_figures.py -- SOIC 3813 (revision): all figures of the revised manuscript.

Every figure is written twice, as PNG (400 dpi) and as EPS (vector; raster
panels are embedded at 400 dpi). No transparency is used, so EPS output is exact.

Inputs : the results folder produced by `soic3813_pde.py` (SOIC3813_RESULTATS.zip
         unzipped): validation/, isic_test/, ph2/, frozen_config.json
Optional: --data and --code to draw the qualitative figure (needs the PH2 images
         and soic3813_pde.py; the images are re-segmented with the frozen config).

Usage:
    python make_figures.py --res /path/to/results --out figures
    python make_figures.py --res results --out figures --data /path/to/data --code /path/to/soic3813_pde.py

Figures (file stem -> manuscript):
    fig1_scheme              Fig. 1  alternating diffusion-clustering loop
    fig2_alpha_sweep         Fig. 2  validation sweep of the feedback weight alpha
    fig3_operating_points    Fig. 3  sensitivity / specificity operating points
    fig4_ablation_boxplots   Fig. 4  Dice distributions of the ablation (ISIC test, PH2)
    fig5_paired_vs_size      Fig. 5  paired Dice difference (feedback - no feedback) vs lesion size
    fig6_stratified_size     Fig. 6  Dice by lesion-size tertile
    fig8_convergence         Fig. 8  behaviour of the coupled iteration (Delta S, ||Delta u||, n_iter)
    fig7_qualitative         Fig. 7  qualitative examples on PH2 (optional, needs images)
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SEED = 381399
B = 2000
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7,
    "lines.linewidth": 1.3, "savefig.dpi": 400, "figure.dpi": 100, "ps.fonttype": 42,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
})
FULLW = 6.3   # inches, full text width of the SOIC template
LABEL = {"OTSU": "Otsu", "KM": "K-means", "PM": "PM + K-means", "NOFB": r"No feedback ($\alpha=0$)",
         "NOADAPT": r"Fixed $\kappa$ ($\beta=0$)", "FULL": "Complete model"}
ORDER = ["OTSU", "KM", "PM", "NOFB", "NOADAPT", "FULL"]
COL = {"OTSU": "#7f7f7f", "KM": "#bcbd22", "PM": "#1f77b4", "NOFB": "#2ca02c",
       "NOADAPT": "#ff7f0e", "FULL": "#d62728"}
FILL = {k: matplotlib.colors.to_hex(0.55 * np.array(matplotlib.colors.to_rgb(v)) + 0.45) for k, v in COL.items()}

def save(fig, out, stem):
    for ext in ("png", "eps"):
        fig.savefig(os.path.join(out, f"{stem}.{ext}"), dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("  wrote", stem + ".png/.eps")

def boot_ci(x, reps=B, seed=SEED):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])

def light(c, f=0.75):
    return tuple(f + (1 - f) * np.array(matplotlib.colors.to_rgb(c)))

# --------------------------------------------------------------------------- Fig 1
def fig_scheme(out):
    fig, ax = plt.subplots(figsize=(FULLW, 2.4)); ax.set_xlim(0, 90.5); ax.set_ylim(0, 37); ax.axis("off")
    def box(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                                    fc=fc, ec="black", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.5, linespacing=1.25)
    def arr(p, q, txt=None, off=(0, 1.4), ha="center"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="black"))
        if txt: ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, ha=ha, fontsize=7)
    top, bot, h = 22.5, 1.5, 13
    box(0.5, top, 12.5, h, "Preprocessed\nscalar image\n$u^0\\in[0,1]^N$", "#f2f2f2")
    box(17.5, top, 14, h, "K-means\ninitialisation\n$S^0=\\mathcal{C}(u^0)$", "#dbe9f6")
    box(36.5, top, 23, h, "Steps 1-2: adapt conductance\n"
        "$S_\\sigma^n=G_\\sigma * \\mathbb{1}_{\\{S^n=1\\}}$\n$\\kappa^n=\\kappa_0\\,(1+\\beta f(S_\\sigma^n))$", "#e5f2e5")
    box(63.5, top, 26, h, "Step 3: explicit update\n$u^{n+1}=u^n+\\Delta t\\,(\\mathcal{D}_h(u^n;\\kappa^n)$\n"
        "$+\\,\\alpha\\,\\mathcal{R}_{\\mathrm{reg}}(S_\\sigma^n))$", "#fde9d9")
    box(63.5, bot, 26, h, "Step 4: $u\\to S$\nK-means (warm start)\n"
        "$S^{n+1}=\\mathcal{C}(u^{n+1})$", "#dbe9f6")
    box(36.5, bot, 23, h, "Step 5: stop if\n$\\Delta S^n<\\varepsilon$ or $n=n_{\\max}$", "#f2f2f2")
    box(17.5, bot, 14, h, "Post-processing\n$\\to S^*$", "#f2f2f2")
    arr((13.6, top + h / 2), (16.9, top + h / 2)); arr((32.1, top + h / 2), (35.9, top + h / 2))
    arr((60.1, top + h / 2), (62.9, top + h / 2))
    arr((76.5, top - 0.6), (76.5, bot + h + 0.6))
    arr((62.9, bot + h / 2), (60.1, bot + h / 2))
    arr((47.5, bot + h + 0.6), (47.5, top - 0.6), r"no: $n\leftarrow n+1$", off=(1.2, -0.6), ha="left")
    arr((35.9, bot + h / 2), (32.1, bot + h / 2), "yes", off=(0, 1.0))
    save(fig, out, "fig1_scheme")

# --------------------------------------------------------------------------- Fig 2
def fig_alpha(res, out):
    d = pd.read_csv(os.path.join(res, "validation", "val_alpha_sweep_per_image.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(FULLW, 2.15))
    for ax, var, ttl in [(axs[0], "FULL", "Raw output"), (axs[1], "FULL_LCC", "With main-component step (+MC)")]:
        g = d[d.variant == var]
        al = np.sort(g.alpha.unique())
        for met, c, mk, lab in [("dice", "black", "o", "Dice"), ("sensitivity", "#1f77b4", "s", "Sensitivity"),
                                ("specificity", "#d62728", "^", "Specificity")]:
            m = np.array([g[g.alpha == a][met].mean() for a in al])
            ci = np.array([boot_ci(g[g.alpha == a][met]) for a in al])
            ax.fill_between(al, ci[:, 0], ci[:, 1], color=light(c, 0.8), lw=0)
            ax.plot(al, m, color=c, marker=mk, ms=3, label=lab)
        ax.axvline(0.2, color="0.4", ls=":", lw=0.9)
        ax.text(0.22, 0.32, r"$\alpha=0.2$ (manuscript)", fontsize=7, color="0.3")
        ax.set_xlabel(r"feedback weight $\alpha$"); ax.set_ylim(0.3, 1.0); ax.set_title(ttl)
        ax.set_xlim(-0.02, 1.02); ax.grid(color="0.92", lw=0.5)
    axs[0].set_ylabel("mean over 150 images")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.36, 1.07))
    ax = axs[2]
    for var, c, lab in [("FULL", "0.45", "raw"), ("FULL_LCC", "black", "+MC")]:
        g = d[d.variant == var]; al = np.sort(g.alpha.unique())
        m = np.array([g[g.alpha == a].hd95.mean() for a in al])
        ci = np.array([boot_ci(g[g.alpha == a].hd95) for a in al])
        ax.fill_between(al, ci[:, 0], ci[:, 1], color=light(c, 0.8) if c != "0.45" else "0.88", lw=0)
        ax.plot(al, m, color=c, marker="o", ms=3, label=lab)
    ax.axvline(0.2, color="0.4", ls=":", lw=0.9)
    ax.set_xlabel(r"feedback weight $\alpha$"); ax.set_ylabel("HD95 (pixels)"); ax.set_title("Boundary error")
    ax.legend(frameon=False, loc="lower right"); ax.grid(color="0.92", lw=0.5); ax.set_xlim(-0.02, 1.02)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fig2_alpha_sweep")

# --------------------------------------------------------------------------- Fig 3
def fig_operating(res, out):
    d = pd.read_csv(os.path.join(res, "validation", "val_alpha_sweep_per_image.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(FULLW, 2.3), sharey=False)
    g = d[d.variant == "FULL_LCC"].groupby("alpha")[["sensitivity", "specificity"]].mean()
    ax = axs[0]
    ax.plot(1 - g.specificity, g.sensitivity, "-o", color="black", ms=3)
    for a in [0.0, 0.2, 0.5, 1.0]:
        ax.annotate(rf"$\alpha$={a:g}", (1 - g.specificity[a], g.sensitivity[a]), xytext=(4, -9),
                    textcoords="offset points", fontsize=7)
    ax.set_title("ISIC 2017 validation, complete model (+MC)")
    for ax, ds, ttl in [(axs[1], "isic_test", "ISIC 2017 test (N=600)"), (axs[2], "ph2", "PH$^2$ (N=200)")]:
        p = pd.read_csv(os.path.join(res, ds, "per_image.csv"))
        for v in ORDER:
            q = p[p.variant == v + "_LCC"]
            ax.plot(1 - q.specificity.mean(), q.sensitivity.mean(), "o", color=COL[v], ms=5, label=LABEL[v],
                    mec="black", mew=0.4)
        ax.set_title(ttl)
    for ax in axs:
        ax.set_xlabel("1 $-$ specificity"); ax.grid(color="0.92", lw=0.5)
    axs[0].set_ylabel("sensitivity")
    axs[1].set_xlim(0.05, 0.25); axs[1].set_ylim(0.75, 0.95)
    axs[2].set_xlim(0.02, 0.13); axs[2].set_ylim(0.88, 0.99)
    axs[2].legend(loc="lower right", frameon=False, fontsize=6.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "fig3_operating_points")

# --------------------------------------------------------------------------- Fig 4
def fig_box(res, out):
    fig, axs = plt.subplots(1, 2, figsize=(FULLW, 2.6), sharey=True)
    for ax, ds, ttl in [(axs[0], "isic_test", "ISIC 2017 test (N=600)"), (axs[1], "ph2", "PH$^2$ (N=200)")]:
        p = pd.read_csv(os.path.join(res, ds, "per_image.csv"))
        data = [p[p.variant == v + "_LCC"].dice.values for v in ORDER]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True, whis=1.5,
                        medianprops=dict(color="black", lw=1.1),
                        flierprops=dict(marker=".", ms=2.5, mfc="0.4", mec="0.4"))
        for patch, v in zip(bp["boxes"], ORDER):
            patch.set_facecolor(FILL[v]); patch.set_edgecolor("black"); patch.set_linewidth(0.7)
        means = [x.mean() for x in data]
        ax.plot(range(1, 7), means, "D", color="white", mec="black", ms=3.5, mew=0.7, label="mean")
        ax.set_xticks(range(1, 7)); ax.set_xticklabels([LABEL[v] for v in ORDER], rotation=30, ha="right")
        ax.set_title(ttl); ax.grid(axis="y", color="0.92", lw=0.5)
    axs[0].set_ylabel("Dice (+MC post-processing)"); axs[0].set_ylim(-0.02, 1.02)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig4_ablation_boxplots")

# --------------------------------------------------------------------------- Fig 5
def fig_paired(res, out):
    fig, axs = plt.subplots(1, 2, figsize=(FULLW, 2.5), sharey=True)
    for ax, ds, ttl in [(axs[0], "isic_test", "ISIC 2017 test (N=600)"), (axs[1], "ph2", "PH$^2$ (N=200)")]:
        p = pd.read_csv(os.path.join(res, ds, "per_image.csv"))
        a = p[p.variant == "FULL_LCC"].set_index("id"); b = p[p.variant == "NOFB_LCC"].set_index("id")
        diff = (a.dice - b.dice.reindex(a.index)); area = a.gt_area_frac * 100
        c = np.where(diff >= 0, "#2ca02c", "#d62728")
        ax.scatter(area, diff, s=5, c=c, lw=0)
        ax.axhline(0, color="black", lw=0.7)
        # running median in log-area bins
        bins = np.quantile(area, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(area, bins[1:-1]), 0, 9)
        xm = [np.median(area[idx == k]) for k in range(10)]; ym = [np.median(diff[idx == k]) for k in range(10)]
        mu = [np.mean(diff[idx == k]) for k in range(10)]
        ax.plot(xm, ym, "-", color="black", lw=1.4, label="decile median")
        ax.plot(xm, mu, "--", color="black", lw=1.0, label="decile mean")
        ax.set_xscale("log"); ax.set_xlabel("lesion area (% of image, log scale)"); ax.set_title(ttl)
        ax.grid(color="0.92", lw=0.5)
        ax.text(0.02, 0.04, f"better: {(diff > 0).sum()}   worse: {(diff < 0).sum()}", transform=ax.transAxes,
                fontsize=7)
    axs[0].set_ylabel(r"$\Delta$Dice = complete $-$ no feedback")
    axs[0].legend(loc="lower right", frameon=False)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig5_paired_vs_size")

# --------------------------------------------------------------------------- Fig 6
def tertiles(p, feat):
    ref = p[p.variant == "FULL"].set_index("id")[feat]
    q = ref.rank(method="first")
    lab = pd.qcut(q, 3, labels=["low", "mid", "high"])
    return lab

def fig_strat(res, out):
    vs = ["OTSU", "PM", "NOFB", "FULL"]
    fig, axs = plt.subplots(1, 2, figsize=(FULLW, 2.3), sharey=True)
    for ax, ds, ttl in [(axs[0], "isic_test", "ISIC 2017 test"), (axs[1], "ph2", "PH$^2$")]:
        p = pd.read_csv(os.path.join(res, ds, "per_image.csv"))
        lab = tertiles(p, "gt_area_frac")
        x = np.arange(3); w = 0.2
        for k, v in enumerate(vs):
            q = p[p.variant == v + "_LCC"].set_index("id")
            m, lo, hi = [], [], []
            for t in ["low", "mid", "high"]:
                vals = q.dice[lab.reindex(q.index) == t].values
                m.append(vals.mean()); ci = boot_ci(vals); lo.append(vals.mean() - ci[0]); hi.append(ci[1] - vals.mean())
            ax.bar(x + (k - 1.5) * w, m, w, color=FILL[v], ec="black", lw=0.6, yerr=[lo, hi],
                   error_kw=dict(lw=0.7, capsize=1.5), label=LABEL[v])
        ax.set_xticks(x); ax.set_xticklabels(["small", "medium", "large"]); ax.set_title(ttl)
        ax.set_xlabel("lesion-area tertile"); ax.grid(axis="y", color="0.92", lw=0.5)
    axs[0].set_ylabel("mean Dice (+MC), 95% CI"); axs[0].set_ylim(0, 1.0)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "fig6_stratified_size")

# --------------------------------------------------------------------------- Fig 8
def pad(L, key, n=150):
    A = np.full((len(L), n), np.nan)
    for i, t in enumerate(L):
        v = np.asarray(t[key], float)[:n]; A[i, :len(v)] = v
    return A

def fig_conv(res, out, eps=1e-4):
    fig, axs = plt.subplots(1, 3, figsize=(FULLW, 2.2))
    for ds, c, lab in [("isic_test", "#1f77b4", "ISIC test"), ("ph2", "#d62728", "PH$^2$")]:
        L = json.load(open(os.path.join(res, ds, "traces_FULL.json")))["FULL"]
        n = np.arange(1, 151)
        for ax, key in [(axs[0], "dS"), (axs[1], "du")]:
            A = pad(L, key)
            med = np.nanmedian(A, 0); q1 = np.nanpercentile(A, 25, 0); q3 = np.nanpercentile(A, 75, 0)
            ax.fill_between(n, q1, q3, color=light(c, 0.78), lw=0)
            ax.plot(n, med, color=c, label=lab)
        p = pd.read_csv(os.path.join(res, ds, "per_image.csv")); it = p[p.variant == "FULL"].n_iter.values
        lab2 = f"{lab}: {np.mean(it >= 150) * 100:.0f}% reach $n_{{\\max}}$"
        if ds == "isic_test":
            axs[2].hist(it, bins=np.arange(0, 156, 6), color=light(c, 0.35), ec="black", lw=0.4, label=lab2)
        else:
            axs[2].hist(it, bins=np.arange(0, 156, 6), histtype="step", ec=c, lw=1.2, label=lab2)
    axs[0].axhline(eps, color="black", ls=":", lw=0.9); axs[0].text(3, eps * 1.25, r"$\varepsilon=10^{-4}$", fontsize=7)
    axs[0].set_yscale("log"); axs[0].set_ylabel(r"$\Delta S^n$ (fraction of changed labels)")
    axs[1].set_yscale("log"); axs[1].set_ylabel(r"$\|u^{n+1}-u^n\|_{2}/\sqrt{N}$")
    for ax in axs[:2]:
        ax.set_xlabel("iteration $n$"); ax.grid(color="0.92", lw=0.5)
    axs[0].legend(frameon=False, loc="upper right")
    axs[2].set_xlabel("iterations performed"); axs[2].set_ylabel("number of images")
    axs[2].legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "fig8_convergence")

# --------------------------------------------------------------------------- Fig 7 (optional)
def fig_qual(res, out, data, code):
    sys.path.insert(0, os.path.dirname(os.path.abspath(code)))
    import importlib
    M = importlib.import_module(os.path.splitext(os.path.basename(code))[0])
    from scipy.ndimage import binary_erosion
    cfg = json.load(open(os.path.join(res, "frozen_config.json")))["config"]
    p = pd.read_csv(os.path.join(res, "ph2", "per_image.csv"))
    f = p[p.variant == "FULL_LCC"].set_index("id").dice.sort_values()
    picks = [f.index[-1], f.index[int(0.75 * len(f))], f.index[int(0.25 * len(f))], f.index[0]]
    items = {i: (i, a, b) for i, a, b in M.get_dataset(data, "ph2")}
    cols = ["Image", "Otsu (+MC)", "No feedback (+MC)", "Complete (raw)", "Complete (+MC)"]
    fig, axs = plt.subplots(len(picks), 5, figsize=(FULLW, 1.12 * len(picks)))
    for r, pid in enumerate(picks):
        _, ip, gp = items[pid]
        rgb = M.read_rgb(ip); G = M.read_mask(gp)
        u0, vig, info = M.preprocess(rgb, cfg); valid = ~vig
        masks = {}
        for v in ["OTSU", "NOFB", "FULL"]:
            m, *_ = M.run_variant(v, u0, valid, cfg); masks.update(m)
        show = [None, "OTSU_LCC", "NOFB_LCC", "FULL", "FULL_LCC"]
        for c, key in enumerate(show):
            ax = axs[r, c]; ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.4)
            gb = G & ~binary_erosion(G, iterations=3)
            ov = np.zeros(G.shape + (4,)); ov[gb] = (0.1, 1.0, 0.1, 1.0)
            if key is not None:
                P = M.to_full(masks[key], info, G.shape)
                pb = P & ~binary_erosion(P, iterations=3); ov[pb] = (1.0, 0.1, 0.1, 1.0)
                dice = 2 * (P & G).sum() / max(P.sum() + G.sum(), 1)   # recomputed on this run
                ax.set_xlabel(f"Dice {dice:.3f}", fontsize=7, labelpad=1)
            else:
                ax.set_ylabel(pid, fontsize=7)
            ax.imshow(ov, interpolation="nearest")
            if r == 0: ax.set_title(cols[c], fontsize=7.5)
    fig.text(0.5, -0.005, "green: expert annotation; red: automatic segmentation", ha="center", fontsize=7)
    fig.tight_layout(h_pad=0.15, w_pad=0.2)
    save(fig, out, "fig7_qualitative")
    return picks

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", required=True, help="results folder (unzipped SOIC3813_RESULTATS.zip)")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--data", default=None, help="data root used by soic3813_pde.py (for Fig. 7)")
    ap.add_argument("--code", default=None, help="path to soic3813_pde.py (for Fig. 7)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fig_scheme(a.out); fig_alpha(a.res, a.out); fig_operating(a.res, a.out); fig_box(a.res, a.out)
    fig_paired(a.res, a.out); fig_strat(a.res, a.out); fig_conv(a.res, a.out)
    if a.data and a.code:
        print("  qualitative examples:", fig_qual(a.res, a.out, a.data, a.code))
    else:
        print("  (Fig. 7 skipped: pass --data and --code to draw qualitative examples)")

if __name__ == "__main__":
    main()
