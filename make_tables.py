#!/usr/bin/env python3
"""
make_tables.py -- SOIC 3813 (revision): LaTeX tables of the revised manuscript,
computed from the per-image results (same folder as make_figures.py).

Usage: python make_tables.py --res /path/to/results --out tables
Writes: tab_validation.tex, tab_ablation.tex, tab_paired.tex, tab_stratified.tex,
        tab_runtime.tex  and  numbers.txt (all numbers quoted in the text).
Tables are wrapped in a blue colour group because they are new in the revision.
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

SEED, B = 381399, 2000
NAMES = {"OTSU": "Otsu thresholding", "KM": "K-means only", "PM": "Perona--Malik + K-means ($\\alpha=\\beta=0$)",
         "NOFB": "Adaptive conductance, no feedback ($\\alpha=0$)", "NOADAPT": "Feedback, fixed conductance ($\\beta=0$)",
         "FULL": "Complete model (Algorithm~\\ref{alg:main})"}
ORDER = ["OTSU", "KM", "PM", "NOFB", "NOADAPT", "FULL"]

def boot(x, reps=B, seed=SEED):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (reps, len(x)))].mean(1); return np.percentile(m, [2.5, 97.5])

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

def fmt_p(p):
    return "$<10^{-3}$" if p < 1e-3 else f"{p:.3f}"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--out", default="tables")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); R = a.res; NUM = []
    P = {ds: pd.read_csv(os.path.join(R, ds, "per_image.csv")) for ds in ["isic_test", "ph2"]}

    # ---------------- validation grid
    g = pd.read_csv(os.path.join(R, "validation", "val_choice_grid.csv")).sort_values("mean_dice", ascending=False)
    cn = {"blue": "blue channel", "gray": "luminance (BT.601)", "labL": "CIE $L^*$"}
    L = ["{\\color{blue}", "\\begin{table}[htbp]", "\\centering",
         "\\caption{\\rev{Choices left unspecified in the original manuscript, evaluated with the complete model on the "
         "ISIC 2017 validation set (150 images, $\\alpha=0.2$). The configuration with the highest mean Dice of the raw "
         "output (first row) was frozen before any test evaluation. +MC: with the main-component step.}}",
         "\\label{tab:validation}", "\\small", "\\begin{tabular}{lllcccc}", "\\hline",
         "Scalar image & $\\beta$ & CLAHE & Dice (raw) & Dice (+MC) & Sens. & Spec. \\\\", "\\hline"]
    for _, r in g.iterrows():
        L.append(f"{cn[r.color]} & {'0.30 fixed' if r.beta_mode == 'fixed' else 'variance'} & "
                 f"{'yes' if r.clahe else 'no'} & {r.mean_dice:.3f} & {r.mean_dice_LCC:.3f} & {r.mean_sens:.3f} & {r.mean_spec:.3f} \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{table}", "}"]
    open(os.path.join(a.out, "tab_validation.tex"), "w").write("\n".join(L) + "\n")

    # ---------------- ablation table
    L = ["{\\color{blue}", "\\begin{table*}[htbp]", "\\centering",
         "\\caption{\\rev{Controlled ablation with identical preprocessing, frozen parameters and identical post-processing "
         "(+MC). Mean over images; 95\\% bootstrap confidence interval (2000 resamples) for the Dice coefficient. "
         "Sens.: sensitivity; Spec.: specificity; HD95 in pixels (long side rescaled to 512). "
         "Raw: Dice without the main-component step.}}", "\\label{tab:ablation}", "\\small",
         "\\begin{adjustbox}{max width=\\textwidth}", "\\begin{tabular}{lccccc|ccccc}", "\\hline",
         " & \\multicolumn{5}{c|}{ISIC 2017 test ($N=600$)} & \\multicolumn{5}{c}{PH$^2$ ($N=200$)} \\\\",
         "Method & Dice [95\\% CI] & Raw & Sens. & Spec. & HD95 & Dice [95\\% CI] & Raw & Sens. & Spec. & HD95 \\\\", "\\hline"]
    for v in ORDER:
        row = [NAMES[v]]
        for ds in ["isic_test", "ph2"]:
            p = P[ds]; q = p[p.variant == v + "_LCC"]; r = p[p.variant == v]
            ci = boot(q.dice)
            row += [f"{q.dice.mean():.3f} [{ci[0]:.3f}, {ci[1]:.3f}]", f"{r.dice.mean():.3f}", f"{q.sensitivity.mean():.3f}",
                    f"{q.specificity.mean():.3f}", f"{q.hd95.mean():.1f}"]
            NUM.append(f"{ds} {v}_LCC dice {q.dice.mean():.4f} ci {ci[0]:.4f} {ci[1]:.4f} median {q.dice.median():.4f} "
                       f"sens {q.sensitivity.mean():.4f} spec {q.specificity.mean():.4f} prec {q.precision.mean():.4f} "
                       f"hd95 {q.hd95.mean():.2f} raw {r.dice.mean():.4f} n_lt06 {(q.dice < 0.6).sum()}")
        L.append(" & ".join(row) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{adjustbox}", "\\end{table*}", "}"]
    open(os.path.join(a.out, "tab_ablation.tex"), "w").write("\n".join(L) + "\n")

    # ---------------- paired comparisons (+MC)
    comps = [("FULL", "NOFB", "effect of the feedback term"), ("FULL", "NOADAPT", "effect of the adaptive conductance"),
             ("NOFB", "PM", "adaptive vs.\\ fixed conductance ($\\alpha=0$)"), ("FULL", "PM", "complete vs.\\ uncoupled"),
             ("FULL", "OTSU", "complete vs.\\ Otsu"), ("PM", "OTSU", "diffusion vs.\\ Otsu")]
    L = ["{\\color{blue}", "\\begin{table}[htbp]", "\\centering",
         "\\caption{\\rev{Paired per-image comparisons of the Dice coefficient (+MC). $\\Delta$: mean paired difference "
         "in Dice points ($\\times100$) with 95\\% bootstrap CI; Med.: median difference; $n_+/n_-$: images improved/"
         "degraded; $p_{\\mathrm{H}}$: Wilcoxon signed-rank $p$-value, Holm-corrected within each dataset.}}",
         "\\label{tab:paired}", "\\small", "\\begin{adjustbox}{max width=\\textwidth}",
         "\\begin{tabular}{llcccc}", "\\hline", "Data & Comparison & $\\Delta$ [95\\% CI] & Med. & $n_+/n_-$ & $p_{\\mathrm{H}}$ \\\\", "\\hline"]
    for ds, dn in [("isic_test", "ISIC"), ("ph2", "PH$^2$")]:
        p = P[ds]; rows = []; ps = []
        for x, y, lab in comps:
            A = p[p.variant == x + "_LCC"].set_index("id").dice; Bv = p[p.variant == y + "_LCC"].set_index("id").dice.reindex(A.index)
            d = (A - Bv).values; ci = boot(d)
            nz = d[d != 0]; pv = wilcoxon(nz).pvalue if len(nz) > 10 else 1.0
            rows.append((lab, d.mean(), ci, np.median(d), (d > 0).sum(), (d < 0).sum())); ps.append(pv)
        for (lab, m, ci, med, npos, nneg), ph in zip(rows, holm(ps)):
            L.append(f"{dn} & {lab} & ${100*m:+.1f}$ [${100*ci[0]:+.1f}$, ${100*ci[1]:+.1f}$] & ${100*med:+.1f}$ & {npos}/{nneg} & {fmt_p(ph)} \\\\")
            NUM.append(f"paired {ds} {lab}: mean {100*m:+.2f} ci {100*ci[0]:+.2f} {100*ci[1]:+.2f} med {100*med:+.2f} {npos}/{nneg} holm {ph:.4g}")
        L.append("\\hline")
    L += ["\\end{tabular}", "\\end{adjustbox}", "\\end{table}", "}"]
    open(os.path.join(a.out, "tab_paired.tex"), "w").write("\n".join(L) + "\n")

    # ---------------- stratified (ISIC test), tertiles defined on per-image features
    feats = [("gt_area_frac", "Lesion area"), ("contrast", "Contrast"), ("hair_frac", "Hair coverage"),
             ("irregularity", "Irregularity")]
    vs = ["OTSU", "PM", "NOFB", "FULL"]
    L = ["{\\color{blue}", "\\begin{table}[htbp]", "\\centering",
         "\\caption{\\rev{Mean Dice (+MC) on the ISIC 2017 test set by tertiles of image features (200 images per "
         "tertile) and by border contact. Last column: paired difference complete $-$ no feedback (Dice points).}}",
         "\\label{tab:stratified}", "\\small", "\\begin{adjustbox}{max width=\\textwidth}",
         "\\begin{tabular}{llccccc}", "\\hline", "Feature & Tertile & Otsu & PM+K-means & No feedback & Complete & $\\Delta_{\\mathrm{fb}}$ \\\\", "\\hline"]
    for ds in ["isic_test", "ph2"]:
        p = P[ds]; base = p[p.variant == "FULL"].set_index("id")
        for f, fn in feats:
            lab = pd.qcut(base[f].rank(method="first"), 3, labels=["low", "mid", "high"])
            edges = base[f].groupby(lab, observed=True).agg(["min", "max"])
            for t in ["low", "mid", "high"]:
                ids = lab[lab == t].index; cells = []
                for v in vs:
                    q = p[p.variant == v + "_LCC"].set_index("id").dice.reindex(ids); cells.append(f"{q.mean():.3f}")
                dfb = (p[p.variant == "FULL_LCC"].set_index("id").dice.reindex(ids) - p[p.variant == "NOFB_LCC"].set_index("id").dice.reindex(ids))
                if ds == "isic_test":
                    L.append(f"{fn if t == 'low' else ''} & {t} & " + " & ".join(cells) + f" & ${100*dfb.mean():+.1f}$ \\\\")
                NUM.append(f"strat {ds} {f} {t} [{edges.loc[t,'min']:.4g},{edges.loc[t,'max']:.4g}] " +
                           " ".join(f"{v}={c}" for v, c in zip(vs, cells)) + f" dfb {100*dfb.mean():+.2f} med {100*dfb.median():+.2f}")
        if ds == "isic_test":
            for tb, tn in [(True, "yes"), (False, "no")]:
                ids = base[base.touches_border == tb].index; cells = []
                for v in vs:
                    cells.append(f"{p[p.variant == v + '_LCC'].set_index('id').dice.reindex(ids).mean():.3f}")
                dfb = (p[p.variant == "FULL_LCC"].set_index("id").dice.reindex(ids) - p[p.variant == "NOFB_LCC"].set_index("id").dice.reindex(ids))
                L.append(f"{'Border contact' if tb else ''} & {tn} ({len(ids)}) & " + " & ".join(cells) + f" & ${100*dfb.mean():+.1f}$ \\\\")
            L.append("\\hline")
    L += ["\\end{tabular}", "\\end{adjustbox}", "\\end{table}", "}"]
    open(os.path.join(a.out, "tab_stratified.tex"), "w").write("\n".join(L) + "\n")

    # ---------------- runtime + iterations
    L = ["{\\color{blue}", "\\begin{table}[htbp]", "\\centering",
         "\\caption{\\rev{Iterations and measured run time of the segmentation stage per image ($256\\times256$ grid; "
         "batched PyTorch implementation on an NVIDIA T4 GPU, float32, for the diffusion-based variants; mean over images, "
         "batch time divided by batch size). Preprocessing and metric computation are excluded.}}",
         "\\label{tab:runtime}", "\\small", "\\begin{tabular}{lcccc}", "\\hline",
         " & \\multicolumn{2}{c}{ISIC 2017 test} & \\multicolumn{2}{c}{PH$^2$} \\\\",
         "Method & iterations & time (s) & iterations & time (s) \\\\", "\\hline"]
    for v in ORDER:
        c = []
        for ds in ["isic_test", "ph2"]:
            q = P[ds][P[ds].variant == v]
            c += [f"{q.n_iter.mean():.1f}" if q.n_iter.mean() > 0 else "--", f"{q.time_s.mean():.3f}"]
        L.append(NAMES[v] + " & " + " & ".join(c) + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{table}", "}"]
    open(os.path.join(a.out, "tab_runtime.tex"), "w").write("\n".join(L) + "\n")
    for ds in ["isic_test", "ph2"]:
        q = P[ds][P[ds].variant == "FULL"]
        NUM.append(f"{ds} FULL reach_nmax {(q.n_iter >= 150).mean():.4f} median_iter {q.n_iter.median()}")
        q = P[ds][P[ds].variant == "NOFB"]
        NUM.append(f"{ds} NOFB reach_nmax {(q.n_iter >= 150).mean():.4f} median_iter {q.n_iter.median()} mean {q.n_iter.mean():.1f}")
    open(os.path.join(a.out, "numbers.txt"), "w").write("\n".join(NUM) + "\n")
    print("\n".join(NUM))

if __name__ == "__main__":
    main()
