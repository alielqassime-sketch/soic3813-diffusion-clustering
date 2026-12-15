#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOIC 3813 - Alternating nonlinear diffusion / K-means segmentation scheme
(Algorithm 1 of the manuscript) and the full evaluation protocol of the paper.

Stages
  download : ISIC 2017 validation (150) + test (600), PH2 (Zenodo copy)
  val      : resolve unspecified choices (colour reduction, beta mode) and
             alpha-sensitivity sweep ON THE VALIDATION SET ONLY, then freeze config
  test     : run the frozen config + ablation variants on ISIC 2017 test and PH2
  analyze  : tables, paired statistics, stratified results, figures, LaTeX tables

Training-free method: no parameter is ever chosen on a test set.
"""
import argparse, hashlib, json, os, platform, re, sys, time, zipfile, glob, math
from multiprocessing import Pool
import numpy as np

# ----------------------------------------------------------------------------
# 0. Utilities
# ----------------------------------------------------------------------------
ISIC = "https://isic-challenge-data.s3.amazonaws.com/2017/"
URLS = {
    "isic_val_img": ISIC + "ISIC-2017_Validation_Data.zip",
    "isic_val_gt": ISIC + "ISIC-2017_Validation_Part1_GroundTruth.zip",
    "isic_test_img": ISIC + "ISIC-2017_Test_v2_Data.zip",
    "isic_test_gt": ISIC + "ISIC-2017_Test_v2_Part1_GroundTruth.zip",
    "ph2": "https://zenodo.org/api/records/17498821/files/PH2.zip/content",
}

PUBLISHED = {  # specification of the INITIAL submission (kept for reference; the paper uses frozen_config.json)
    "color": "gray",          # unspecified in the paper -> resolved on validation
    "beta_mode": "fixed",     # 'fixed' (0.30, table) or 'variance' (remark: var/0.25)
    "beta": 0.30,
    "alpha": 0.20,
    "sigma": 1.5,
    "sigma_w": 0.20,
    "w_arg": "value",         # w(S_sigma) as written; 'grad' = w(|grad S_sigma|) as described in text
    "eta": 1e-6,
    "kappa_pct": 90.0,
    "dt": 0.20,               # h = 1, explicit 5-point scheme, CFL bound 0.25
    "eps_stop": 1e-4,
    "n_max": 150,
    "size": 256,
    "clahe": True, "clahe_clip": 2.0, "clahe_tiles": 8,
    "hair_kernel": 17, "hair_thr": 10, "inpaint_radius": 3,
    "min_cc": 10,
}

def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def cfg_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]

def env_versions():
    import cv2, scipy
    v = {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__,
         "scipy": scipy.__version__, "platform": platform.platform()}
    try:
        import pandas; v["pandas"] = pandas.__version__
    except Exception: pass
    return v

def download(url, dest):
    import urllib.request
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("  deja present:", dest); return
    tmp = dest + ".part"
    print("  telechargement:", url)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0; t0 = time.time()
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b); done += len(b)
            if total and time.time() - t0 > 15:
                print(f"    {done/1e9:.2f}/{total/1e9:.2f} Go"); t0 = time.time()
    os.replace(tmp, dest)

# ----------------------------------------------------------------------------
# 1. Datasets
# ----------------------------------------------------------------------------
def list_isic(img_dir, gt_dir):
    imgs = {re.match(r"(ISIC_\d+)\.jpg$", os.path.basename(p)).group(1): p
            for p in glob.glob(os.path.join(img_dir, "**", "ISIC_*.jpg"), recursive=True)
            if re.match(r"ISIC_\d+\.jpg$", os.path.basename(p))}
    gts = {re.match(r"(ISIC_\d+)_segmentation\.png$", os.path.basename(p)).group(1): p
           for p in glob.glob(os.path.join(gt_dir, "**", "ISIC_*_segmentation.png"), recursive=True)}
    ids = sorted(set(imgs) & set(gts))
    return [(i, imgs[i], gts[i]) for i in ids]

def list_ph2(root):
    imgs, gts = {}, {}
    for p in sorted(glob.glob(os.path.join(root, "**", "*.bmp"), recursive=True)):
        b = os.path.basename(p)
        m = re.match(r"(IMD\d{3})\.bmp$", b, re.I)
        if m: imgs.setdefault(m.group(1).upper(), p)
        m = re.match(r"(IMD\d{3})_lesion\.bmp$", b, re.I)
        if m: gts.setdefault(m.group(1).upper(), p)
    ids = sorted(set(imgs) & set(gts))
    return [(i, imgs[i], gts[i]) for i in ids]

def get_dataset(root, name):
    if name == "isic_val":
        return list_isic(os.path.join(root, "isic_val_img"), os.path.join(root, "isic_val_gt"))
    if name == "isic_test":
        return list_isic(os.path.join(root, "isic_test_img"), os.path.join(root, "isic_test_gt"))
    if name == "ph2":
        return list_ph2(os.path.join(root, "ph2"))
    raise ValueError(name)

def stage_download(a):
    os.makedirs(a.data, exist_ok=True)
    manifest = {}
    keys = ["isic_val_img", "isic_val_gt", "isic_test_gt", "ph2"] + ([] if a.skip_test_images else ["isic_test_img"])
    for k in keys:
        z = os.path.join(a.data, k + ".zip")
        download(URLS[k], z)
        manifest[k] = {"url": URLS[k], "sha256": sha256(z), "bytes": os.path.getsize(z)}
        out = os.path.join(a.data, k)
        if not os.path.isdir(out):
            print("  extraction:", z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out)
        if a.delete_zips: os.remove(z)
    for n in ["isic_val", "isic_test", "ph2"]:
        manifest[n + "_n_pairs"] = len(get_dataset(a.data, n))
    json.dump(manifest, open(os.path.join(a.data, "download_manifest.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in manifest.items() if k.endswith("n_pairs")}, indent=2))

# ----------------------------------------------------------------------------
# 2. Preprocessing (Section 'Dataset and Preprocessing Protocol')
# ----------------------------------------------------------------------------
def read_rgb(p):
    import cv2
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: raise IOError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

def read_mask(p):
    import cv2
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None: raise IOError(p)
    return m > 127

def crop_black_frame(rgb, thr=25, frac=0.6):
    """Step 1a: remove black frame rows/columns."""
    g = rgb.mean(2)
    dark = g < thr
    rows = np.where(dark.mean(1) < frac)[0]; cols = np.where(dark.mean(0) < frac)[0]
    if len(rows) < 10 or len(cols) < 10:
        return (0, rgb.shape[0], 0, rgb.shape[1])
    return (rows[0], rows[-1] + 1, cols[0], cols[-1] + 1)

def vignette_mask(rgb, thr=30):
    """Step 1b: dark dermoscope vignette (border-connected dark pixels)."""
    import cv2
    g = rgb.mean(2).astype(np.float32)
    dark = (g < thr).astype(np.uint8)
    n, lab = cv2.connectedComponents(dark, connectivity=8)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    m = np.isin(lab, list(border)) if border else np.zeros_like(dark, bool)
    if m.any():
        m = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return m

def to_scalar(rgb, mode):
    """Colour -> scalar field u (W8). rgb uint8."""
    import cv2
    if mode == "gray":   # ITU-R BT.601 luminance
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if mode == "blue":
        return rgb[..., 2].copy()
    if mode == "labL":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    raise ValueError(mode)

def preprocess(rgb, cfg):
    import cv2
    r0, r1, c0, c1 = crop_black_frame(rgb)
    im = rgb[r0:r1, c0:c1].copy()
    # work on a moderate resolution for preprocessing (long side 1024) for speed
    s = 1024 / max(im.shape[:2])
    small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
    vig = vignette_mask(small)
    if vig.any() and (~vig).any():
        med = np.median(small[~vig], axis=0)
        small = small.copy(); small[vig] = med.astype(np.uint8)
    # Step 2: DullRazor-type hair removal
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (cfg["hair_kernel"], cfg["hair_kernel"]))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)
    _, hair = cv2.threshold(bh, cfg["hair_thr"], 255, cv2.THRESH_BINARY)
    clean = cv2.inpaint(small, hair, cfg["inpaint_radius"], cv2.INPAINT_TELEA)
    # colour reduction + Step 3: CLAHE
    sc = to_scalar(clean, cfg["color"])
    cl = (cv2.createCLAHE(clipLimit=cfg["clahe_clip"], tileGridSize=(cfg["clahe_tiles"],) * 2).apply(sc)
          if cfg.get("clahe", True) else sc)
    # Step 4: resize
    u0 = cv2.resize(cl, (cfg["size"], cfg["size"]), interpolation=cv2.INTER_LINEAR).astype(np.float64) / 255.0
    vig256 = cv2.resize(vig.astype(np.uint8), (cfg["size"],) * 2, interpolation=cv2.INTER_NEAREST) > 0
    info = {"crop": (int(r0), int(r1), int(c0), int(c1)),
            "hair_frac": float((hair > 0).mean()), "vignette_frac": float(vig.mean())}
    return u0, vig256, info

# ----------------------------------------------------------------------------
# 3. The coupled scheme (Algorithm 1)
# ----------------------------------------------------------------------------
def grad_c(a):
    """Central-difference gradient magnitude (Neumann)."""
    p = np.pad(a, 1, mode="edge")
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) / 2.0
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) / 2.0
    return np.hypot(gx, gy)

def neighbours(a):
    p = np.pad(a, 1, mode="edge")   # homogeneous Neumann: zero flux at boundary
    return p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, 2:], p[1:-1, :-2]  # N, S, E, W

def div_flux(a, coef_faces):
    """sum over 4 faces of c_face * (a_nb - a)  (5-point conservative stencil)."""
    out = np.zeros_like(a)
    for nb, c in zip(neighbours(a), coef_faces):
        out += c * (nb - a)
    return out

def face_avg(k):
    return [(k + nb) / 2.0 for nb in neighbours(k)]

def kmeans2(u, centers=None, mask=None, iters=50):
    """Lloyd's K-means with K=2 on intensities (exact for 1-D). Lesion = darker cluster."""
    v = u[mask] if mask is not None else u.ravel()
    if centers is None:
        centers = np.percentile(v, [10, 90]).astype(float)
    c0, c1 = sorted(centers)
    for _ in range(iters):
        t = 0.5 * (c0 + c1)
        lo, hi = v[v <= t], v[v > t]
        if lo.size == 0 or hi.size == 0: break
        n0, n1 = lo.mean(), hi.mean()
        if abs(n0 - c0) < 1e-7 and abs(n1 - c1) < 1e-7: break
        c0, c1 = n0, n1
    S = u <= 0.5 * (c0 + c1)
    if mask is not None: S &= mask
    return S, (c0, c1)

def gauss(a, s):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(a, s, mode="nearest")  # separable -> O(N) (answers W9)

def coupled_scheme(u0, cfg, valid=None, use_adapt=True, use_feedback=True, trace=False):
    """Returns S (bool), n_iter, traces. use_adapt: kappa(S); use_feedback: alpha*R_reg."""
    u = u0.copy()
    kappa0 = max(np.percentile(grad_c(u0), cfg["kappa_pct"]), 1e-6)
    if cfg["beta_mode"] == "variance":
        beta = float(u0.var() / 0.25)
    else:
        beta = cfg["beta"]
    alpha = cfg["alpha"] if use_feedback else 0.0
    S, cen = kmeans2(u, mask=valid)
    dS_tr, du_tr = [], []
    n = 0
    for n in range(1, cfg["n_max"] + 1):
        Ss = gauss(S.astype(float), cfg["sigma"])                       # Step 1
        if use_adapt:                                                   # Step 2
            gS = grad_c(Ss)
            f = 1.0 - gS / (gS.max() + cfg["eta"])
            kappa = kappa0 * (1.0 + beta * f)
        else:
            kappa = np.full_like(u, kappa0)
        # Step 3: D_diff, Perona-Malik g(s;k)=1/(1+(s/k)^2) on face differences
        kf = face_avg(kappa)
        cf = [1.0 / (1.0 + ((nb - u) / k) ** 2) for nb, k in zip(neighbours(u), kf)]
        D = div_flux(u, cf)
        if alpha > 0:
            warg = grad_c(Ss) if cfg["w_arg"] == "grad" else Ss
            w = np.exp(-warg ** 2 / (2 * cfg["sigma_w"] ** 2))
            R = div_flux(Ss, face_avg(w))
        else:
            R = 0.0
        un = u + cfg["dt"] * (D + alpha * R)
        Sn, cen = kmeans2(un, centers=cen, mask=valid)                  # Step 4
        dS = float(np.mean(Sn != S))                                    # Step 5
        if trace:
            dS_tr.append(dS); du_tr.append(float(np.sqrt(np.mean((un - u) ** 2))))
        u, S = un, Sn
        if dS < cfg["eps_stop"]: break
    return S, n, {"dS": dS_tr, "du": du_tr, "kappa0": float(kappa0), "beta": float(beta)}

def postprocess(S, min_cc=10, lcc=False):
    import cv2
    m = S.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_cc
    m = keep[lab].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if lcc and m.any():   # main-component step (+MC, reported in the paper): central component + hole filling
        from scipy.ndimage import binary_fill_holes
        n, lab = cv2.connectedComponents(m, connectivity=8)
        h, w = m.shape; yy, xx = np.mgrid[:h, :w]
        wc = np.exp(-(((yy - h / 2) / h) ** 2 + ((xx - w / 2) / w) ** 2) / (2 * 0.25 ** 2))
        score = np.bincount(lab.ravel(), weights=wc.ravel(), minlength=n); score[0] = -1
        m = binary_fill_holes(lab == int(np.argmax(score))).astype(np.uint8)
    return m > 0

VARIANTS = {
    # name : description   (each variant is also reported with suffix _LCC = extra post-processing:
    #                       centre-weighted main component + hole filling = +MC, reported in the paper)
    "OTSU": "Otsu threshold on u0 (classical baseline)",
    "KM": "K-means (K=2) on u0, no diffusion",
    "PM": "Perona-Malik with fixed kappa0 + K-means, no coupling (alpha=0, beta=0)",
    "NOFB": "Adaptive conductance, no discrete feedback (alpha=0)",
    "NOADAPT": "Discrete feedback, fixed conductance (beta=0)",
    "FULL": "Complete model (Algorithm 1)",
}
ALL_NAMES = [v for b in VARIANTS for v in (b, b + "_LCC")]

def run_variant(name, u0, valid, cfg, trace=False):
    import cv2
    tr = {}; n = 0
    t0 = time.perf_counter()
    if name == "OTSU":
        x = (u0 * 255).astype(np.uint8)
        t, _ = cv2.threshold(x[valid] if valid is not None else x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        S = (x <= t) & (valid if valid is not None else True)
    elif name == "KM":
        S, _ = kmeans2(u0, mask=valid)
    elif name == "PM":
        S, n, tr = coupled_scheme(u0, cfg, valid, use_adapt=False, use_feedback=False, trace=trace)
    elif name == "NOFB":
        S, n, tr = coupled_scheme(u0, cfg, valid, use_adapt=True, use_feedback=False, trace=trace)
    elif name == "NOADAPT":
        S, n, tr = coupled_scheme(u0, cfg, valid, use_adapt=False, use_feedback=True, trace=trace)
    elif name == "FULL":
        S, n, tr = coupled_scheme(u0, cfg, valid, use_adapt=True, use_feedback=True, trace=trace)
    else:
        raise ValueError(name)
    dt = time.perf_counter() - t0
    return {name: postprocess(S, cfg["min_cc"]), name + "_LCC": postprocess(S, cfg["min_cc"], lcc=True)}, n, dt, tr

# ----------------------------------------------------------------------------
# 4. Metrics (computed at ORIGINAL ground-truth resolution)
# ----------------------------------------------------------------------------
def to_full(S, info, shape):
    import cv2
    r0, r1, c0, c1 = info["crop"]
    m = cv2.resize(S.astype(np.uint8), (c1 - c0, r1 - r0), interpolation=cv2.INTER_NEAREST)
    full = np.zeros(shape, bool); full[r0:r1, c0:c1] = m > 0
    return full

def overlap(P, G):
    tp = np.sum(P & G); fp = np.sum(P & ~G); fn = np.sum(~P & G); tn = np.sum(~P & ~G)
    d = lambda a, b: float(a / b) if b > 0 else float("nan")
    return {"dice": d(2 * tp, 2 * tp + fp + fn) if (tp + fp + fn) else 1.0,
            "iou": d(tp, tp + fp + fn) if (tp + fp + fn) else 1.0,
            "sensitivity": d(tp, tp + fn), "specificity": d(tn, tn + fp),
            "precision": d(tp, tp + fp), "accuracy": d(tp + tn, tp + tn + fp + fn)}

def boundary_metrics(P, G, long_side=512):
    """HD95 and ASSD in pixels of an image rescaled to long side = 512."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    s = long_side / max(G.shape)
    sz = (max(1, round(G.shape[1] * s)), max(1, round(G.shape[0] * s)))
    p = cv2.resize(P.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    g = cv2.resize(G.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST) > 0
    if not p.any() or not g.any(): return {"hd95": float("nan"), "assd": float("nan")}
    k = np.ones((3, 3), np.uint8)
    er = lambda m: cv2.erode(m.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    bp = p & ~er(p); bg = g & ~er(g)
    if not bp.any() or not bg.any(): return {"hd95": float("nan"), "assd": float("nan")}
    dp = distance_transform_edt(~bp); dg = distance_transform_edt(~bg)
    a = dg[bp]; b = dp[bg]
    return {"hd95": float(max(np.percentile(a, 95), np.percentile(b, 95))),
            "assd": float((a.sum() + b.sum()) / (a.size + b.size))}

def image_features(u0, G, info, size):
    """Descriptors for stratified analysis (R2)."""
    import cv2
    r0, r1, c0, c1 = info["crop"]
    g = cv2.resize(G[r0:r1, c0:c1].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST) > 0
    area = float(G.mean())
    if g.any() and (~g).any():
        contrast = float(abs(u0[~g].mean() - u0[g].mean()) / (u0.std() + 1e-9))
    else:
        contrast = float("nan")
    cnts, _ = cv2.findContours(G.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        c = max(cnts, key=cv2.contourArea); A = cv2.contourArea(c); P = cv2.arcLength(c, True)
        irr = float(P ** 2 / (4 * math.pi * A)) if A > 0 else float("nan")
    else:
        irr = float("nan")
    touches = bool(G[0].any() or G[-1].any() or G[:, 0].any() or G[:, -1].any())
    return {"gt_area_frac": area, "contrast": contrast, "irregularity": irr,
            "touches_border": touches, "hair_frac": info["hair_frac"], "vignette_frac": info["vignette_frac"]}

# ----------------------------------------------------------------------------
# 5. Workers
# ----------------------------------------------------------------------------
_G = {}
def _init(cfg, variants, trace, mask_dir):
    _G.update(cfg=cfg, variants=variants, trace=trace, mask_dir=mask_dir)

def _process(item):
    import cv2
    iid, ip, gp = item
    cfg = _G["cfg"]
    try:
        rgb = read_rgb(ip); G = read_mask(gp)
        if G.shape != rgb.shape[:2]:
            G = cv2.resize(G.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        u0, vig, info = preprocess(rgb, cfg)
        valid = ~vig if vig.any() else None
        feats = image_features(u0, G, info, cfg["size"])
        rows, traces = [], {}
        for v in _G["variants"]:
            outs, n, dt, tr = run_variant(v, u0, valid, cfg, trace=_G["trace"] and v == "FULL")
            if tr and tr.get("dS"): traces[v] = tr
            for name, S in outs.items():
                P = to_full(S, info, G.shape)
                r = {"id": iid, "variant": name, "n_iter": n, "time_s": dt}
                r.update(overlap(P, G)); r.update(boundary_metrics(P, G)); r.update(feats)
                if tr: r["kappa0"] = tr.get("kappa0"); r["beta_used"] = tr.get("beta")
                rows.append(r)
                if _G["mask_dir"] and v == "FULL":
                    cv2.imwrite(os.path.join(_G["mask_dir"], f"{iid}_{name}.png"), (P * 255).astype(np.uint8))
        return rows, traces, None
    except Exception as e:
        return [], {}, f"{iid}: {type(e).__name__}: {e}"

def evaluate(items, cfg, variants, workers, trace=False, mask_dir=None, desc=""):
    import pandas as pd
    if mask_dir: os.makedirs(mask_dir, exist_ok=True)
    rows, traces, errs = [], {}, []
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(cfg, variants, trace, mask_dir)) as pool:
        for k, (r, tr, e) in enumerate(pool.imap_unordered(_process, items, chunksize=2), 1):
            rows += r
            if e: errs.append(e)
            for v, t in tr.items(): traces.setdefault(v, []).append(t)
            if k % 25 == 0 or k == len(items):
                print(f"  [{desc}] {k}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    if errs: print("  ERREURS:", *errs[:10], sep="\n   ")
    return pd.DataFrame(rows), traces, errs

# ----------------------------------------------------------------------------
# 6. Validation stage
# ----------------------------------------------------------------------------
def stage_val(a):
    import pandas as pd
    out = os.path.join(a.out, "validation"); os.makedirs(out, exist_ok=True)
    items = get_dataset(a.data, "isic_val")
    if a.limit: items = items[: a.limit]
    print(f"Validation ISIC 2017: {len(items)} images")
    base = dict(PUBLISHED)
    # (i) unspecified choices: colour reduction x beta mode, at the published alpha=0.2
    grid = []
    for color in ["gray", "blue", "labL"]:
      for bm in ["fixed", "variance"]:
        for clahe in [True, False]:
            c = dict(base, color=color, beta_mode=bm, clahe=clahe)
            dfa, _, _ = evaluate(items, c, ["FULL"], a.workers, desc=f"{color}/{bm}/clahe={clahe}")
            df = dfa[dfa.variant == "FULL"]; dl = dfa[dfa.variant == "FULL_LCC"]
            grid.append({"mean_dice_LCC": dl.dice.mean(), "color": color, "beta_mode": bm, "clahe": clahe, "mean_dice": df.dice.mean(),
                         "median_dice": df.dice.median(), "mean_sens": df.sensitivity.mean(),
                         "mean_spec": df.specificity.mean(), "n": len(df)})
            dfa.to_csv(os.path.join(out, f"val_FULL_{color}_{bm}_clahe{int(clahe)}.csv"), index=False)
    g = pd.DataFrame(grid).sort_values("mean_dice", ascending=False)
    g.to_csv(os.path.join(out, "val_choice_grid.csv"), index=False); print(g.to_string(index=False))
    best = g.iloc[0]
    cfg = dict(base, color=str(best.color), beta_mode=str(best.beta_mode), clahe=bool(best.clahe))
    # (ii) alpha sweep (Fig. 2, validation set, with per-image dispersion)
    sweep = []
    for al in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        df, _, _ = evaluate(items, dict(cfg, alpha=al), ["FULL"], a.workers, desc=f"alpha={al}")
        df["alpha"] = al; sweep.append(df)
    sw = pd.concat(sweep); sw.to_csv(os.path.join(out, "val_alpha_sweep_per_image.csv"), index=False)
    print(sw.groupby(["variant", "alpha"])[["dice", "sensitivity", "specificity", "hd95"]].mean().round(4).to_string())
    # alpha is NOT re-tuned by default: the manuscript value 0.2 is kept (pre-specified).
    if a.tune_alpha:
        cfg["alpha"] = float(sw[sw.variant == "FULL"].groupby("alpha").dice.mean().idxmax())
    frozen = {"config": cfg, "config_hash": cfg_hash(cfg), "selected_on": "ISIC2017 validation",
              "n_val": len(items), "tune_alpha": bool(a.tune_alpha), "env": env_versions(),
              "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(frozen, open(os.path.join(a.out, "frozen_config.json"), "w"), indent=2)
    print("Configuration figee:", json.dumps(cfg))

# ----------------------------------------------------------------------------
# 7. Test stage
# ----------------------------------------------------------------------------
def stage_test(a):
    fz = os.path.join(a.out, "frozen_config.json")
    if a.published or not os.path.exists(fz):
        cfg = dict(PUBLISHED); print("Configuration PUBLIEE (non figee sur validation)")
    else:
        cfg = json.load(open(fz))["config"]; print("Configuration figee:", fz)
    variants = a.variants.split(",")
    for ds in a.datasets.split(","):
        items = get_dataset(a.data, ds)
        if a.limit: items = items[: a.limit]
        print(f"{ds}: {len(items)} images, variantes {variants}")
        out = os.path.join(a.out, ds); os.makedirs(out, exist_ok=True)
        df, traces, errs = evaluate(items, cfg, variants, a.workers, trace=True,
                                    mask_dir=os.path.join(out, "masks_FULL"), desc=ds)
        df.to_csv(os.path.join(out, "per_image.csv"), index=False)
        json.dump(traces, open(os.path.join(out, "traces_FULL.json"), "w"))
        json.dump({"config": cfg, "config_hash": cfg_hash(cfg), "n_items": len(items),
                   "n_errors": len(errs), "errors": errs, "env": env_versions(),
                   "script_sha256": sha256(os.path.abspath(__file__)),
                   "date": time.strftime("%Y-%m-%d %H:%M:%S")},
                  open(os.path.join(out, "run_manifest.json"), "w"), indent=2)
        print(df.groupby("variant")[["dice", "iou", "sensitivity", "specificity", "hd95", "n_iter", "time_s"]]
              .mean().round(4).to_string())

# ----------------------------------------------------------------------------
# 8. Analysis
# ----------------------------------------------------------------------------
def boot_ci(x, reps=2000, seed=381399):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if x.size == 0: return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = x[r.integers(0, x.size, (reps, x.size))].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (m - k) * p[i])); adj[i] = run
    return adj

def stage_analyze(a):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import wilcoxon
    plt.rcParams.update({"font.family": "serif", "font.size": 11})
    ana = os.path.join(a.out, "analysis"); os.makedirs(ana, exist_ok=True)
    metrics = ["dice", "iou", "sensitivity", "specificity", "precision", "accuracy", "hd95"]
    ext = {}
    report = []
    for ds in ["isic_test", "ph2"]:
        f = os.path.join(a.out, ds, "per_image.csv")
        if not os.path.exists(f): continue
        df = pd.read_csv(f)
        # --- summary table
        summ = []
        for v, d in df.groupby("variant", sort=False):
            r = {"variant": v, "n": len(d)}
            for m in metrics:
                r[m + "_mean"] = d[m].mean(); r[m + "_sd"] = d[m].std(); r[m + "_median"] = d[m].median()
            lo, hi = boot_ci(d.dice); r["dice_ci_lo"], r["dice_ci_hi"] = lo, hi
            r["dice_lt_0.6"] = int((d.dice < 0.6).sum()); r["n_iter_mean"] = d.n_iter.mean(); r["time_mean_s"] = d.time_s.mean()
            summ.append(r)
        S = pd.DataFrame(summ); S.to_csv(os.path.join(ana, f"{ds}_summary.csv"), index=False)
        # --- paired comparisons: reference FULL (manuscript pipeline) and FULL_LCC (extra post-processing)
        piv = df.pivot(index="id", columns="variant", values="dice")
        extd = {m: e["dice"].reindex(piv.index) for m, e in ext.get(ds, {}).items()}
        comp = []
        for ref in ["FULL", "FULL_LCC"]:
            if ref not in piv: continue
            others = {v: piv[v] for v in piv.columns if v != ref}; others.update(extd)
            block = []
            for v, x in others.items():
                j = pd.concat([piv[ref], x], axis=1).dropna(); dlt = j.iloc[:, 0] - j.iloc[:, 1]
                try: p = wilcoxon(j.iloc[:, 0], j.iloc[:, 1]).pvalue
                except Exception: p = np.nan
                lo, hi = boot_ci(dlt)
                block.append({"comparison": f"{ref} - {v}", "n": len(j), "mean_diff": dlt.mean(), "ci_lo": lo, "ci_hi": hi,
                              "median_diff": dlt.median(), "ref_better": int((dlt > 0).sum()),
                              "ref_worse": int((dlt < 0).sum()), "wilcoxon_p": p})
            B = pd.DataFrame(block); B["holm_p"] = holm(B.wilcoxon_p.fillna(1).values); comp.append(B)
        C = pd.concat(comp) if comp else pd.DataFrame()
        C.to_csv(os.path.join(ana, f"{ds}_paired.csv"), index=False)
        # --- stratified (R2): tertiles of lesion area, contrast, hair, irregularity
        strat = []
        for ref in ["FULL", "FULL_LCC"]:
          full = df[df.variant == ref].copy()
          for feat in ["gt_area_frac", "contrast", "hair_frac", "irregularity"]:
            try: full["bin"] = pd.qcut(full[feat], 3, labels=["low", "mid", "high"])
            except Exception: continue
            for b, d in full.groupby("bin", observed=True):
                strat.append({"variant": ref, "feature": feat, "tertile": b, "n": len(d), "dice": d.dice.mean(),
                              "sensitivity": d.sensitivity.mean(), "specificity": d.specificity.mean(),
                              "hd95": d.hd95.mean()})
        full = df[df.variant == "FULL"].copy()
        for b, d in full.groupby("touches_border"):
            strat.append({"variant": "FULL", "feature": "touches_border", "tertile": str(b), "n": len(d), "dice": d.dice.mean(),
                          "sensitivity": d.sensitivity.mean(), "specificity": d.specificity.mean(), "hd95": d.hd95.mean()})
        pd.DataFrame(strat).to_csv(os.path.join(ana, f"{ds}_stratified.csv"), index=False)
        # --- R3: does high specificity come with boundary erosion? (under-segmentation ratio)
        full["area_ratio_pred_gt"] = (full.sensitivity / full.precision.replace(0, np.nan))
        full[["id", "dice", "sensitivity", "precision", "specificity", "area_ratio_pred_gt", "hd95",
              "gt_area_frac", "contrast", "hair_frac"]].sort_values("dice").to_csv(
            os.path.join(ana, f"{ds}_FULL_sorted_failures.csv"), index=False)
        # --- figures: boxplot per variant
        order = [v for v in ALL_NAMES if v in piv.columns] + [m for m in extd]
        for m in extd: piv[m] = extd[m]
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.boxplot([piv[v].dropna() for v in order], tick_labels=order, showmeans=True); ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel("Dice"); ax.set_title(f"{ds}: ablation (N={len(piv)})"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(ana, f"{ds}_ablation_boxplot.png"), dpi=300); plt.close(fig)
        # --- convergence traces (cf. Fig. 8)
        tf = os.path.join(a.out, ds, "traces_FULL.json")
        if os.path.exists(tf):
            tr = json.load(open(tf)).get("FULL", [])
            if tr:
                L = 150
                def mat(key):
                    M = np.full((len(tr), L), np.nan)
                    for i, t in enumerate(tr): M[i, :len(t[key])] = t[key][:L]
                    return M
                fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
                for ax, key, lab in [(axs[0], "dS", r"$\Delta S^n$ (fraction of changed labels)"),
                                     (axs[1], "du", r"$\|u^{n+1}-u^n\|_{2}/\sqrt{|\Omega|}$")]:
                    M = mat(key); it = np.arange(1, L + 1)
                    med = np.nanmedian(M, 0); q1 = np.nanpercentile(M, 25, 0); q3 = np.nanpercentile(M, 75, 0)
                    ax.semilogy(it, med, "b-", lw=2, label="median")
                    ax.fill_between(it, q1, q3, alpha=.3, label="IQR")
                    if key == "dS": ax.axhline(PUBLISHED["eps_stop"], color="r", ls="--", label=r"$\epsilon_{stop}$")
                    ax.set_xlabel("Iteration n"); ax.set_ylabel(lab); ax.grid(alpha=.3); ax.legend()
                fig.tight_layout(); fig.savefig(os.path.join(ana, f"{ds}_convergence.png"), dpi=300); plt.close(fig)
        # --- LaTeX table
        with open(os.path.join(ana, f"{ds}_table.tex"), "w") as fh:
            fh.write("\\begin{tabular}{lccccc}\n\\toprule\nVariant & Dice & Sensitivity & Specificity & Precision & HD95 \\\\\n\\midrule\n")
            for _, r in S.iterrows():
                fh.write(f"{r.variant} & {r.dice_mean:.3f} $\\pm$ {r.dice_sd:.3f} & {r.sensitivity_mean:.3f} & "
                         f"{r.specificity_mean:.3f} & {r.precision_mean:.3f} & {r.hd95_mean:.1f} \\\\\n")
            fh.write("\\bottomrule\n\\end{tabular}\n")
        report.append(f"\n===== {ds} =====\n" + S[["variant", "n", "dice_mean", "dice_ci_lo", "dice_ci_hi", "dice_median",
                       "sensitivity_mean", "specificity_mean", "precision_mean", "hd95_mean", "dice_lt_0.6",
                       "n_iter_mean"]].round(4).to_string(index=False)
                      + "\n\n" + (C.round(4).to_string(index=False) if len(C) else ""))
    # --- alpha sweep figure (validation, cf. Fig. 2)
    sf = os.path.join(a.out, "validation", "val_alpha_sweep_per_image.csv")
    if os.path.exists(sf):
        swa = pd.read_csv(sf); sw = swa[swa.variant == "FULL"]; g = sw.groupby("alpha")
        gl = swa[swa.variant == "FULL_LCC"].groupby("alpha")
        mu = g.dice.mean(); ci = g.dice.apply(lambda x: boot_ci(x))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(mu.index, mu.values, yerr=[mu.values - [c[0] for c in ci], [c[1] for c in ci] - mu.values],
                    fmt="ko-", capsize=3, label="mean Dice, 95% bootstrap CI")
        if len(gl): ax.plot(gl.dice.mean().index, gl.dice.mean().values, "o-", color="green", label="mean Dice (+main component)")
        ax.plot(g.sensitivity.mean().index, g.sensitivity.mean().values, "s--", label="sensitivity")
        ax.plot(g.specificity.mean().index, g.specificity.mean().values, "^--", label="specificity")
        ax.set_xlabel(r"Coupling strength $\alpha$"); ax.set_ylabel("Score")
        ax.set_title(f"ISIC 2017 validation (N={sw.id.nunique()})"); ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(ana, "val_alpha_sweep.png"), dpi=300); plt.close(fig)
        report.append("\n===== alpha sweep (validation) =====\n" +
                      swa.groupby(["variant", "alpha"])[["dice", "sensitivity", "specificity", "hd95"]].mean().round(4).to_string())
    txt = "\n".join(report); open(os.path.join(ana, "REPORT.txt"), "w").write(txt); print(txt)

# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["download", "val", "test", "analyze", "selftest"])
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--limit", type=int, default=0, help="debug: first N images only")
    p.add_argument("--datasets", default="isic_test,ph2")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--published", action="store_true", help="ignore frozen config, use manuscript values")
    p.add_argument("--tune_alpha", action="store_true", help="select alpha on validation (default: keep 0.2)")
    p.add_argument("--skip_test_images", action="store_true")
    p.add_argument("--delete_zips", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"download": stage_download, "val": stage_val, "test": stage_test,
     "analyze": stage_analyze, "selftest": stage_selftest}[a.stage](a)

def stage_selftest(a):
    """Synthetic lesion: checks that the pipeline runs end-to-end."""
    import cv2
    rng = np.random.default_rng(0); H, W = 480, 640
    img = np.full((H, W, 3), (200, 160, 150), np.uint8)
    yy, xx = np.mgrid[:H, :W]
    G = ((xx - 330) / 170.) ** 2 + ((yy - 240) / 120.) ** 2 < 1
    img[G] = (110, 70, 60)
    img = np.clip(img + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)
    for _ in range(15):
        x0, y0 = rng.integers(0, W), rng.integers(0, H)
        cv2.line(img, (int(x0), int(y0)), (int(x0 + rng.integers(-200, 200)), int(y0 + rng.integers(-200, 200))), (20, 15, 10), 2)
    img[(xx - 320) ** 2 / 360. ** 2 + (yy - 240) ** 2 / 300. ** 2 > 1] = 0  # vignette
    d = os.path.join(a.out, "selftest"); os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, "ISIC_0000001.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(d, "ISIC_0000001_segmentation.png"), (G * 255).astype(np.uint8))
    _init(dict(PUBLISHED), list(VARIANTS), True, None)
    rows, tr, e = _process(("ISIC_0000001", os.path.join(d, "ISIC_0000001.jpg"), os.path.join(d, "ISIC_0000001_segmentation.png")))
    if e: print(e); sys.exit(1)
    for r in rows:
        print(f"{r['variant']:9s} dice={r['dice']:.3f} sens={r['sensitivity']:.3f} spec={r['specificity']:.3f} "
              f"hd95={r['hd95']:.1f} iters={r['n_iter']} t={r['time_s']:.2f}s")

if __name__ == "__main__":
    main()
