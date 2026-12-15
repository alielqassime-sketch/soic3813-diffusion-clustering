"""Empirical range of the iterates u^n and of the feedback source R^n (complete model).
Usage: python measure_range.py --data DATA --cfg frozen_config.json --dataset ph2 --code soic3813_pde.py"""
import argparse, json, sys, os, importlib.util, numpy as np
from multiprocessing import Pool
ap = argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--cfg'); ap.add_argument('--dataset', default='ph2')
ap.add_argument('--code', default='soic3813_pde.py'); a = ap.parse_args()
spec = importlib.util.spec_from_file_location('m', a.code); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cfg = json.load(open(a.cfg)); cfg = cfg.get('config', cfg)
def one(item):
    _, ip, _ = item
    u0, vig, _ = m.preprocess(m.read_rgb(ip), cfg)
    valid = ~vig if vig.any() else None
    u = u0.copy(); k0 = max(np.percentile(m.grad_c(u0), cfg['kappa_pct']), 1e-6)
    S, cen = m.kmeans2(u, mask=valid); lo, hi, rmax = u.min(), u.max(), 0.0
    for n in range(cfg['n_max']):
        Ss = m.gauss(S.astype(float), cfg['sigma']); gS = m.grad_c(Ss)
        kap = k0 * (1 + cfg['beta'] * (1 - gS / (gS.max() + cfg['eta'])))
        cf = [1 / (1 + ((nb - u) / k) ** 2) for nb, k in zip(m.neighbours(u), m.face_avg(kap))]
        warg = gS if cfg['w_arg'] == 'grad' else Ss
        R = m.div_flux(Ss, m.face_avg(np.exp(-warg ** 2 / (2 * cfg['sigma_w'] ** 2))))
        u = u + cfg['dt'] * (m.div_flux(u, cf) + cfg['alpha'] * R)
        S, cen = m.kmeans2(u, centers=cen, mask=valid)
        lo, hi, rmax = min(lo, u.min()), max(hi, u.max()), max(rmax, np.abs(R).max())
    return u0.min(), u0.max(), lo, hi, rmax
if __name__ == '__main__':
    items = m.get_dataset(a.data, a.dataset)
    with Pool(os.cpu_count()) as p: r = np.array(p.map(one, items))
    print(f'{a.dataset}: n={len(r)}  min u^n={r[:,2].min():.4f}  max u^n={r[:,3].max():.4f}  '
          f'images leaving [0,1]: {int(((r[:,2]<0)|(r[:,3]>1)).sum())}  max|R|={r[:,4].max():.4f} (median {np.median(r[:,4]):.4f})  median max u^n={np.median(r[:,3]):.4f}  p90 max u^n={np.percentile(r[:,3],90):.4f}')
