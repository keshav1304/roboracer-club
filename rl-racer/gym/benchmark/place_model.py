"""Place a track model in AutoDRIVE's world frame. Writes tracks/<track>/placement.npz (world = A @ model + b).

  python place_model.py icra_2025 --lidar ../../autodrive/tracks/icra_2025/icra_2025_scans.npy
  python place_model.py iros_2024 --scan-log pp_iros_2024_scans.npz     # pp_autodrive.py --scans log
  python place_model.py cdc_2024 --paths rl_cdc_2024.npz                 # eval_ppo.py / pp_autodrive.py logs

--lidar / --scan-log: LiDAR hits in the world frame. Tries the 8 axis orientations, a coarse translation by grid
correlation, then rigid ICP. Median wall error 5-9 cm on IROS 2026, ICRA 2025 and CDC-TF 2025.
--paths: where the car drove. Every model so far sits at -90 deg, reflected; the rotation is tuned +-2 deg and the
translation (FFT correlation) puts the most driven points 0.2-1.6 m from a wall. Needs a full lap to be reliable:
on ICRA 2025 it lands within 0.1 m of the LiDAR fit.
"""
import argparse, os
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from tracks_info import HERE, TRACKS


def raster(p, lo, shape, res):
    g = np.zeros(shape); ij = ((p - lo) / res).astype(int)
    ok = (ij >= 0).all(1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1]); g[ij[ok, 0], ij[ok, 1]] = 1
    return g


def fit_lidar(model, world, res=0.1):
    tree, best = cKDTree(world), None
    for k in range(4):
        for refl in (1, -1):
            c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
            R = np.array([[c, -s], [s, c]]) @ np.diag([1, refl])
            p = model @ R.T
            lo = np.minimum(p.min(0), world.min(0)) - 30; hi = np.maximum(p.max(0), world.max(0)) + 30
            shape = tuple(np.ceil((hi - lo) / res).astype(int))
            cc = fftconvolve(raster(world, lo, shape, res), raster(p, lo, shape, res)[::-1, ::-1], mode='same')
            i, j = np.unravel_index(np.argmax(cc), cc.shape)
            t = (np.array([i, j]) - np.array(shape) // 2) * res
            q, A, b = p + t, R.copy(), t.copy()
            for _ in range(40):                                                  # rigid ICP
                d, n = tree.query(q, distance_upper_bound=0.5)
                ok = np.isfinite(d)
                if ok.sum() < 50:
                    break
                P, Q = q[ok], world[n[ok]]
                mp, mq = P.mean(0), Q.mean(0)
                U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
                Rr = (U @ Vt).T
                if np.linalg.det(Rr) < 0:
                    Vt[-1] *= -1; Rr = (U @ Vt).T
                q = (q - mp) @ Rr.T + mq
                A, b = Rr @ A, Rr @ (b - mp) + mq
            d, _ = tree.query(q)
            if best is None or np.mean(d < 0.15) > best[0]:
                best = (np.mean(d < 0.15), A, b, float(np.median(d)))
    sc, A, b, med = best
    print(f'{sc:.0%} of model walls within 0.15 m of a LiDAR hit, median {med:.3f} m')
    return A, b


def fit_paths(walls, path, res=0.05):
    path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 0.05]]
    pl = path.min(0); P = np.zeros(tuple(np.ceil((path.max(0) - pl) / res).astype(int) + 1))
    ij = ((path - pl) / res).astype(int); np.add.at(P, (ij[:, 0], ij[:, 1]), 1)
    best = None
    for deg in np.arange(-92, -87.9, 0.25):
        a = np.radians(deg)
        A = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([1, -1])
        w = walls @ A.T
        lo = w.min(0) - 3; shape = tuple(np.ceil((w.max(0) + 3 - lo) / res).astype(int))
        free = np.ones(shape, bool); k = ((w - lo) / res).astype(int); free[k[:, 0], k[:, 1]] = False
        d = distance_transform_edt(free) * res
        cc = fftconvolve(((d >= 0.2) & (d <= 1.6)).astype(float), P[::-1, ::-1], mode='valid')
        u, v = np.unravel_index(np.argmax(cc), cc.shape)
        if best is None or cc[u, v] > best[0]:
            best = (cc[u, v], A, pl - (lo + np.array([u, v]) * res), deg)
    sc, A, b, deg = best
    print(f'{sc / P.sum():.1%} of {int(P.sum())} driven points 0.2-1.6 m from a wall, rotation {deg} deg')
    return A, b


def hits_from_scan_log(path, max_range=8.0):
    z = np.load(path); r, sc = z['rows'], z['scans']
    ang = np.radians(np.linspace(-135, 135, sc.shape[1])); out = []
    for k in range(len(r)):
        x, y, yaw = r[k, 2], r[k, 3], r[k, 7]; d = sc[k]; ok = d < max_range
        out.append(np.c_[x + d[ok] * np.cos(yaw + ang[ok]), y + d[ok] * np.sin(yaw + ang[ok])])
    return np.vstack(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('track', choices=[t for t, v in TRACKS.items() if v[1]])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--lidar', help='.npy of LiDAR hits in the world frame (record_centerline.py writes these)')
    g.add_argument('--scan-log', help='a pp_autodrive.py --scans log')
    g.add_argument('--paths', nargs='+', help='eval_ppo.py or pp_autodrive.py logs of driven laps')
    a = ap.parse_args()
    walls = np.load(os.path.join(HERE, 'models', f'walls_{TRACKS[a.track][1]}.npy'))
    if a.paths:
        A, b = fit_paths(walls, np.vstack([np.load(f)['rows'][:, 2:4] for f in a.paths]))
    else:
        world = np.load(a.lidar) if a.lidar else hits_from_scan_log(a.scan_log)
        A, b = fit_lidar(walls[::2], world[::3])
    out = os.path.join(HERE, 'tracks', a.track); os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'placement.npz'), A=A, b=b)
    print(f'{a.track}: rotation {np.degrees(np.arctan2(A[1, 0], A[0, 0])):.1f} deg, reflected {np.linalg.det(A) < 0}, '
          f'translation {b.round(3)}')
