"""Gym track folders in AutoDRIVE's world frame (map, yaml, centre line with widths), for the race lines and for
training or testing in the gym.

From a placed track model (place_model.py), with the gym's build_from_map and a rough route as its guide:
  python build_tracks.py cdc_2024 --guide-log rl_cdc_2024.npz        # one lap of a driven log
  python build_tracks.py icra_2025 --guide-log rl_icra_2025.npz
  python build_tracks.py cdc_tf_2025 --guide-csv ../../autodrive/tracks/cdc_tf_2025/cdc_tf_2025_centerline.csv \
      --centre-from-guide

--centre-from-guide: the guide itself is the centre line (widths measured on the map). For CDC-TF 2025, whose
build_from_map centre line folded back on itself in the pocket behind the barrier tip; the recorded centre line is
the lap the recorder drove.

From the placed model plus pure pursuit drives with LiDAR (pp_autodrive.py --scans), when the model does not match
the build (IROS 2024: the inner wall of the round section runs about 1 m further down than in the model):
  python build_tracks.py iros_2024 --scan-logs pp_scans_1.npz pp_scans_2.npz ...
It refits the placement to all the hits (writes placement.npz), marks LiDAR hits seen twice as walls, drops model
walls the LiDAR saw through, and takes the centre line as the cheapest path through the waypoints (below) on a cost
that rises near the walls (needs scikit-image).

From a record_centerline.py recording (walls = its LiDAR hits, centre line = its centre line):
  python build_tracks.py practice --recording tracks/practice/recording
"""
import argparse, os, sys
import cv2
import numpy as np

from tracks_info import HERE, TRACKS
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
from tracks import build_from_map, resample          # noqa: E402

RES = 0.05
# IROS 2024: down the right side, into the round section through its right gap and out at the bottom left, along the
# bottom, up the left side, over the top and round the tip of the inner wall back to the start.
WAYPOINTS = {'iros_2024': [(0.8, 3.16), (0.9, 0.0), (1.8, -2.5), (3.3, -3.8), (4.5, -5.2), (3.1, -6.9), (1.3, -8.1),
                           (0.4, -9.8), (-1.2, -9.6), (-1.8, -7.0), (-2.0, -4.0), (-2.0, 0.0), (-2.0, 3.0),
                           (-1.8, 5.5), (-0.8, 7.2), (1.0, 8.6), (2.8, 9.3), (3.5, 8.3), (3.0, 6.8), (2.0, 5.6),
                           (1.0, 4.2)]}


def write_map(out, stem, img, lo):
    cv2.imwrite(os.path.join(out, f'{stem}.pgm' if stem == 'src' else f'{stem}.png'), img)
    open(os.path.join(out, f'{stem}.yaml'), 'w').write(
        f'image: {stem}.{"pgm" if stem == "src" else "png"}\nresolution: {RES}\n'
        f'origin: [{lo[0]:.4f}, {lo[1]:.4f}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')


def wall_image(w, pad):
    lo = w.min(0) - pad; W, H = np.ceil((w.max(0) + pad - lo) / RES).astype(int)
    img = np.full((H, W), 254, np.uint8)
    img[(H - 1 - (w[:, 1] - lo[1]) / RES).astype(int), ((w[:, 0] - lo[0]) / RES).astype(int)] = 0
    return img, lo


def one_lap(log):
    p = np.load(log)['rows']; p = p[p[:, 0] == p[-1, 0]][:, 2:4]          # the last attempt
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    far = np.flatnonzero(s > 20); near = np.linalg.norm(p[far] - p[0], axis=1) < 0.6
    if not near.any():
        sys.exit(f'{log}: the last attempt never comes back to its start')
    return p[:far[np.argmax(near)]]


def from_model(name, guide):
    model = TRACKS[name][1]
    w = np.load(os.path.join(HERE, 'models', f'walls_{model}.npy'))
    z = np.load(os.path.join(HERE, 'tracks', name, 'placement.npz')); w = w @ z['A'].T + z['b']
    img, lo = wall_image(w, 1.0)
    img = cv2.erode(img, np.ones((3, 3), np.uint8))                          # the slice gives both sides of a duct
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # fill the duct between them
    tmp = os.path.join(HERE, 'tracks', name, '_build'); os.makedirs(tmp, exist_ok=True)
    write_map(tmp, 'src', img, lo)
    g = resample(np.asarray(guide, float), 0.1)
    np.savetxt(os.path.join(tmp, 'guide.csv'), np.c_[np.arange(len(g)) * 0.1, g], delimiter=',', header='s,x,y',
               comments='')
    out = os.path.join(HERE, 'tracks', name)
    build_from_map(name, os.path.join(tmp, 'src.pgm'), os.path.join(tmp, 'src.yaml'), os.path.join(tmp, 'guide.csv'),
                   out)
    for f in ('src.pgm', 'src.yaml', 'guide.csv'):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    line = os.path.join(out, f'{name}_line.csv')                         # build_from_map's guide copy, not needed
    if os.path.isfile(line):
        os.remove(line)


def write_centre(out, name, c):
    """Centre line with widths measured on the folder's map (free distance to the wall on each side)."""
    import teacher as T
    from tracks import RaceTrack
    csv = os.path.join(out, f'{name}_centerline.csv')
    np.savetxt(csv, np.c_[c, np.ones((len(c), 2))], delimiter=',', fmt='%.4f', header='x_m, y_m, w_tr_right_m, w_tr_left_m')
    tr = RaceTrack(out)
    xy = np.stack([tr.cx, tr.cy], 1); nrm = np.stack([-tr.ty, tr.tx], 1)
    wl, wr = T.room(tr, xy, nrm, 0.03)
    np.savetxt(csv, np.c_[xy, wr, wl], delimiter=',', fmt='%.4f', header='x_m, y_m, w_tr_right_m, w_tr_left_m')


def from_model_and_scans(name, guide, logs, max_range=8.0):
    from place_model import fit_lidar
    from scipy.ndimage import distance_transform_edt
    from skimage.graph import route_through_array
    import teacher as T
    from tracks import smooth
    ang = np.radians(np.linspace(-135, 135, 1081))
    poses, scans = [], []
    for f in logs:
        z = np.load(f); r, s = z['rows'], z['scans']; n = min(len(r), len(s))
        poses.append(r[:n][:, [2, 3, 7]]); scans.append(s[:n])
    poses, scans = np.vstack(poses), np.vstack(scans)
    keep = np.r_[True, np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) > 0.02]   # drop standing still
    poses, scans = poses[keep], scans[keep]
    hits = []
    for (x, y, yaw), d in zip(poses, scans):
        ok = np.isfinite(d) & (d < max_range)
        hits.append(np.c_[x + d[ok] * np.cos(yaw + ang[ok]), y + d[ok] * np.sin(yaw + ang[ok])])
    hits = np.vstack(hits)
    model = np.load(os.path.join(HERE, 'models', f'walls_{TRACKS[name][1]}.npy'))
    A, b = fit_lidar(model[::2], hits[::3])
    out = os.path.join(HERE, 'tracks', name); os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'placement.npz'), A=A, b=b)
    W = model @ A.T + b
    lo = np.minimum(W.min(0), hits.min(0)) - 1.5
    Wd, Hd = np.ceil((np.maximum(W.max(0), hits.max(0)) + 1.5 - lo) / RES).astype(int)

    def cells(p):
        c = ((p[:, 0] - lo[0]) / RES).astype(int); r = (Hd - 1 - (p[:, 1] - lo[1]) / RES).astype(int)
        ok = (r >= 0) & (r < Hd) & (c >= 0) & (c < Wd)
        return r[ok], c[ok]
    hitn = np.zeros((Hd, Wd), np.int32); np.add.at(hitn, cells(hits), 1)
    freen = np.zeros((Hd, Wd), np.int32)                                     # scans whose rays crossed each cell
    steps = np.arange(0.1, max_range, RES * 0.8)
    for (x, y, yaw), d in zip(poses[::2], scans[::2]):
        a, dd = ang[::2], np.where(np.isfinite(d[::2]), d[::2], max_range)
        t = steps[None, :] * np.ones((len(a), 1)); ok = t < (dd[:, None] - 0.15)
        rr, cc = cells(np.c_[(x + t * np.cos(yaw + a)[:, None])[ok], (y + t * np.sin(yaw + a)[:, None])[ok]])
        seen = np.zeros_like(freen, bool); seen[rr, cc] = True; freen += seen
    img = np.full((Hd, Wd), 254, np.uint8); img[cells(W)] = 0                # model walls as from_model makes them
    img = cv2.erode(img, np.ones((3, 3), np.uint8))
    img = cv2.morphologyEx(img, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    seen_free = cv2.dilate((freen >= 3).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lidar_occ = cv2.dilate((hitn >= 2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    free = ~(lidar_occ | ((img == 0) & ~seen_free))
    g = np.asarray(guide, float)
    _, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    r0, c0 = cells(g[:1]); free = lab == lab[r0[0], c0[0]]                     # the region the start is in
    edt = distance_transform_edt(free) * RES
    cost = np.where(edt < 0.2, 1e8, 1.0 / np.maximum(edt, 0.05) ** 2)

    def snap(p):                                                             # the roomiest cell within 0.8 m
        r, c = cells(np.array([p])); r, c, k = int(r[0]), int(c[0]), int(0.8 / RES)
        win = edt[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1]
        i, j = np.unravel_index(np.argmax(win), win.shape)
        return max(0, r - k) + i, max(0, c - k) + j
    wp, path = [snap(p) for p in g], []
    for a_, b_ in zip(wp, wp[1:] + wp[:1]):
        pts, cst = route_through_array(cost, a_, b_, fully_connected=True, geometric=True)
        if cst > 1e7:
            sys.exit(f'no way past the walls between waypoints {a_} and {b_} (map cells)')
        path += pts[:-1]
    path = np.array(path, float)
    c = np.c_[lo[0] + (path[:, 1] + 0.5) * RES, lo[1] + (Hd - 1 - path[:, 0] + 0.5) * RES]
    for _ in range(3):
        c = resample(smooth(resample(c, 0.1), 15), 0.1)
    cv2.imwrite(os.path.join(out, f'{name}_map.png'), (free * 255).astype(np.uint8))
    open(os.path.join(out, f'{name}_map.yaml'), 'w').write(
        f'image: {name}_map.png\nresolution: {RES}\norigin: [{lo[0]:.4f}, {lo[1]:.4f}, 0.0]\nnegate: 0\n'
        'occupied_thresh: 0.65\nfree_thresh: 0.25\n')
    write_centre(out, name, c)
    print(f'{len(poses)} scans, {len(hits)} hits; model walls the LiDAR saw through: {((img == 0) & seen_free).sum()} '
          f'cells, LiDAR-only walls: {(lidar_occ & ~(img == 0)).sum()} cells')


def from_recording(name, rec):
    hits = np.load(os.path.join(rec, f'{name}_scans.npy'))
    cl = np.loadtxt(os.path.join(rec, f'{name}_centerline.csv'), delimiter=',', comments='#')
    lo = np.minimum(hits.min(0), cl[:, :2].min(0)) - 2.0
    W, H = np.ceil((np.maximum(hits.max(0), cl[:, :2].max(0)) + 2.0 - lo) / RES).astype(int)
    n = np.zeros((H, W), np.int32)
    np.add.at(n, ((H - 1 - (hits[:, 1] - lo[1]) / RES).astype(int), ((hits[:, 0] - lo[0]) / RES).astype(int)), 1)
    walls = cv2.dilate((n >= 2).astype(np.uint8), np.ones((3, 3), np.uint8))  # hits seen twice, 1 cell thicker: sealed
    _, lab = cv2.connectedComponents(1 - walls, connectivity=8)
    r0, c0 = int(H - 1 - (cl[0, 1] - lo[1]) / RES), int((cl[0, 0] - lo[0]) / RES)
    free = cv2.dilate((lab == lab[r0, c0]).astype(np.uint8), np.ones((3, 3), np.uint8))   # the track, grown back a cell
    if free[0].any() or free[-1].any() or free[:, 0].any() or free[:, -1].any():
        sys.exit(f'{name}: the walls do not enclose the track')
    # walls within 2 to 3 cm of the LIDAR's (record_centerline.py side distances replayed in the gym, 2026-12-22)
    out = os.path.join(HERE, 'tracks', name); os.makedirs(out, exist_ok=True)
    write_map(out, f'{name}_map', free * 255, lo)
    np.savetxt(os.path.join(out, f'{name}_centerline.csv'), cl[:, :4], delimiter=',', fmt='%.4f',
               header='x_m, y_m, w_tr_right_m, w_tr_left_m')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('track', choices=list(TRACKS))
    ap.add_argument('--guide-log', help='a driven log with a full lap in its last attempt')
    ap.add_argument('--guide-csv', help='x, y in the first two columns')
    ap.add_argument('--centre-from-guide', action='store_true', help='use --guide-csv itself as the centre line')
    ap.add_argument('--recording', help='a record_centerline.py output folder')
    ap.add_argument('--scan-logs', nargs='+', help='pp_autodrive.py --scans logs: walls from the model and the LiDAR')
    a = ap.parse_args()
    if a.recording:
        from_recording(a.track, a.recording)
    elif a.scan_logs:
        from_model_and_scans(a.track, WAYPOINTS[a.track], a.scan_logs)
    else:
        guide = (one_lap(a.guide_log) if a.guide_log else
                 np.loadtxt(a.guide_csv, delimiter=',', comments='#')[::5, :2] if a.guide_csv else
                 WAYPOINTS[a.track])
        from_model(a.track, guide)
        if a.centre_from_guide:
            import teacher as T
            c = T.resample_closed(np.loadtxt(a.guide_csv, delimiter=',', comments='#')[:, :2], 0.1)
            write_centre(os.path.join(HERE, 'tracks', a.track), a.track, c)
    print('wrote', os.path.join(HERE, 'tracks', a.track))
