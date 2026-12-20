"""Gym track folders in AutoDRIVE's world frame (map, yaml, centre line with widths), for the race lines and for
training or testing in the gym.

From a placed track model (place_model.py), with the gym's build_from_map and a rough route as its guide:
  python build_tracks.py iros_2024                                   # built-in waypoints (below)
  python build_tracks.py cdc_2024 --guide-log rl_cdc_2024.npz        # one lap of a driven log
  python build_tracks.py icra_2025 --guide-log rl_icra_2025.npz
  python build_tracks.py cdc_tf_2025 --guide-csv ../../autodrive/tracks/cdc_tf_2025/cdc_tf_2025_centerline.csv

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


def from_recording(name, rec):
    hits = np.load(os.path.join(rec, f'{name}_scans.npy'))
    cl = np.loadtxt(os.path.join(rec, f'{name}_centerline.csv'), delimiter=',', comments='#')
    lo = np.minimum(hits.min(0), cl[:, :2].min(0)) - 2.0
    W, H = np.ceil((np.maximum(hits.max(0), cl[:, :2].max(0)) + 2.0 - lo) / RES).astype(int)
    img = np.full((H, W), 255, np.uint8)
    img[(H - 1 - (hits[:, 1] - lo[1]) / RES).astype(int), ((hits[:, 0] - lo[0]) / RES).astype(int)] = 0
    img = cv2.erode(img, np.ones((3, 3), np.uint8))                          # walls 1 cell thicker, closes small gaps
    out = os.path.join(HERE, 'tracks', name); os.makedirs(out, exist_ok=True)
    write_map(out, f'{name}_map', img, lo)
    np.savetxt(os.path.join(out, f'{name}_centerline.csv'), cl[:, :4], delimiter=',', fmt='%.4f',
               header='x_m, y_m, w_tr_right_m, w_tr_left_m')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('track', choices=list(TRACKS))
    ap.add_argument('--guide-log', help='a driven log with a full lap in its last attempt')
    ap.add_argument('--guide-csv', help='x, y in the first two columns')
    ap.add_argument('--recording', help='a record_centerline.py output folder')
    a = ap.parse_args()
    if a.recording:
        from_recording(a.track, a.recording)
    else:
        guide = (one_lap(a.guide_log) if a.guide_log else
                 np.loadtxt(a.guide_csv, delimiter=',', comments='#')[::5, :2] if a.guide_csv else
                 WAYPOINTS[a.track])
        from_model(a.track, guide)
    print('wrote', os.path.join(HERE, 'tracks', a.track))
