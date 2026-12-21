"""The gym teacher's race line and speed plan for each test track, in AutoDRIVE's world frame: lines/<track>.npz
(xy every 0.1 m, planned speed v, curvature k, planned lap time). The teacher (../env/teacher.py) is the
minimum-curvature line 0.35 m from the walls with a grip-limited speed plan, the driver the policies copy first.

Tracks in tracks_info.TURN_CAP get more refine rounds in which points tighter than that share of full lock count
more (iteratively reweighted minimum curvature), so a hairpin spreads over all the room there is. Minimum curvature
alone minimises the total bending, not the sharpest bend, and on CDC-TF 2025 and IROS 2024 it gave turns of 0.06 to
0.4 m radius; the car's tightest is 0.57 m (30 deg lock, 0.33 m wheelbase).

  python race_lines.py                    # every track
  python race_lines.py iros_2024 cdc_2024
"""
import os, sys
import numpy as np

from tracks_info import HERE, TRACKS, TURN_CAP, line_path
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
import teacher as T                   # noqa: E402
from tracks import RaceTrack          # noqa: E402

K_LOCK, curvature, cap_turns = T.K_LOCK, T.curvature, T.cap_turns


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'lines'), exist_ok=True)
    for t in sys.argv[1:] or list(TRACKS):
        track = RaceTrack(TRACKS[t][2])
        te = T.Teacher(track)
        xy, v, k, lap = te.xy, te.v, te.k, te.lap_time
        if t in TURN_CAP:
            xy = cap_turns(track, xy, TURN_CAP[t] * K_LOCK, stop_early=False, fixed_floor=False)
            v, k = T.speed_plan(xy)
            lap = float(np.sum(0.1 / np.maximum(v, 0.1)))
        np.savez(line_path(t), xy=xy, v=v, k=k, lap_time=lap)
        print(f'{t}: line {0.1 * len(xy):.1f} m, planned lap {lap:.2f} s, {v.min():.2f}-{v.max():.2f} m/s, '
              f'tightest turn {1 / curvature(xy).max():.2f} m', flush=True)
