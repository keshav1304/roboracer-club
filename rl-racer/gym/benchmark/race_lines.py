"""The gym teacher's race line and speed plan for each test track, in AutoDRIVE's world frame: lines/<track>.npz
(xy every 0.1 m, planned speed v, curvature k, planned lap time). The teacher (../env/teacher.py) is the
minimum-curvature line 0.35 m from the walls with a grip-limited speed plan, the driver the policies copy first.

  python race_lines.py                    # every track
  python race_lines.py iros_2024 cdc_2024
"""
import os, sys
import numpy as np

from tracks_info import HERE, TRACKS, line_path
sys.path.insert(0, os.path.join(HERE, '..', 'env'))
from tracks import RaceTrack          # noqa: E402
from teacher import Teacher           # noqa: E402

os.makedirs(os.path.join(HERE, 'lines'), exist_ok=True)
for t in sys.argv[1:] or list(TRACKS):
    te = Teacher(RaceTrack(TRACKS[t][2]))
    np.savez(line_path(t), xy=te.xy, v=te.v, k=te.k, lap_time=te.lap_time)
    print(f'{t}: line {te.length:.1f} m, planned lap {te.lap_time:.2f} s, {te.v.min():.2f}-{te.v.max():.2f} m/s',
          flush=True)
