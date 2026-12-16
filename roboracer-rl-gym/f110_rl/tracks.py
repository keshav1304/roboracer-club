"""
Track download helper.

f1tenth_gym v1.0.0 downloads tracks from api.f1tenth.org, but those archives
ship `<name>/<name>.yaml` while the loader expects `<name>/<name>_map.yaml`,
so every downloaded track fails to load. `ensure_track` downloads (via the
library) and adds the expected copy of the yaml.
"""
from __future__ import annotations

import shutil

from f1tenth_gym.envs.track import Track, find_track_dir


def ensure_track(name: str) -> None:
    track_dir = find_track_dir(name)  # downloads + extracts if missing
    expected = track_dir / f"{track_dir.stem}_map.yaml"
    shipped = track_dir / f"{track_dir.stem}.yaml"
    if not expected.exists() and shipped.exists():
        shutil.copyfile(shipped, expected)


if __name__ == "__main__":
    import sys

    for track_name in sys.argv[1:]:
        ensure_track(track_name)
        track = Track.from_track_name(track_name)
        if track.centerline is None:
            sys.exit(f"{track_name}: loaded but has no centerline")
        print(f"{track_name}: ok ({len(track.centerline.xs)} centerline points)")
