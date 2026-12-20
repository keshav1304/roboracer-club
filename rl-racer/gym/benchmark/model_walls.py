"""Wall points of a track model: slice the duct mesh at mid height (model y = 0), x and z in metres.

  python model_walls.py SRL_2024_IROS_Track ...      # needs trimesh; writes models/walls_<name>.npy
"""
import os, sys
import numpy as np
import trimesh
from trimesh.intersections import mesh_plane

HERE = os.path.dirname(os.path.abspath(__file__))


def walls(name, step=0.02):
    m = trimesh.load(os.path.join(HERE, 'models', f'{name}.obj'), force='mesh')
    seg = mesh_plane(m, plane_normal=[0, 1, 0], plane_origin=[0, 0, 0])      # (n, 2, 3), model units (mm)
    pts = []
    for a, b in seg[:, :, [0, 2]] / 1000.0:
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(pts)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        p = walls(n)
        np.save(os.path.join(HERE, 'models', f'walls_{n}.npy'), p)
        print(n, len(p), 'wall points, bounds', p.min(0).round(2), p.max(0).round(2))
