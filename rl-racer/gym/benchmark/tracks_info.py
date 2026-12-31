"""The AutoDRIVE test tracks: the build folder each one is raced in, and where its pure pursuit race line lives."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDS = os.environ.get('AUTODRIVE_BUILDS', os.path.join(HERE, '..', '..', '..', '..', 'autodrive-builds'))

# name: AutoDRIVE build folder
TRACKS = {
    'icra_2026':   '2026-icra',
    'iros_2026':   '2026-iros',
    'practice':    '2026-icra-practice',
    'icra_2025':   '2025-icra',
    'cdc_tf_2025': '2025-cdc-tf',
    'iros_2024':   '2024-iros',
    'cdc_2024':    '2024-cdc',
}


def line_path(name):
    return os.path.join(HERE, 'lines', f'{name}.npz')
