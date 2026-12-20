"""The AutoDRIVE test tracks: build folder, the model they come from, and where their gym folder and race line live."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GYM_TRACKS = os.path.join(HERE, '..', 'env', 'tracks')
BUILDS = os.environ.get('AUTODRIVE_BUILDS', os.path.join(HERE, '..', '..', '..', '..', 'autodrive-builds'))
AD_TRACKS = os.path.join(HERE, '..', '..', 'autodrive', 'tracks')     # recorder outputs (LiDAR hits, centre lines)

# name: (AutoDRIVE build folder, track model in models/ or None, gym folder)
TRACKS = {
    'icra_2026':   ('2026-icra',          'SRL_2026_ICRA_Track',   os.path.join(GYM_TRACKS, 'icra')),
    'iros_2026':   ('2026-iros',          'SRL_2026_IROS_Track',   os.path.join(GYM_TRACKS, 'iros_2026')),
    'practice':    ('2026-icra-practice', None,                    os.path.join(HERE, 'tracks', 'practice')),
    'icra_2025':   ('2025-icra',          'SRL_2025_ICRA_Track',   os.path.join(HERE, 'tracks', 'icra_2025')),
    'cdc_tf_2025': ('2025-cdc-tf',        'SRL_2025_CDC-TF_Track', os.path.join(HERE, 'tracks', 'cdc_tf_2025')),
    'iros_2024':   ('2024-iros',          'SRL_2024_IROS_Track',   os.path.join(HERE, 'tracks', 'iros_2024')),
    'cdc_2024':    ('2024-cdc',           'SRL_2024_CDC_Track',    os.path.join(HERE, 'tracks', 'cdc_2024')),
}

# Race lines whose turns must stay below this share of full steering lock (race_lines.py). Pure pursuit needs steering
# left over to correct with; without the cap these lines had turns tighter than the car can make at all.
TURN_CAP = {'cdc_tf_2025': 0.9, 'iros_2024': 0.75}


def line_path(name):
    return os.path.join(HERE, 'lines', f'{name}.npz')
