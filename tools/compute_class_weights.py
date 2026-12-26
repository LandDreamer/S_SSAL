"""Compute CAL class weights from the initial labeled frames (Eq. 9)."""
import argparse
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def load_pickle(path):
    with path.open('rb') as f:
        return pickle.load(f)


def count_boxes(dataset, frames, infos):
    selected = set(frames)
    if not selected or len(selected) != len(frames):
        raise ValueError('Expected a nonempty list of unique initial frame IDs')

    if dataset == 'kitti':
        paths = [infos]
    else:
        # Waymo frame_id is <sequence>_<index>. Load each selected sequence once.
        sequences = {frame.rsplit('_', 1)[0] for frame in selected}
        paths = [infos / seq / (seq + '.pkl') for seq in sorted(sequences)]

    counts = Counter()
    missing = selected.copy()
    for path in paths:
        for info in load_pickle(path):
            frame = info['point_cloud']['lidar_idx'] if dataset == 'kitti' else info['frame_id']
            if frame in missing:
                counts.update(info['annos']['name'])
                missing.remove(frame)
    if missing:
        raise ValueError(f'Missing annotations for {len(missing)} frames, e.g. {min(missing)}')
    return counts


def class_weights(counts):
    if any(n <= 0 for n in counts):
        raise ValueError(f'Inverse frequency requires all classes in the initial set, got {counts}')
    inverse = 1.0 / np.asarray(counts, dtype=float)
    weights = len(counts) * inverse / inverse.sum()

    # Keep at least one tenth per class and balance the rounding error.
    target = 10 * weights
    tenths = np.maximum(1, np.floor(target).astype(int))
    total = 10 * len(counts)
    while tenths.sum() < total:
        tenths[np.argmax(target - tenths)] += 1
    while tenths.sum() > total:
        excess = np.where(tenths > 1, tenths - target, -np.inf)
        tenths[np.argmax(excess)] -= 1
    return weights, (tenths / 10).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['kitti', 'waymo'])
    parser.add_argument('--frames', type=Path, help='Initial random_sample_frames.pkl')
    parser.add_argument('--infos', type=Path, help='KITTI train info file or Waymo processed directory')
    parser.add_argument('--weights-only', action='store_true', help='Print only the list to stdout for --set')
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.dataset == 'kitti':
        classes = ['Car', 'Pedestrian', 'Cyclist']
        frames = root / 'output/kitti_select_samples/select_box-200/random_sample_frames.pkl'
        infos = root / 'data/kitti/kitti_infos_train.pkl'
    else:
        classes = ['Vehicle', 'Pedestrian', 'Cyclist']
        frames = root / 'output/waymo_select_samples/select_box-5000/random_sample_frames.pkl'
        infos = root / 'data/waymo/waymo_processed_data_v0_5_0'

    try:
        counts = count_boxes(args.dataset, load_pickle(args.frames or frames), args.infos or infos)
        raw, rounded = class_weights([counts[c] for c in classes])
    except (OSError, ValueError) as error:
        parser.error(str(error))

    log = sys.stderr if args.weights_only else sys.stdout
    for name, weight in zip(classes, raw):
        print(f'# {name}: {counts[name]} boxes, weight = {weight:.8f}', file=log)
    print(rounded if args.weights_only else f'SAMPLE_CLASSWEIGHT: {rounded}')


if __name__ == '__main__':
    main()
