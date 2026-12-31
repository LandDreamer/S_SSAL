import random

import tqdm

from .strategy import Strategy


class RandomSampling_Scene(Strategy):
    def __init__(self, model, labelled_loader, unlabelled_loader, rank, active_label_dir, cfg, logger=None):
        super(RandomSampling_Scene, self).__init__(model, labelled_loader, unlabelled_loader, rank, active_label_dir, cfg, logger=logger)

    def query(self, leave_pbar=True, al_round=None):
        is_kitti = 'Kitti' in self.cfg.DATA_CONFIG.DATASET
        candidates = []
        for batch in tqdm.tqdm(self.unlabelled_loader, leave=leave_pbar, disable=self.rank != 0,
                               desc=f'going through_unlabelled_set_epoch_{al_round}', dynamic_ncols=True):
            for frame_id, gt_names in zip(batch['frame_id'], batch['gt_names'][0]):
                if len(gt_names) == 0:
                    continue
                # KITTI drops DontCare objects from gt_names before batching.
                if is_kitti and any(obj.cls_type == 'DontCare' for obj in self.labelled_set.get_label(frame_id)):
                    continue
                candidates.append((frame_id, len(gt_names)))

        random.shuffle(candidates)
        budget = self.cfg.ALSSL_TRAIN.get('SELECT_BOX_NUMS', 0)
        selected_frames = []
        selected_boxes = 0
        for frame_id, num_boxes in candidates:
            selected_frames.append(frame_id)
            selected_boxes += num_boxes
            # As in CAL, annotate the entire frame that reaches the box budget.
            if budget > 0 and selected_boxes >= budget:
                break
        return selected_frames
