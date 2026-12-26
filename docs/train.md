# Training Process Documentation

[TOC]



## Overview

This document details the training process of a 3D object detection model based on the KITTI/Waymo dataset. The entire workflow includes random initial frame selection, normal pretraining, model testing, CPSP pretraining, active learning sampling, and final model delivery.



## Training Steps

### Run the full pipeline

After dataset preparation, run one command from the repository root:

```bash
bash tools/scripts/kitti_sslal_train_cpsp.sh
bash tools/scripts/waymo_sslal_train_cpsp.sh
```

The Waymo scripts use four GPUs for distributed supervised training.
For Normal + CAL, omit `_cpsp` from the script name. All four scripts compute
weights from the selected initial frames and pass them directly to CAL via
`--set ALSSL_TRAIN.SAMPLE_CLASSWEIGHT`. The effective weights are logged in
`log_al_round_1.txt`. The YAML files stay unchanged. If a stage fails, the
script stops. To reuse existing KITTI initial IDs, Normal checkpoint and
evaluation features, run `REUSE_NORMAL=1 bash tools/scripts/kitti_sslal_train_cpsp.sh`.

The remaining sections show individual commands from `tools/`.

### 1. Random Initial Frame Selection

```bash
python select_frames.py --cfg cfgs/kitti_selected_labels/pv_rcnn_pretrain_selected.yaml --extra_tag box200
```

**Note**: Please maintain consistency between CPSP and normal pretrain frames!



#### Offline class weights for CAL (Eq. 9)

For manual runs, capture the weights after initial frame selection:

```bash
class_weights=$(python compute_class_weights.py kitti --weights-only)
# For Waymo use waymo instead of kitti.
```

The script reads the initial `random_sample_frames.pkl` and counts only the target
classes in those frames, following `select_init_frames`. For a different split or
data location, pass `--frames` and `--infos` (KITTI train info file or Waymo
processed sequence directory). Use trusted pickle files only.

For each class with count `N_c`, the script computes `w_c = C * (1/N_c) / sum_j(1/N_j)`.
It reports counts and raw weights, then rounds the weights to tenths with a
minimum of `0.1` per class and a sum of `C = 3`. Each adjustment adds a tenth
to the most underallocated class or removes a tenth from the most overallocated
class above the minimum. All target classes must occur in the initial set.
Omit `--weights-only` to inspect a YAML snippet.
CAL uses `w_c * (B / 3) + 1` as
the class threshold, where `B` is `SELECT_BOX_NUMS`.

### 2. Normal Pretraining

```bash
python construct_ssl_database.py  --extra_tag box200 --extra_tag_2 database  --construct_set gt \
 --cfg cfgs/kitti_selected_labels/pv_rcnn_pretrain_selected.yaml 
 
python train_selected_labels.py --extra_tag box200normalpretrain --cfg cfgs/kitti_selected_labels/pv_rcnn_pretrain_selected.yaml  --batch_size 2
```

**Description**: Build a semi-supervised learning database for normal pretraining using labeled data and train the initial model.



### 3. Testing the Normally Pretrained Model



```bash
python test_training.py --extra_tag box200normalpretrain --cfg cfgs/kitti_selected_labels/pv_rcnn_pretrain_selected.yaml \
 --pretrained_model ../output/kitti_selected_labels/pv_rcnn_pretrain_selected/box200normalpretrain/ckpt/checkpoint_epoch_80.pth
```

**Description**: Evaluate the performance of the normally pretrained model on the training dataset.



### 4. CPSP Pretraining



```bash
python construct_ssl_database.py --extra_tag box200 --extra_tag_2 database --cfg cfgs/kitti_alssl_models/pv_rcnn_pretrain_cpsp.yaml \
 --pretrained_model ../output/kitti_selected_labels/pv_rcnn_pretrain_selected/box200normalpretrain/ckpt/checkpoint_epoch_80.pth
```

**Description**: Build a semi-supervised learning database using the CPSP method.



```bash
python train_ssl.py --batch_size 2 --extra_tag box200 \
 --cfg cfgs/kitti_alssl_models/pv_rcnn_pretrain_cpsp.yaml \
 --pretrained_model ../output/kitti_selected_labels/pv_rcnn_pretrain_selected/box200normalpretrain/ckpt/checkpoint_epoch_80.pth
```

**Description**: Conduct semi-supervised learning model training using the CPSP method.



### 5. Active Learning Sampling



```bash
python al_sampling.py --construct_set gt --extra_tag box200cpsppretrain \
 --cfg cfgs/al_kitti/pv_rcnn_al_cal_cpsppretrain_box200.yaml \
 --pretrained_model ../output/kitti_alssl_models/pv_rcnn_pretrain_cpsp/box200/ckpt/checkpoint_epoch_80.pth \
 --set ALSSL_TRAIN.SAMPLE_CLASSWEIGHT "$class_weights"
```

**Description**: Select valuable samples for labeling using active learning methods.



### 6. Final Model Delivery



```bash
python train_selected_labels.py --extra_tag box200cpsppretrain --cfg cfgs/al_kitti/pv_rcnn_al_cal_cpsppretrain_box200.yaml \
 --batch_size 2
```

**Description**: Train the final model using the samples selected by active learning.



```bash
python construct_ssl_database.py  --extra_tag box200cpsppretrain --extra_tag_2 database \
 --cfg cfgs/sslal_kitti/pv_rcnn_al_cal_cpsppretrain_box200_cpsp.yaml \
 --pretrained_model ../output/al_kitti/pv_rcnn_al_cal_cpsppretrain_box200/box200cpsppretrain/ckpt/checkpoint_epoch_80.pth
```

**Description**: Build the semi-supervised learning database for the final model.



```bash
python train_ssl.py --batch_size 2 --extra_tag box200cpsppretrain \
 --cfg cfgs/sslal_kitti/pv_rcnn_al_cal_cpsppretrain_box200_cpsp.yaml \
 --pretrained_model ../output/al_kitti/pv_rcnn_al_cal_cpsppretrain_box200/box200cpsppretrain/ckpt/checkpoint_epoch_80.pth
```

**Description**: Perform semi-supervised learning training for the final model using the CPSP method.