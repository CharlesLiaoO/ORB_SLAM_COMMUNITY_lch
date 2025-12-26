#!/bin/bash
pathDatasetKitti='dataset_I_downloaded/KITTI/data_odometry_gray/dataset/sequences/02'

# Usage: ./stereo_kitti path_to_vocabulary path_to_settings path_to_sequence
./Stereo/stereo_kitti ../Vocabulary/ORBvoc.bin ./Stereo/KITTI00-02.yaml "$pathDatasetKitti"
