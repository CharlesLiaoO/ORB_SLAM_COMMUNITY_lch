#!/bin/bash
pathDatasetTum='dataset_I_downloaded/TUM'
datasetName="rgbd_dataset_freiburg3_walking_xyz"
# datasetName="rgbd_dataset_freiburg3_walking_halfsphere"

1. Data association
python ../evaluation/associate_fixed.py \
  ${pathDatasetTum}/${datasetName}/rgb.txt \
  ${pathDatasetTum}/${datasetName}/depth.txt \
  > ${pathDatasetTum}/${datasetName}/associations.txt

2. SLAM
2.0 tum_rgbd
# rgbd_tum.cc: cerr << endl << "Usage: ./rgbd_tum path_to_vocabulary path_to_settings path_to_sequence path_to_association" << endl;
./RGB-D/rgbd_tum ../Vocabulary/ORBvoc.bin ./RGB-D/TUM3.yaml ${pathDatasetTum}/${datasetName} ${pathDatasetTum}/${datasetName}/associations.txt

2.1 tum_vi
pathDatasetTUM_VI='dataset_I_downloaded/TUM_VI'
# stereo_tum_vi
# ./Stereo/stereo_tum_vi ../Vocabulary/ORBvoc.txt Stereo/TUM_512.yaml "$pathDatasetTUM_VI"/dataset-room1_512_16/mav0/cam0/data "$pathDatasetTUM_VI"/dataset-room1_512_16/mav0/cam1/data Stereo/TUM_TimeStamps/dataset-room1_512.txt dataset-room1_512_stereo
./Stereo/stereo_tum_vi ../Vocabulary/ORBvoc.bin Stereo/TUM-VI.yaml "$pathDatasetTUM_VI"/dataset-corridor1_512_16/mav0/cam0/data "$pathDatasetTUM_VI"/dataset-corridor1_512_16/mav0/cam1/data Stereo/TUM_TimeStamps/dataset-corridor1_512.txt dataset-corridor1_512_stereo

# stereo_inertial_tum_vi
# ./Stereo-Inertial/stereo_inertial_tum_vi ../Vocabulary/ORBvoc.txt Stereo-Inertial/TUM_512.yaml "$pathDatasetTUM_VI"/dataset-corridor1_512_16/mav0/cam0/data "$pathDatasetTUM_VI"/dataset-corridor1_512_16/mav0/cam1/data Stereo-Inertial/TUM_TimeStamps/dataset-corridor1_512.txt Stereo-Inertial/TUM_IMU/dataset-corridor1_512.txt dataset-corridor1_512_stereoi
./Stereo-Inertial/stereo_inertial_tum_vi ../Vocabulary/ORBvoc.bin Stereo-Inertial/TUM-VI.yaml "$pathDatasetTUM_VI"/dataset-corridor1_512_16/mav0/cam0/data "$pathDatasetTUM_VI"/dataset-corridor1_512_16/mav0/cam1/data Stereo-Inertial/TUM_TimeStamps/dataset-corridor1_512.txt Stereo-Inertial/TUM_IMU/dataset-corridor1_512.txt dataset-corridor1_512_stereoi


# 3. evaluation
# 2d evaluation
python ../evaluation/evaluate_ate_scale.py ${pathDatasetTum}/${datasetName}/groundtruth.txt CameraTrajectory.txt --plot ${datasetName}.pdf
  # cmd output: A,B,C is
  # A: RMSE of absolute translational error
  # B: Scale factor; closer to 1, better accuracy
  # C: RMSE of absolute translational error with ground truth scale correction
# rgbd_dataset_freiburg3_walking_xyz:
#   0.669102,0.179680,0.270648
# rgbd_dataset_freiburg3_walking_xyz yolo-seg:
#   0.015034,0.978786,0.013537

# rgbd_dataset_freiburg3_walking_halfsphere:
#   0.319685,0.652037,0.222491
# rgbd_dataset_freiburg3_walking_halfsphere yolo-seg:
#   0.029405,0.955023,0.018580

# 3d
python ../evaluation/evaluate_ate_scale_3d.py ${pathDatasetTum}/${datasetName}/groundtruth.txt CameraTrajectory.txt --plot ${datasetName}_3d.pdf
