# change V1_01_easy to V101
pathDatasetEuroc='dataset_I_downloaded/EuRoc'

./Monocular/mono_euroc ../Vocabulary/ORBvoc.bin ./Monocular/EuRoC.yaml "$pathDatasetEuroc"/V101 ./Monocular/EuRoC_TimeStamps/V101.txt dataset-V101_mono

./Monocular-Inertial/mono_inertial_euroc ../Vocabulary/ORBvoc.bin ./Monocular-Inertial/EuRoC.yaml "$pathDatasetEuroc"/V101 ./Monocular-Inertial/EuRoC_TimeStamps/V101.txt dataset-V101_monoi

./Stereo/stereo_euroc ../Vocabulary/ORBvoc.bin ./Stereo/EuRoC.yaml "$pathDatasetEuroc"/V101 ./Stereo/EuRoC_TimeStamps/V101.txt dataset-V101_stereo

./Stereo-Inertial/stereo_inertial_euroc ../Vocabulary/ORBvoc.bin ./Stereo-Inertial/EuRoC.yaml "$pathDatasetEuroc"/V101 ./Stereo-Inertial/EuRoC_TimeStamps/V101.txt dataset-V101_stereoi

# 2d evaluation
python ../evaluation/evaluate_ate_scale.py ../evaluation/Ground_truth/EuRoC_left_cam/V101_GT.txt f_dataset-V101_stereo.txt --plot V101_stereo.pdf
