r"""
    Config for paths, joint set, and normalizing scales.
"""


# datasets (directory names) in AMASS
# e.g., for ACCAD, the path should be `paths.raw_amass_dir/ACCAD/ACCAD/s001/*.npz`

# amass_data = ['HumanEva', 'MPI_HDM05', 'SFU', 'MPI_mosh', 'Transitions_mocap', 'SSM_synced', 'CMU',
#               'TotalCapture', 'Eyes_Japan_Dataset', 'KIT', 'BMLmovi', 'EKUT', 'TCD_handMocap', 'ACCAD',
#               'BioMotionLab_NTroje', 'BMLhandball', 'MPI_Limits', 'DFaust67']


amass_data = ["ACCAD", "BMLhandball", "BMLmovi", "BMLrub", "CMU", "CNRS", "DFaust", "EKUT", "EyesJapanDataset", "GRAB", "HDM05", "HUMAN4D", "HumanEva", "KIT", "MoSh", "PosePrior", "SFU", "SOMA", "SSM", "TCDHands", "Transitions", "WEIZMANN"]
amass_test_data = ['DanceDB']

test_datasets = ['totalcapture', 'uip_db', 'amass', 'hidden', 'gip_person1', 'gip_person2']

class paths:
    raw_amass_dir = 'data/AMASS'      # raw AMASS dataset path (raw_amass_dir/ACCAD/ACCAD/s001/*.npz)
    amass_dir = 'data/processed/ground_truth_datasets'         # output path for the synthetic AMASS dataset

    ground_truth_dir = 'data/processed/ground_truth_datasets'  # path for the ground truth datasets

    raw_dipimu_dir = 'data/DIP_IMU'   # raw DIP-IMU dataset path (raw_dipimu_dir/s_01/*.pkl)
    dipimu_dir = 'data/processed/ground_truth_datasets'      # output path for the preprocessed DIP-IMU dataset
    raw_uip_db_dir = 'data/UIP_DB'   # raw UIP-DB dataset path
    uip_db_dir = 'data/processed/ground_truth_datasets'      # output path for the preprocessed UIP-DB dataset
    # DIP recalculates the SMPL poses for TotalCapture dataset. You should acquire the pose data from the DIP authors.
    raw_totalcapture_dip_dir = 'data/TotalCapture/DIP_TotalCapture'  # contain ground-truth SMPL pose (*.pkl)
    raw_totalcapture_official_dir = 'data/TotalCapture/original_TotalCapture'    # contain official gt (S1/acting1/gt_skel_gbl_pos.txt)
    totalcapture_dir = 'data/processed/ground_truth_datasets'          # output path for the preprocessed TotalCapture dataset
    raw_gip_dir = 'data/GIP'   # raw GIP dataset path
    gip_dir = 'data/processed/ground_truth_datasets'         # output path for the preprocessed GIP dataset

    raw_hidden_benchmark_dir = 'data/HiddenDataset/export'  # raw hidden benchmark dataset path
    hidden_benchmark_dir = 'data/processed/ground_truth_datasets'  # path for the hidden benchmark dataset

    result_dir = 'data/processed/PIP/result'                      # output directory for the PIP prediction results
    user_output_dir = 'data/processed/user_output'                # output directory for the user output format
    
    smpl_file = 'data/smplx_models/smpl/SMPL_MALE.pkl'              # official SMPL model path; the standard fallback if no gender is specified
    smpl_male_file = 'data/smplx_models/smpl/SMPL_MALE.pkl'              # SMPL male path
    smpl_female_file = 'data/smplx_models/smpl/SMPL_FEMALE.pkl'            # SMPL female path
    smpl_neutral_file = 'data/smplx_models/smpl/SMPL_NEUTRAL.pkl'        # SMPL neutral path
    smplh_male_file = 'data/smplx_models/smplh/SMPLH_MALE.pkl'       # SMPLH male path
    smplh_female_file = 'data/smplx_models/smplh/SMPLH_FEMALE.pkl'       # SMPLH female path
    smplh_neutral_file = 'data/smplx_models/smplh/SMPLH_NEUTRAL.pkl'       # SMPLH neutral path

    physics_model_file = 'data/urdfmodels/physics.urdf'      # physics body model path
    plane_file = 'data/urdfmodels/plane.urdf'                # (for debug) path to plane.urdf    Please put plane.obj next to it.
    weights_file = 'data/PIP/weights.pt'                # network weight file
    physics_parameter_file = "src/experimental/pip/physics_parameters.json"   # physics hyperparameters


class joint_set:
    leaf = [7, 8, 12, 20, 21]
    full = list(range(1, 24))
    reduced = [1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]
    ignored = [0, 7, 8, 10, 11, 20, 21, 22, 23]

    n_leaf = len(leaf)
    n_full = len(full)
    n_reduced = len(reduced)
    n_ignored = len(ignored)


vel_scale = 3
