
class settings:
    S = 6
    gender = None
    
class paths:
    # Setup
    current_subject_folder = "SB01" # Name every related folder/file this way (rosbag folder, npz, bvh)
    
    # automatically set gender if known; else male
    settings.gender = "female" if current_subject_folder.startswith(("YY", "RA", "MH")) else "male"
    smpl_file = f"../data/smplx_models/smpl/SMPL_{settings.gender.upper()}.npz"
    smpl_pkl_file = f"../data/smplx_models/smpl/SMPL_{settings.gender.upper()}_torch.pkl"
    smpl_pkl_file_raw = f"../data/smplx_models/smpl/SMPL_{settings.gender.upper()}.pkl"
    xsens_bvh_dir = "../data/HiddenDataset/xsens_raw_bvh" # .bvh
    xsens_smpl_dir = "../data/HiddenDataset/xsens_raw_smpl" # .npz
    imu_uwb_opt_raw_data = "../data/HiddenDataset/imu_uwb_opt/raw_data" # containes the different rosbag folders with all imu.csv and matching.csv files 
    exec_dir = "tracking/processing" # contains the code; specifically it contains the info.csv etc. files needed for processing
    figs_dir = exec_dir+"/figs"

    # Gets created during processing
    xsens_cut_smpl_dir = "../data/HiddenDataset/xsens_cut_smpl" # cut from jump to jump
    xsens_opt_dir = "../data/HiddenDataset/xsens_opt" # synchronized with OptiTrack
    xsens_gt_dir = "../data/HiddenDataset/xsens_gt" # synchronized with OptiTrack and corrected
    imu_uwb_opt_processed_data = "../data/HiddenDataset/imu_uwb_opt/processed_data" # imu_60hz.csv, map_imu_uwb.csv
    tpose_calib_dir = "../data/HiddenDataset/tpose_calibration" # contains the t-pose calibration results
    results_dir = "../data/HiddenDataset/results"
    export_dir = "../data/HiddenDataset/export"

    # imu_uwb_opt_raw_data_segment = "../data/HiddenDataset/imu_uwb_opt/raw_data_segment"
