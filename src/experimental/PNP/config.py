"""
Configuration file for dataset paths and model files.
"""

class paths:
    # Only TotalCapture (DIP) and UIP-DB are adjusted for now (@shubold)
    output_dir =          'data/processed/PNP/prepared_datasets'
    results_dir =       'data/processed/PNP/results'

    tc_vicon_gt_dir = 'data/TotalCapture/original_TotalCapture'              # download from TotalCapture page
    tc_gyro_mag = 'data/TotalCapture/gyro_mag'                                # download from TotalCapture page
    tc_imu_calib_dir = 'data/TotalCapture/IMU_data'                              # download from TotalCapture page
    tc_DIP_smpl_dir = 'data/TotalCapture/DIP_TotalCapture'                   # SMPL pose calculated by DIP. Download from DIP page

    amass_dir = 'data/AMASS'
    dipimu_dir = 'data/DIP_IMU'                                              # download from DIP_IMU page
    uipdb_dir = 'data/UIP_DB'                                               # download from UIP-DB page
    amass_dir = 'data/AMASS'                                               # download from AMASS page
    gip_dir = 'data/GIP'                                                   # download from GIP page
    hidden_dir = 'data/HiddenDataset/export'

    # Evaluation
    test_datasets_dir =   'data/processed/PNP/prepared_datasets'           # put the preprocessed test datasets here
    weights_file = 'data/weights/PNP/weights.pt'      # put pretrained weights here
    physics_model_file = 'models/physics.urdf'        # physics body model path
    plane_file = 'models/plane.urdf'                   # put plane.obj next to it.
    physics_params_json_file = 'physics_parameters.json'
    smpl_model_file = 'data/smplx_models/smpl/SMPL_MALE.pkl'
