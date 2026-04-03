# AMASS training split
amass_data = ["ACCAD", "BMLhandball", "BMLmovi", "BMLrub", "CMU", "CNRS", "DFaust", "EKUT", "EyesJapanDataset", "GRAB", "HDM05", "HUMAN4D", "HumanEva", "KIT", "MoSh", "PosePrior", "SFU", "SOMA", "SSM", "TCDHands", "Transitions", "WEIZMANN"]
amass_test_data = ['DanceDB'] # Test split

class paths:
    BASE = 'data'

    raw_amass_dir = f'{BASE}/AMASS'      # raw AMASS dataset path (raw_amass_dir/ACCAD/ACCAD/s001/*.npz)

    raw_dipimu_dir = f'{BASE}/DIP_IMU'   # raw DIP-IMU dataset path (raw_dipimu_dir/s_01/*.pkl)
    raw_uip_db_dir = f'{BASE}/UIP_DB'   # raw UIP-DB dataset path

    # DIP recalculates the SMPL poses for TotalCapture dataset. You should acquire the pose data from the DIP authors.
    raw_totalcapture_dip_dir = f'{BASE}/TotalCapture/DIP_TotalCapture'  # contain ground-truth SMPL pose (*.pkl)
    raw_totalcapture_official_dir = f'{BASE}/TotalCapture/original_TotalCapture'    # contain official gt (S1/acting1/gt_skel_gbl_pos.txt)

    raw_gip_dir = f'{BASE}/GIP'   # raw GIP dataset path

    raw_hidden_benchmark_dir = f'{BASE}/HiddenDataset'  # raw hidden benchmark dataset path

    user_output_dir = f'{BASE}/processed/benchmark'                # output directory 
    
    smpl_file = f'{BASE}/smplx_models/smpl/SMPL_MALE.pkl'              # official SMPL model path; the standard fallback if no gender is specified
    smpl_male_file = f'{BASE}/smplx_models/smpl/SMPL_MALE.pkl'              # SMPL male path
    smpl_female_file = f'{BASE}/smplx_models/smpl/SMPL_FEMALE.pkl'            # SMPL female path
    smpl_neutral_file = f'{BASE}/smplx_models/smpl/SMPL_NEUTRAL.pkl'        # SMPL neutral path