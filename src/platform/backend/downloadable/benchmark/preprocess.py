r"""
    Preprocess DIP-IMU and TotalCapture test dataset.
    Synthesize AMASS dataset.

    Please refer to the `paths` in `config.py` and set the path of each dataset correctly.
"""


import articulate as art
import torch
import os
import pickle
from config import paths, amass_data, amass_test_data
import numpy as np
from tqdm import tqdm
import glob


vi_mask = torch.tensor([1961, 5424, 1176, 4662, 411, 3021])
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])


def _compute_imu_local_offset(j_pos_glb,v_pos_glb,j_ori_glb):
    """
    Compute local offset between imu_placement and the corresponding joint position
    
    """
    r_glb = (j_pos_glb[:, ji_mask] - v_pos_glb[:,vi_mask])
    j_ori_glb = j_ori_glb[:, ji_mask]
    r_local_mean = torch.einsum('bij,bijk->bik', r_glb, j_ori_glb).mean(dim=0)
    return r_local_mean # 6,3

def _syn_uwb(p):
    """_summary_
    Synthesize UWB value from joint positions
    """
    return torch.cdist(p,p).view(-1,6,6)

def _syn_acc(v, smooth_n=4):
    r"""
    Synthesize accelerations from vertex positions.
    """
    mid = smooth_n // 2
    acc = torch.stack([(v[i] + v[i + 2] - 2 * v[i + 1]) * 3600 for i in range(0, v.shape[0] - 2)])
    acc = torch.cat((torch.zeros_like(acc[:1]), acc, torch.zeros_like(acc[:1])))
    if mid != 0:
        acc[smooth_n:-smooth_n] = torch.stack(
            [(v[i] + v[i + smooth_n * 2] - 2 * v[i + smooth_n]) * 3600 / smooth_n ** 2
             for i in range(0, v.shape[0] - smooth_n * 2)])
    return acc


def process_amass(test_split=True):
    data_pose, data_trans, data_beta, length, gender = [], [], [], [], []
    if test_split:
        ds_names = amass_test_data
    else:
        ds_names = amass_data
    for ds_name in ds_names:
        for npz_fname in tqdm(sorted(glob.glob(os.path.join(paths.raw_amass_dir, ds_name, ds_name, '*/*_poses.npz')))):
            try: cdata = np.load(npz_fname)
            except: 
                print("- skipping corrupt file -")
                continue

            framerate = int(cdata['mocap_framerate'])
            if framerate == 120: step = 2
            elif framerate == 60 or framerate == 59: step = 1
            else: continue

            data_pose.extend(cdata['poses'][::step].astype(np.float32))
            data_trans.extend(cdata['trans'][::step].astype(np.float32))
            data_beta.append(cdata['betas'][:10])
            length.append(cdata['poses'][::step].shape[0])
            gender.append(cdata['gender'])


    assert len(data_pose) != 0, 'AMASS dataset not found. Check config.py or comment the function process_amass()'
    length = torch.tensor(length, dtype=torch.int)
    shape = torch.tensor(np.asarray(data_beta, np.float32))
    tran = torch.tensor(np.asarray(data_trans, np.float32))
    pose = torch.tensor(np.asarray(data_pose, np.float32)).view(-1, 52, 3)
    pose[:, 23] = pose[:, 37]     # right hand
    pose = pose[:, :24].clone()   # only use body

    # align AMASS global frame with DIP
    amass_rot = torch.tensor([[[1, 0, 0], [0, 0, 1], [0, -1, 0.]]])
    tran = amass_rot.matmul(tran.unsqueeze(-1)).view_as(tran) #x,y,z -> x,z,-y
    pose[:, 0] = art.math.rotation_matrix_to_axis_angle(
        amass_rot.matmul(art.math.axis_angle_to_rotation_matrix(pose[:, 0])))

    print('Synthesizing IMU accelerations and orientations')
    b = 0
    out_pose, out_shape, out_tran, out_joint, out_vrot, out_vacc = [], [], [], [], [], []
    out_offset = []
    out_uwb = []
    out_gender = gender

    for i, l in tqdm(list(enumerate(length))):
        if l <= 12: b += l; print('\tdiscard one sequence with length', l); continue
        p = art.math.axis_angle_to_rotation_matrix(pose[b:b + l]).view(-1, 24, 3, 3)

        smplfile = None
        if gender [i] == 'neutral':
            smplfile = paths.smpl_neutral_file
        elif gender [i] == 'female':
            smplfile = paths.smpl_female_file
        else:
            smplfile = paths.smpl_male_file
        
        body_model = art.ParametricModel(smplfile)
        grot, joint, vert = body_model.forward_kinematics(p, shape[i], tran[b:b + l], calc_mesh=True)
        out_pose.append(pose[b:b + l].clone())  # N, 24, 3
        out_tran.append(tran[b:b + l].clone())  # N, 3
        out_shape.append(shape[i].clone())  # 10
        out_joint.append(joint[:, :24].contiguous().clone())  # N, 24, 3
        out_vacc.append(_syn_acc(vert[:, vi_mask]))  # N, 6, 3 - IMU is on l/r wrist
        out_vrot.append(grot[:, ji_mask])  # N, 6, 3, 3
        out_uwb.append(_syn_uwb(vert[:, vi_mask]))

        offset = _compute_imu_local_offset(joint, vert, grot)
        out_offset.append(offset)
        b += l
    

    # Ground truth
    if not test_split:
        os.makedirs(paths.user_output_dir, exist_ok=True)
        torch.save({'acc': out_vacc, 'ori': out_vrot, 'pose': out_pose, 'tran': out_tran, 'betas': out_shape, 'gender': out_gender, 'uwb': out_uwb, 'offset': out_offset},
                os.path.join(paths.user_output_dir, 'amass_train.pt'))
        print('Preprocessed GT AMASS dataset is saved at', paths.user_output_dir)

    else:
        # User output format
        os.makedirs(paths.user_output_dir, exist_ok=True)
        torch.save({'acc': out_vacc, 'ori': out_vrot, 'betas': out_shape, 'gender': out_gender, 'uwb': out_uwb, 'offset': out_offset},
                os.path.join(paths.user_output_dir, 'amass_test.pt'))
        print('Preprocessed AMASS dataset is saved at', paths.user_output_dir)


def process_dipimu():
    """Not checked and unused
    Test = true
    """
    imu_mask = [7, 8, 11, 12, 0, 2]
    test_split = ['s_09', 's_10']
    accs, oris, poses, trans = [], [], [], []
    betas, genders = [], []

    for subject_name in test_split:
        for motion_name in os.listdir(os.path.join(paths.raw_dipimu_dir, subject_name)):
            path = os.path.join(paths.raw_dipimu_dir, subject_name, motion_name)
            data = pickle.load(open(path, 'rb'), encoding='latin1')
            acc = torch.from_numpy(data['imu_acc'][:, imu_mask]).float()
            ori = torch.from_numpy(data['imu_ori'][:, imu_mask]).float()
            pose = torch.from_numpy(data['gt']).float()

            # fill nan with nearest neighbors
            for _ in range(4):
                acc[1:].masked_scatter_(torch.isnan(acc[1:]), acc[:-1][torch.isnan(acc[1:])])
                ori[1:].masked_scatter_(torch.isnan(ori[1:]), ori[:-1][torch.isnan(ori[1:])])
                acc[:-1].masked_scatter_(torch.isnan(acc[:-1]), acc[1:][torch.isnan(acc[:-1])])
                ori[:-1].masked_scatter_(torch.isnan(ori[:-1]), ori[1:][torch.isnan(ori[:-1])])

            acc, ori, pose = acc[6:-6], ori[6:-6], pose[6:-6]
            if torch.isnan(acc).sum() == 0 and torch.isnan(ori).sum() == 0 and torch.isnan(pose).sum() == 0:
                accs.append(acc.clone())
                oris.append(ori.clone())
                poses.append(pose.clone())
                trans.append(torch.zeros(pose.shape[0], 3))  # dip-imu does not contain translations
                betas.append(torch.zeros(10))  # TODO: change betas if available
                genders.append('male')  # TODO: change
            else:
                print('DIP-IMU: %s/%s has too much nan! Discard!' % (subject_name, motion_name))

    os.makedirs(paths.user_output_dir, exist_ok=True)
    # torch.save({'acc': accs, 'ori': oris, 'pose': poses, 'tran': trans, 'betas': betas, 'gender': genders}, os.path.join(paths.user_output_dir, 'dipimu_test.pt'))
    torch.save({'acc': accs, 'ori': oris, 'betas': betas, 'gender': genders}, os.path.join(paths.user_output_dir, 'dipimu_test.pt'))
    print('Preprocessed DIP-IMU test-set is saved at', paths.user_output_dir)


def process_totalcapture():
    inches_to_meters = 0.0254
    file_name = 'gt_skel_gbl_pos.txt'

    accs, oris, poses, trans = [], [], [], []
    betas, genders = [], []

    for file in sorted(os.listdir(paths.raw_totalcapture_dip_dir)):
        if not file.endswith('.pkl'):
            continue
        data = pickle.load(open(os.path.join(paths.raw_totalcapture_dip_dir, file), 'rb'), encoding='latin1')
        ori = torch.from_numpy(data['ori']).float()[:, torch.tensor([0, 1, 2, 3, 4, 5])]
        acc = torch.from_numpy(data['acc']).float()[:, torch.tensor([0, 1, 2, 3, 4, 5])]
        pose = torch.from_numpy(data['gt']).float().view(-1, 24, 3)

        # acc/ori and gt pose do not match in the dataset
        if acc.shape[0] < pose.shape[0]:
            pose = pose[:acc.shape[0]]
        elif acc.shape[0] > pose.shape[0]:
            acc = acc[:pose.shape[0]]
            ori = ori[:pose.shape[0]]

        assert acc.shape[0] == ori.shape[0] and ori.shape[0] == pose.shape[0]
        accs.append(acc)    # N, 6, 3
        oris.append(ori)    # N, 6, 3, 3
        poses.append(pose)  # N, 24, 3
        betas.append(torch.zeros(10))  # default shape
        genders.append('male')  # or choose based on file name if info is available

    for subject_name in ['S1', 'S2', 'S3', 'S4', 'S5']:
        for motion_name in sorted(os.listdir(os.path.join(paths.raw_totalcapture_official_dir, subject_name))):
            if subject_name == 'S5' and motion_name == 'acting3':
                continue   # no SMPL poses
            f = open(os.path.join(paths.raw_totalcapture_official_dir, subject_name, motion_name, file_name))
            line = f.readline().split('\t')
            index = torch.tensor([line.index(_) for _ in ['LeftFoot', 'RightFoot', 'Spine']])
            pos = []
            while line:
                line = f.readline()
                pos.append(torch.tensor([[float(_) for _ in p.split(' ')] for p in line.split('\t')[:-1]]))
            pos = torch.stack(pos[:-1])[:, index] * inches_to_meters
            pos[:, :, 0].neg_()
            pos[:, :, 2].neg_()
            trans.append(pos[:, 2] - pos[:1, 2])   # N, 3
            # Keep betas and genders consistent
            if len(trans) > len(betas):  # means appending trans later than pose
                betas.append(torch.zeros(10)) # TODO: change betas if available
                genders.append('male') #TODO: change 

    # match trans with poses
    for i in range(len(accs)):
        if accs[i].shape[0] < trans[i].shape[0]:
            trans[i] = trans[i][:accs[i].shape[0]]
        assert trans[i].shape[0] == accs[i].shape[0]

    out_uwb,out_offset = [],[]
    body_model = art.ParametricModel(paths.smpl_file) # no gender input
    # remove acceleration bias and synthesize uwb and offset
    for iacc, pose, tran in zip(accs, poses, trans):
        pose = art.math.axis_angle_to_rotation_matrix(pose).view(-1, 24, 3, 3)
        grot, joint, vert = body_model.forward_kinematics(pose, tran=tran, calc_mesh=True)
        
        # From UIP's preprocessing script https://github.dev/eth-siplab/UltraInertialPoser
        uwb = _syn_uwb(vert[:, vi_mask])
        out_uwb.append(uwb)
        
        offset = _compute_imu_local_offset(joint, vert, grot)
        out_offset.append(offset)

        vacc = _syn_acc(vert[:, vi_mask])
        for imu_id in range(6):
            for i in range(3):
                d = -iacc[:, imu_id, i].mean() + vacc[:, imu_id, i].mean()
                iacc[:, imu_id, i] += d

    # User output format
    os.makedirs(paths.user_output_dir, exist_ok=True)
    torch.save({'acc': accs, 'ori': oris, 'betas': betas, 'gender': genders, "vuwb": out_uwb, "offset":out_offset},
               os.path.join(paths.user_output_dir, 'totalcapture_test.pt'))
    print('Preprocessed TotalCapture dataset is saved at', paths.user_output_dir)

def process_uip_db(test_split=True):
    # Keys: ['acc', 'ori', 'pose', 'tran', 'vuwb', 'offset', 'beta', 'fnames']
    print('Processing UIP-DB dataset...')
    try: 
        data = torch.load(os.path.join(paths.raw_uip_db_dir, 'test.pt' if test_split else 'train.pt'))
    except:
        raise Exception('UIP-DB dataset not found. Check config.py or comment the function process_uip_db()')
    
    acc, ori, pose, tran = data['acc'], data['ori'], data['pose'], data['tran']
    vuwb, offset, beta, fnames = data['vuwb'], data['offset'], data['beta'], data['fnames']
    
    # genders
    subjects = {'subject_0': 0, 'subject_1': 1, 'subject_2': 2, 'subject_3': 3, 'subject_4': 4, 'subject_5': 5, 'subject_6': 6, 'subject_7': 7, 'subject_8': 8, 'subject_9': 9}
    subject_ids = [next(idx for key, idx in subjects.items() if key in fname.lower()) for fname in fnames]
    genders = ['neutral' for _ in subject_ids] #TODO: assuming gender=neutral for all subjects
    
    if not test_split:
        # Save GT
        os.makedirs(paths.user_output_dir, exist_ok=True)
        torch.save({'acc': acc, 'ori': ori, 'pose': pose, 'tran': tran, 'betas': beta, 'gender': genders, 'vuwb': vuwb, 'offset': offset}, os.path.join(paths.user_output_dir, 'uip_db_train.pt'))
        print('Preprocessed UIP-DB dataset is saved at', paths.user_output_dir)
    
    else:
        # Save user output format
        os.makedirs(paths.user_output_dir, exist_ok=True)
        torch.save({'acc': acc, 'ori': ori, 'betas': beta, 'gender': genders, 'vuwb': vuwb, 'offset': offset}, os.path.join(paths.user_output_dir, 'uip_db_test.pt'))
        print('UIP-DB dataset is saved at', paths.user_output_dir)
        return

def process_gip(test_split=True):
    """
    Processes GIP dataset by just renaming and reorganizing the data,
    to match the expected input format for further processing.

    #TODO: gender
    """
    print('Processing GIP dataset...')
    # Folder: test, train
    # in each: person1, person2, vuwb_2human12.pt (= list)
    # in each personX: {test, train}.pt
    # Keys ['acc', 'ori', 'pose', 'tran', 'vuwb', 'gt_uwb', 'gt_uwb_all', 'gt_vert', 'gt_ori', 'gt_acc', 'beta', 'offset', 'joint']
    # used: acc, ori, pose, tran, vuwb, offset, beta


    split = 'test' if test_split else 'train'
    for person in ['person1', 'person2']:
        data = torch.load(os.path.join(paths.raw_gip_dir, split, person, f'{split}.pt'))
        data_2person_vuwb = torch.load(os.path.join(paths.raw_gip_dir, split, f'vuwb_2human12.pt'))
        acc, ori, pose, tran = data['acc'], data['ori'], data['pose'], data['tran']
        vuwb, offset, beta = data['vuwb'], data['offset'], data['beta']

        genders = ['neutral' for _ in range(len(acc))] #TODO: assuming gender for all subjects

        # Save GT
        if split == 'train':
            os.makedirs(paths.user_output_dir, exist_ok=True)
            torch.save({'acc': acc, 'ori': ori, 'pose': pose, 'tran': tran, 'betas': beta, 'gender': genders, 'vuwb': vuwb, 'offset': offset, 'vuwb_2person': data_2person_vuwb}, os.path.join(paths.user_output_dir, f'gip_{person}_train.pt'))
            print(f'Preprocessed GIP (train, {person}) is saved at', paths.user_output_dir)

        if split == "test":
            os.makedirs(paths.user_output_dir, exist_ok=True)
            torch.save({'acc': acc, 'ori': ori, 'betas': beta, 'gender': genders, 'vuwb': vuwb, 'offset': offset, 'vuwb_2person': data_2person_vuwb}, os.path.join(paths.user_output_dir, f'gip_{person}_test.pt'))
            print(f'GIP dataset is saved at', paths.user_output_dir)


def process_hidden(test_split=True):
    try: 
        data = torch.load(os.path.join(paths.raw_hidden_benchmark_dir, 'test.pt' if test_split else 'train.pt'))
    except:
        raise Exception('Hidden dataset not found. Check config.py or comment the function process_hidden()')
    
    acc, ori, pose, tran = data['acc'], data['ori'], data['pose'], data['tran']
    beta, genders, offset, vuwb = data['betas'], data['gender'], data['offset'], data['vuwb']
    
    os.makedirs(paths.user_output_dir, exist_ok=True)
    if not test_split:
        # Save GT
        torch.save(
            {
                'acc': acc,
                'ori': ori,
                'pose': pose,
                'tran': tran,
                'betas': beta,
                'gender': genders,
                'vuwb': vuwb,
                'offset': offset,
            },
            os.path.join(paths.user_output_dir, f'hidden_train.pt')
        )

    if test_split:
        # save normal output
        torch.save(
                {
                    'acc': acc,
                    'ori': ori,
                    'betas': beta,
                    'gender': genders,
                    'vuwb': vuwb,
                    'offset': offset,
                },
                os.path.join(paths.user_output_dir, f'hidden_test.pt')
            )

        print('Preprocessed Hidden dataset saved at', paths.user_output_dir)

if __name__ == '__main__':
    # process_dipimu()

    process_amass(test_split=False)
    process_amass(test_split=True)

    process_totalcapture() # Test

    process_uip_db(test_split=False)
    process_uip_db(test_split=True)

    process_gip(test_split=False)
    process_gip(test_split=True)

    process_hidden(test_split=False)
    process_hidden(test_split=True)
