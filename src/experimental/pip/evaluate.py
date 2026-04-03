import sys
import torch
import tqdm
from config import *
from utils import *
import os
import numpy as np
import shutil
import matplotlib.pyplot as plt
import articulate as art
from articulate.utils.rbdl import *
from net import PIP
import json

torch.set_printoptions(sci_mode=False)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = 'Times New Roman'
plt.figure(dpi=200)
plt.grid(linestyle='-.')
plt.xlabel('Real travelled distance (m)', fontsize=16)
plt.ylabel('Mean translation error (m)', fontsize=16)
plt.title('Cumulative Translation Error', fontsize=18)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device = "cpu"
print(f"Using device: {device}")


class ReducedPoseEvaluator:
    """
    Calculates the errors between predicted and target poses, while ignoring some defined joints.
    """

    def __init__(self, official_model_file=paths.smpl_file, is_smplh=False, betas=None, joint_mask=None, ignored_joint_mask=None):
        self._base_motion_loss_fn = art.FullMotionEvaluator(
            official_model_file,
            joint_mask=joint_mask,
            device=device,
            betas=betas,
        )
        self.is_smplh = is_smplh
        self.ignored_joint_mask = ignored_joint_mask

    def __call__(self, pose_p, pose_t, tran_p, tran_t):
        joint_count = 52 if self.is_smplh else 24
        pose_p = pose_p.clone().to(device).view(-1, joint_count, 3, 3)
        pose_t = pose_t.clone().to(device).view(-1, joint_count, 3, 3)

        tran_p = tran_p - tran_p[0] # make the prediction start at 0,0,0
        tran_t = tran_t - tran_t[0] # make the target start at 0,0,0
        
        if self.ignored_joint_mask is not None:
            mask = self.ignored_joint_mask.to(pose_p.device)
            pose_p[:, mask] = torch.eye(3, device=pose_p.device)
            pose_t[:, mask] = torch.eye(3, device=pose_t.device)
        errs = self._base_motion_loss_fn(pose_p=pose_p, pose_t=pose_t)
        return torch.stack([errs[9], errs[3], errs[0] * 100, errs[4] / 1000, errs[12]*100, errs[11]*100])
    # reduced returns: 0 sip, 1 angle, 2 joint_pos, 3 jitter, 4 foot_sliding, 5 foot_pen
    

class FullPoseEvaluator:
    def __init__(self, official_model_file=paths.smpl_file, is_smplh = False, betas=None):
        self._base_motion_loss_fn = art.FullMotionEvaluator(
            official_model_file, 
            device=device, 
            betas=betas
        )
        self.is_smplh = is_smplh
    def __call__(self, pose_p, pose_t, tran_p, tran_t):
        pose_p = pose_p.to(device)
        pose_t = pose_t.to(device)
        tran_p = tran_p.to(device)
        tran_t = tran_t.to(device)
        errs = self._base_motion_loss_fn(pose_p=pose_p, pose_t=pose_t, tran_p=tran_p, tran_t=tran_t)
        return torch.stack([errs[4] / 1000, errs[6], errs[13]*60], dim=0)
    # full returns 0 abs_jitter, 1 drift, 2 mpjve

def _replace_nan_with_none(obj):
    """Helper to replace NaN/Inf with None for JSON serialization"""
    if isinstance(obj, dict):
        return {k: _replace_nan_with_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_replace_nan_with_none(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_replace_nan_with_none(v) for v in obj)
    # Handle numpy scalars and Python floats
    try:
        if isinstance(obj, (float, np.floating)):
            if not np.isfinite(obj):
                return None
    except Exception:
        pass
    return obj

def evaluate_zmp_distance(poses, trans, fps=60, foot_radius=0.1):
    """Not used, not checked."""
    qs = smpl_to_rbdl(poses, trans)
    qdots = np.empty_like(qs)
    qdots[1:, :3] = (qs[1:, :3] - qs[:-1, :3]) * fps
    qdots[1:, 3:] = art.math.angle_difference(qs[1:, 3:], qs[:-1, 3:]) * fps
    qdots[0] = qdots[1]
    qddots = (qdots[1:] - qdots[:-1]) * fps
    qddots = np.concatenate((qddots[:1], qddots))
    rbdl_model = RBDLModel(paths.physics_model_file)

    floor_height = []
    for q in qs[2:30]:
        lp = rbdl_model.calc_body_position(q, Body.LFOOT)
        rp = rbdl_model.calc_body_position(q, Body.RFOOT)
        floor_height.append(lp[1])
        floor_height.append(rp[1])
    floor_height = torch.tensor(floor_height).mean() + 0.01

    dists = []
    for q, qdot, qddot in zip(qs, qdots, qddots):
        lp = rbdl_model.calc_body_position(q, Body.LFOOT)
        rp = rbdl_model.calc_body_position(q, Body.RFOOT)
        if lp[1] > floor_height and rp[1] > floor_height:
            continue

        zmp = rbdl_model.calc_zero_moment_point(q, qdot, qddot)
        ap = (zmp - lp)[[0, 2]]
        ab = (rp - lp)[[0, 2]]
        bp = (zmp - rp)[[0, 2]]
        if lp[1] <= floor_height and rp[1] <= floor_height:
            # point to line segment distance
            r = (ap * ab).sum() / (ab * ab).sum()
            if r < 0:
                d = np.linalg.norm(ap)
            elif r > 1:
                d = np.linalg.norm(bp)
            else:
                d = np.sqrt((ap * ap).sum() - r * r * (ab * ab).sum())
        else:
            # point to point distance
            d = np.linalg.norm(ap if lp[1] <= floor_height else bp)
        dists.append(max(d - foot_radius, 0))

    return sum(dists) / len(dists)


def run_pipeline(net, data_dir, data_name, sequence_ids):
    """
    Run PIP `net` using the imu data loaded from `data_dir`.
    @returns: a dict of predictions keyed by sequence id.
    """
    print('Loading imu data from "%s/%s"' % (data_dir, data_name))
    # Ground Truth
    data = torch.load(os.path.join(data_dir, '%s_test_gt.pt' % data_name))
    accs, rots, poses, betas, gender = data['acc'], data['ori'], data['pose'], data['betas'], data['gender']
    init_poses = [art.math.axis_angle_to_rotation_matrix(_[0]) for _ in poses]
    betas = [betas[i] if isinstance(betas, list) else betas for i in range(len(poses))]
    genders = [gender[i] if isinstance(gender, list) else gender for i in range(len(poses))]

    output_dir = os.path.join(paths.result_dir, data_name)
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{data_name}.pt")

    # Load existing predictions if available
    predictions = {}
    if os.path.exists(save_path):
        try:
            predictions = torch.load(save_path)
            print(f"Loaded existing predictions from {save_path} ({len(predictions)} sequences).")
        except Exception as e:
            print(f"Failed to load existing file ({e}), starting fresh.")
    else:
        print("No existing predictions found ...")

    print("Creating predictions ...")
    for i in tqdm.tqdm(sequence_ids):
        try:
            pose, tran = net.predict(accs[i], rots[i], init_poses[i])
            predictions[i] = {
                'pose': pose.cpu(),
                'tran': tran.cpu(),
                'betas': betas[i],
                'gender': genders[i]
            }

            # Save incrementally
            torch.save(predictions, save_path)

        except Exception as e:
            print(f"Error processing sequence {i}: {e}")
            predictions[i] = {'pose': torch.full((1, 24, 3), float('nan')), 'tran': torch.full((1, 3), float('nan')), 'betas': float('nan'), 'gender': float('nan')}
            continue

    print(f"\nAll predictions saved in {save_path}")
    return

def pip_create_predictions(net, data_dir, data_name, flush_cache=False, sequence_ids=None) -> None:
    """
    Create predictions for the PIP method and save to disk.
    If `sequence_ids` is None, process all sequences found in the data file.

    @param net: the PIP network instance
    @param data_dir: directory containing the input data file `<data_name>_test_gt.pt like 'totalcapture_test_gt.pt'`
    @param data_name: name of the dataset to process
    @param flush_cache: if True, delete any existing results
    @param sequence_ids: list of sequence IDs to process, or None to process all found
    @returns: None, results saved to disk.
    """
    result_dir = os.path.join(paths.result_dir, data_name)
    print_title('Evaluating "%s" on "%s"' % (net.name, data_name))

    # Load ground truth just to determine available sequence ids
    pose_t_all = torch.load(os.path.join(data_dir, '%s_test_gt.pt' % data_name))['pose']

    if sequence_ids is None:
        sequence_ids = list(range(len(pose_t_all)))
    
    if flush_cache and os.path.exists(result_dir):
        print(f"Deleting existing results in {result_dir} ...")
        try:
            shutil.rmtree(result_dir)
            print("Done.")
        except Exception as e:
            print(f"Failed to delete existing results: {e}. Continuing ...")

    print(f"Generating predictions for {data_name} with sequence IDs {sequence_ids} ({len(sequence_ids)} out of {len(pose_t_all)} possible)")
    run_pipeline(net, data_dir=data_dir, data_name=data_name, sequence_ids=sequence_ids)

    # Verify saved content by reloading
    try:
        save_path = os.path.join(paths.result_dir, data_name, f"{data_name}.pt")
        saved = torch.load(save_path)
        if isinstance(saved, dict):
            skeys = sorted(list(saved.keys()))
            print(f"Saved file check: type={type(saved)}, num_sequences={len(skeys)}, keys(sample)={skeys[:10]}{' ...' if len(skeys) > 10 else ''}")
        else:
            print(f"Saved file check: type={type(saved)} (unexpected)")
    except Exception as _e:
        print(f"Failed to reload saved predictions: {_e}")


def validate_payload(d: dict) -> None:
    """ 
    Basic validation of user payload structure and types before accessing data. 
    @param d: dict loaded from .pt file.
    @raises: AssertionError if validation fails
    """
    
    req_keys = ["pose", "tran", "betas", "gender"]
    assert list(d.keys())[:4] == req_keys, \
        f"Bad key order: expected {req_keys}, got {list(d.keys())}"

    poses, trans = d["pose"], d["tran"]
    assert isinstance(poses, list) and isinstance(trans, list), "pose/tran must be lists"
    assert len(poses) == len(trans), "pose and tran list lengths must match"

    for i, (p, t) in enumerate(zip(poses, trans)):
        assert p.ndim == 3 and p.shape[1:] == (24, 3), f"pose[{i}] must be (T,24,3)"
        assert t.ndim == 2 and t.shape[1] == 3 and t.shape[0] == p.shape[0], \
            f"tran[{i}] must be (T,3) and match pose[{i}] T"

    betas = d["betas"]
    if isinstance(betas, list):
        assert len(betas) == len(poses), "betas list must match number of sequences"
        assert all((b.ndim == 1 and b.shape[0] == 10) for b in betas), "each betas must be (10,)"
    else:
        assert betas.ndim == 1 and betas.shape[0] == 10, "betas must be (10,)"

    gender = d["gender"]
    if isinstance(gender, list):
        assert len(gender) == len(poses), "gender list must match number of sequences"
    else:
        assert isinstance(gender, str), "gender must be str or list[str]"

    print("OK: payload passes basic validation")

# Weighted mean helper
def _weighted_nanmean(values, weights):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        return float('nan')
    v, w = v[mask], w[mask]
    return float(np.sum(w * v) / np.sum(w))

def move_to_device(obj):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, list):
        # only move if all elements are tensors
        if all(isinstance(v, torch.Tensor) for v in obj):
            return [v.to(device) for v in obj]
        else:
            return obj  # e.g. list of strings like gender
    return obj  # leave str, None, etc. untouched


def evaluate(data_name,
             evaluate_pose, predictions_dir, sequence_ids=None, expanded_ignored_joints=False) -> None:
    """
    Evaluate predictions for `data_name` found in `predictions_dir`.
    If `sequence_ids` is None, evaluate all sequences found in the predictions file.
    Results are saved/appended to `predictions_dir/evaluation.json`.

    @param data_name: name of the dataset to evaluate, must be in `test_datasets`. E.g. 'totalcapture'
    @param sequence_ids: list of sequence IDs to evaluate, or None to evaluate all found
    @param evaluate_pose: whether to evaluate pose metrics
    @param evaluate_tran: whether to evaluate translation metrics
    @param predictions_dir: directory containing the predictions file `<data_name>.pt` and where to save `evaluation.json`.
    """
    print_title('Evaluating on "%s"' % data_name)
    print("Given path for predictions: %s" % predictions_dir)
    assert data_name in test_datasets, f"Dataset '{data_name}' not in test datasets."
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # Ground truth data
    try:
        d = torch.load(os.path.join(paths.ground_truth_dir, '%s_test_gt.pt' % data_name))
        d = {k: move_to_device(v) for k, v in d.items()}
        pose_t_all, tran_t_all, betas_t, gender_t = d['pose'], d['tran'], d['betas'], d['gender']
        assert pose_t_all is not None and tran_t_all is not None, "Ground truth pose/tran missing"
        assert betas_t is not None and gender_t is not None, "Ground truth betas/gender missing"
        assert isinstance(betas_t, list) and isinstance(gender_t, list), "Ground truth betas/gender must be lists"
        
    except Exception as e:
        print(f"Failed to load ground truth data for {data_name}: {e}. Maybe data is missing, corrupted, or in an unexpected format.")
        return

    # Load all predictions from .pt file in predictions_dir
    pred_file_path = os.path.join(predictions_dir, f"{data_name}.pt")
    try:
        pred_store = torch.load(pred_file_path)
    except Exception as e:
        print(f"Failed to load predictions file: {pred_file_path}. May be corrupted or in an unexpected format: {e}")
        raise
    if not isinstance(pred_store, dict):
        raise ValueError(f"Predictions file {pred_file_path} does not contain a dict, got {type(pred_store)}")
    
    # Get sequence IDs to evaluate
    all_pred_ids = sorted(int(k) for k in pred_store.keys())
    if sequence_ids is None:
        print("Warning: No sequence_ids provided, evaluating all sequences found.")
        sequence_ids = all_pred_ids
    else:
        # Only evaluate sequence_ids that are present in the predictions file
        sequence_ids = [i for i in sequence_ids if i in all_pred_ids]

    # Check for already evaluated sequences in evaluation.json if it exists
    eval_json_path = os.path.join(predictions_dir, 'evaluation.json')
    if os.path.exists(eval_json_path):
        try:
            with open(eval_json_path, 'r') as f:
                merged = json.load(f)
        except Exception as e:
            print(f"Warning: Could not read evaluation.json for skipping evaluated sequences: {e}")

    print(f"Evaluating sequences: {sequence_ids}.")
    pose_errors = []
    frames_used = []
    tran_win_counts = []
    tran_errors = {window_size: [] for window_size in list(range(1, 8))}
    
    for i in tqdm.tqdm(sequence_ids):
        try:
            result = pred_store[str(i)] if str(i) in pred_store else pred_store[i]
        except Exception:
            print(f"\nWarning: No prediction found for sequence id: {i} in {pred_file_path}.")
            raise
        pose_p, tran_p = result["pose"], result["tran"]
        betas_p, gender_p = result["betas"], result["gender"]
        if betas_p is None:
            betas_p = betas_t[i]
        if gender_p is None:
            gender_p = gender_t[i]
        if isinstance(betas_p, torch.Tensor):
            betas_p = betas_p.to(device)
        
        pose_p = pose_p.to(device)
        if tran_p is None:
            tran_p = torch.zeros((pose_p.shape[0], 3), device=device)
        tran_p = tran_p.to(device)
        pose_t, tran_t = pose_t_all[i].to(device), tran_t_all[i].to(device)
        if pose_p.shape[0] != pose_t.shape[0]:
            print(f"Seq {i} Frame mismatch: Prediction {pose_p.shape[0]}, ground truth {pose_t.shape[0]}")
            # Trim to shortest
            min_frames = min(pose_p.shape[0], pose_t.shape[0])
            pose_p, tran_p = pose_p[:min_frames], tran_p[:min_frames]
            pose_t, tran_t = pose_t[:min_frames], tran_t[:min_frames]

        # Track number of frames actually evaluated for this sequence
        try:
            T_used = int(min(pose_p.shape[0], pose_t.shape[0]))
        except Exception:
            T_used = int(pose_t.shape[0])
        frames_used.append(T_used)
        try:
            if evaluate_pose:
                # choose model file by gender if available; fallback to generic smpl file
                gender_i = gender_p
                gender_str = (gender_i if isinstance(gender_i, str) else 'male') or 'male'
                gender_str = gender_str.lower()
                if gender_i != gender_str:
                    print(f"WARNING: gender changed from {gender_i} to {gender_str} for sequence {i}")
                    
                if gender_str.startswith('f'):
                    print(f"Using Female model for sequence {i}")
                    model_file = getattr(paths, 'smpl_female_file', getattr(paths, 'smpl_file', paths.smpl_file))
                elif gender_str.startswith('n'):
                    print(f"Using Neutral model for sequence {i}")
                    model_file = getattr(paths, 'smpl_neutral_file', getattr(paths, 'smpl_file', paths.smpl_file))
                else: 
                    print(f"Using Male model for sequence {i}")
                    model_file = getattr(paths, 'smpl_male_file', getattr(paths, 'smpl_file', paths.smpl_file))

                # instantiate SIP and full evaluators per sequence with that shape
                ignored_joints = torch.tensor([0, 7, 8, 10, 11, 20, 21, 22, 23]) if expanded_ignored_joints else torch.tensor([7, 8, 20, 21, 22, 23])
                reduced_pose_evaluator = ReducedPoseEvaluator(
                    official_model_file=model_file,
                    is_smplh=False,
                    betas=betas_p,
                    joint_mask=torch.tensor([1, 2, 16, 17]),
                    ignored_joint_mask=ignored_joints
                )
                reduced_no_ignore = ReducedPoseEvaluator(
                    official_model_file=model_file,
                    is_smplh=False,
                    betas=betas_p,
                    joint_mask=torch.tensor([1, 2, 16, 17])
                )

                full_pose_evaluator_seq = FullPoseEvaluator(
                    official_model_file=model_file,
                    is_smplh=False,
                    betas=betas_p
                )

                pose_t_rotmat = art.math.axis_angle_to_rotation_matrix(pose_t).to(device).view_as(pose_p)

                # Evaluate metrics
                errs_red = reduced_pose_evaluator(pose_p, pose_t_rotmat, tran_p, tran_t)
                errs_red_no_ignore = reduced_no_ignore(pose_p, pose_t_rotmat, tran_p, tran_t)
                errs_full = full_pose_evaluator_seq(pose_p, pose_t_rotmat, tran_p, tran_t)

                # nan_pair = torch.full((2,), float('nan'), device=pose_p.device)
                pose_errors.append(
                    torch.stack([
                        errs_red[0],            # SIP
                        errs_red[1],            # Angle
                        errs_red[2],            # Joint Pos
                        errs_red[3],            # Jitter
                        errs_full[0],           # Abs Jitter
                        errs_full[1],           # Drift
                        errs_red_no_ignore[5],  # Foot Pen
                        errs_red_no_ignore[4],  # Foot Sliding
                        errs_full[2],           # MPJVE
                    ])
                )

            torch.cuda.empty_cache()
        except Exception as e:
            # Append NaNs to keep alignment (5 metrics x 2 stats: mean/std)
            print(f"Error evaluating pose for sequence {i}: {e}")
            try:
                nan_err = torch.full((5, 2), float('nan'), dtype=torch.float32, device=pose_p.device)
            except Exception:
                nan_err = torch.full((5, 2), float('nan'))
            pose_errors.append(nan_err)
            

        try: # evaluate translation over different window sizes
            total_win_seq = 0
            # compute gt move distance at every frame
            move_distance_t = torch.zeros(tran_t.shape[0])
            v = (tran_t[1:] - tran_t[:-1]).norm(dim=1)
            for j in range(len(v)):
                move_distance_t[j + 1] = move_distance_t[j] + v[j]

            for window_size in tran_errors.keys():
                # find all pairs of start/end frames where gt moves `window_size` meters
                frame_pairs = []
                start, end = 0, 1
                while end < len(move_distance_t):
                    if move_distance_t[end] - move_distance_t[start] < window_size:
                        end += 1
                    else:
                        if len(frame_pairs) == 0 or frame_pairs[-1][1] != end:
                            frame_pairs.append((start, end))
                        start += 1

                # calculate mean distance error
                errs = []
                for start, end in frame_pairs:
                    vel_p = tran_p[end] - tran_p[start]
                    vel_t = tran_t[end] - tran_t[start]
                    errs.append((vel_t - vel_p).norm() / (move_distance_t[end] - move_distance_t[start]) * window_size)
                # record windows used for this size
                total_win_seq += len(errs)
                if len(errs) > 0:
                    tran_errors[window_size].append(sum(errs) / len(errs))
            tran_win_counts.append(int(total_win_seq))

        except Exception as e:
            # Skip
            print(f"Error evaluating translation for sequence {i}: {e}")
            for window_size in tran_errors.keys():
                tran_errors[window_size].append(float('nan'))
            tran_win_counts.append(0)

    if len(pose_errors) == 0:
        print("Warning: No pose errors calculated. Exiting evaluation.")
        return

    # Compute per-sequence metrics as {data_name: {sequence_id: {...}}}
    seq_metrics = {}
    pose_errors_tensor = torch.stack(pose_errors)
    for row_idx, (idx, pose_err) in enumerate(zip(sequence_ids, pose_errors_tensor)):
        seq_metrics[int(idx)] = {
            "frames": int(frames_used[row_idx]) if row_idx < len(frames_used) else int(pose_t_all[int(idx)].shape[0]),
            "tran_win_count": int(tran_win_counts[row_idx]) if (row_idx < len(tran_win_counts)) else 0,
            "sip_mean": pose_err[0][0].item(),
            "sip_std": pose_err[0][1].item(), 
            "angle_mean": pose_err[1][0].item(),
            "angle_std": pose_err[1][1].item(),
            "joint_pos_mean": pose_err[2][0].item(),
            "joint_pos_std": pose_err[2][1].item(),
            "jitter_mean": pose_err[3][0].item(),
            "jitter_std": pose_err[3][1].item(),
            "abs_jitter_mean": pose_err[4][0].item(),
            "abs_jitter_std": pose_err[4][1].item(),
            "drift_mean": pose_err[5][0].item(),
            "drift_std": pose_err[5][1].item(),
            "foot_pen_mean": pose_err[6][0].item(),
            "foot_pen_std": pose_err[6][1].item(),
            "foot_sliding_mean": pose_err[7][0].item(),
            "mpjve_mean": pose_err[8][0].item(),
            "mpjve_std": pose_err[8][1].item(),
        }

    for i, idx in enumerate(sequence_ids):
        # mean within this sequence (over frames)
        if i < len(tran_errors[2]):
            seq_metrics[int(idx)]["trans_2m_mean"] = (
                torch.tensor(tran_errors[2][i], device=device).mean().item()
            )
        else:
            seq_metrics[int(idx)]["trans_2m_mean"] = float("nan")

        if i < len(tran_errors[5]):
            seq_metrics[int(idx)]["trans_5m_mean"] = (
                torch.tensor(tran_errors[5][i], device=device).mean().item()
            )
        else:
            seq_metrics[int(idx)]["trans_5m_mean"] = float("nan")
            
    # Save sequence metrics to evaluation.json
    eval_json_path = os.path.join(predictions_dir, 'evaluation.json')
    merged = {"sequence_metrics": {}}
    if os.path.exists(eval_json_path):
        try:
            with open(eval_json_path, 'r') as f:
                merged = json.load(f)
        except Exception as e:
            print(f"Warning: failed to read existing evaluation.json, recreating. Error: {e}")
            merged = {"sequence_metrics": {}}

    # Ensure top-level keys are dicts
    if not isinstance(merged.get("sequence_metrics"), dict):
        merged["sequence_metrics"] = {}

    # Replace/insert this dataset
    if data_name not in merged["sequence_metrics"]:
        merged["sequence_metrics"][data_name] = {}
    merged["sequence_metrics"][data_name].update(seq_metrics)

    print("Saving evaluation results (sequence metrics only)...")
    try:
        cleaned = _replace_nan_with_none(merged)
        with open(eval_json_path, 'w') as f:
            json.dump(cleaned, f, indent=2, allow_nan=False)
        print("Evaluation results saved successfully.")
    except Exception as e:
        print(f"Error saving evaluation results: {e}")
        raise

def run_pip(dataset: str) -> None:
    """Terminates process after running."""
    net = PIP()

    if dataset == 'totalcapture':
        pip_create_predictions(net, paths.totalcapture_dir, 'totalcapture', sequence_ids=None)
    if dataset == 'uip_db':
        pip_create_predictions(net, paths.uip_db_dir, 'uip_db', sequence_ids=None)
    if dataset == 'amass':
        pip_create_predictions(net, paths.amass_dir, 'amass', sequence_ids=None)
    if dataset == 'hidden':
        pip_create_predictions(net, paths.hidden_benchmark_dir, 'hidden', sequence_ids=None)
    if dataset == 'gip_person1':
        pip_create_predictions(net, paths.gip_dir, 'gip_person1', sequence_ids=None)
    if dataset == 'gip_person2':
        pip_create_predictions(net, paths.gip_dir, 'gip_person2', sequence_ids=None)

    print("Evaluation complete. Exiting script.")
    sys.exit()


def start_evaluation(path: str, expanded_ignored_joints: bool) -> None:
    """
    Start full evaluation for all datasets found in `path`. (i.e. all `<data_name>.pt` files)

    expanded_ignored_joints: whether to use expanded ignored joints set during pose evaluation.

    With expanded ignored joints, the following joints are ignored during pose evaluation:
    [0, 7, 8, 10, 11, 20, 21, 22, 23]
    Without expanded ignored joints, only:
    [7, 8, 20, 21, 22, 23]
    """
    print("Running full evaluation with expanded ignored joints..." 
          if expanded_ignored_joints 
          else "Running full evaluation reduced ignored joints...")
    
    try:
        # Load Config + Set default config
        config_path = os.path.join(path, 'config.json')
        config = {
            'eval_tran': True
        }
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                try:
                    user_config = json.load(f)
                    config.update(user_config)
                    print(f"Loaded user config: {user_config}")
                except Exception as e:
                    print(f"Warning: failed to parse config.json, using defaults. Error: {e}")
        print(f"Using config: {config}")
        eval_tran = config.get('eval_tran', True)

        # Discover all dataset prediction files in the provided path
        found_any = False
        for data_name in test_datasets:
            pred_file_path = os.path.join(path, f'{data_name}.pt')
            if not os.path.exists(pred_file_path):
                print(f"Skipping '{data_name}': no predictions file found")
                continue

            found_any = True
            print(f"\nProcessing dataset '{data_name}'")
            pred_store = torch.load(pred_file_path)

            # Infer sequence IDs from the predictions container
            if isinstance(pred_store, dict):
                try:
                    sequence_ids = sorted(int(k) for k in pred_store.keys())
                except Exception:
                    sequence_ids = sorted([int(k) for k in pred_store.keys() if str(k).isdigit()])
            else:
                raise ValueError(f'Unsupported predictions file type of {data_name} in {pred_file_path}: {type(pred_store)}')

            print(f"Using sequence IDs in {data_name}.pt: {sequence_ids}")

            # Batch the sequence_ids into batches to avoid OOM
            batch_size = 4
            total = len(sequence_ids)
            num_batches = (total + batch_size - 1) // batch_size
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, total)
                batch = sequence_ids[start_idx:end_idx]
                print(f"Processing batch {batch_idx+1}/{num_batches} (sequences: {batch})")
                evaluate(
                    data_name=data_name,
                    evaluate_pose=True,
                    predictions_dir=args.path,
                    sequence_ids=batch,
                    expanded_ignored_joints=expanded_ignored_joints,
                )

        # For all datasets
        _ = compute_overall_metrics_from_json(path, evaluate_tran=eval_tran)

        if not found_any:
            raise FileNotFoundError(f"No known dataset predictions found in {args.path}.")
        
        print("Full evaluation completed.")
    except Exception as e:
        print(f"Error during full evaluation: {e}")
        raise


def compute_overall_metrics_from_json(predictions_dir: str, evaluate_tran: bool):
    """
    Loads evaluation.json from predictions_dir and computes overall metrics for all datasets inside.
    Returns a dict of {dataset: overall_metrics_dict}
    If only one dataset is present, returns its metrics dict directly.
    """
    import os
    import json
    eval_json_path = os.path.join(predictions_dir, 'evaluation.json')
    if not os.path.exists(eval_json_path):
        # No evaluation.json exists yet, return None metrics
        return {
            "angle": None,
            "sip": None,
            "joint_pos": None,
            "jitter": None,
            "abs_jitter": None,
            "drift": None,
            "foot_pen": None,
            "foot_sliding": None,
            "mpjve": None,
            "trans_2m": None,
            "trans_5m": None,
        }
    with open(eval_json_path, 'r') as f:
        merged = json.load(f)
    sequence_metrics = merged.get("sequence_metrics", {})
    # If no dataset present, return None metrics
    if not sequence_metrics:
        return {
            "angle": None,
            "sip": None,
            "joint_pos": None,
            "jitter": None,
            "abs_jitter": None,
            "drift": None,
            "foot_pen": None,
            "foot_sliding": None,
            "mpjve": None,
            "trans_2m": None,
            "trans_5m": None,
        }
    # Compute overall metrics for all datasets in sequence_metrics
    overall_results = {}
    for data_name, seq_metrics in sequence_metrics.items():
        vals = list(seq_metrics.values())
        if vals:
            frame_counts = [v.get("frames", 0) for v in vals]
            tran_counts  = [v.get("tran_win_count", 0) if v.get("tran_win_count", 0) > 0 else v.get("frames", 0) for v in vals]
            def safe_get(v, k):
                return v.get(k, float('nan')) if v.get(k, None) is not None else float('nan')
            overall_metrics_dataset = {
                "angle": _weighted_nanmean([safe_get(v, "angle_mean") for v in vals], frame_counts),
                "sip": _weighted_nanmean([safe_get(v, "sip_mean") for v in vals], frame_counts),
                "joint_pos": _weighted_nanmean([safe_get(v, "joint_pos_mean") for v in vals], frame_counts),
                "jitter": _weighted_nanmean([safe_get(v, "jitter_mean") for v in vals], frame_counts),
                "abs_jitter": _weighted_nanmean([safe_get(v, "abs_jitter_mean") for v in vals], frame_counts) if evaluate_tran else None,
                "drift": _weighted_nanmean([safe_get(v, "drift_mean") for v in vals], frame_counts) if evaluate_tran else None,
                "foot_pen": _weighted_nanmean([safe_get(v, "foot_pen_mean") for v in vals], frame_counts),
                "foot_sliding": _weighted_nanmean([safe_get(v, "foot_sliding_mean") for v in vals], frame_counts),
                "mpjve": _weighted_nanmean([safe_get(v, "mpjve_mean") for v in vals], frame_counts),
                "trans_2m": _weighted_nanmean([safe_get(v, "trans_2m_mean") for v in vals], tran_counts) if evaluate_tran else None,
                "trans_5m": _weighted_nanmean([safe_get(v, "trans_5m_mean") for v in vals], tran_counts) if evaluate_tran else None,
            }
        else:
            overall_metrics_dataset = {
                "angle": None,
                "sip": None,
                "joint_pos": None,
                "jitter": None,
                "abs_jitter": None,
                "drift": None,
                "foot_pen": None,
                "foot_sliding": None,
                "mpjve": None,
                "trans_2m": None,
                "trans_5m": None,
            }
        overall_results[data_name] = overall_metrics_dataset

    # Special case: GIP merge
    gip1, gip2 = overall_results.get("gip_person1"), overall_results.get("gip_person2")
    if gip1 and gip2:
        merged_gip = {}
        for k in gip1.keys():
            v1, v2 = gip1[k], gip2[k]
            if v1 is None or v2 is None:
                merged_gip[k] = None
            else:
                merged_gip[k] = (v1 + v2) / 2       # simple average
        overall_results["gip"] = merged_gip

    # Save the merged dict with overall metrics added for all datasets
    if "overall" not in merged or not isinstance(merged["overall"], dict):
        merged["overall"] = {}
    merged["overall"].update(overall_results)
    try:
        cleaned = _replace_nan_with_none(merged)
        with open(eval_json_path, 'w') as f:
            json.dump(cleaned, f, indent=2, allow_nan=False)
        print(f"Overall metrics for all datasets saved to evaluation.json.")
    except Exception as e:
        print(f"Error saving overall evaluation results: {e}")
        raise
    return overall_results

if __name__ == '__main__':
    """
    Start full evaluation of all datasets found in the provided path.

    Example: Evaluate all datasets contained in /submissions/17 with format datasetname.pt
        python evaluate.py eval --path /submissions/17

    Example: Run PIP prediction on TotalCapture dataset
        python evaluate.py predict --dataset totalcapture
    """
    import argparse
    import json
    print("Starting evaluation script...")

    parser = argparse.ArgumentParser(description="Run evaluation or PIP training")
    parser.add_argument("mode", choices=["eval", "predict", "overall"], help="Run mode: 'eval' or 'predict' or 'overall'")

    # Shared arguments
    parser.add_argument("--path", type=str, help="Path to submission directory (for eval)")
    parser.add_argument("--dataset", type=str, help="Dataset name (for train)")
    parser.add_argument("--old-eval", action="store_true", help="Use expanded ignored joints set during pose evaluation")

    args = parser.parse_args()
    
    if args.mode == "predict":
        dataset = args.dataset or "totalcapture"  # default
        print(f"Training mode selected. Dataset: {dataset}")
        run_pip(dataset)

    elif args.mode == "eval":
        if not args.path:
            raise ValueError("--path is required in eval mode")
        start_evaluation(args.path, expanded_ignored_joints=args.old_eval if args.old_eval else False)
    elif args.mode == "overall":
        if not args.path:
            raise ValueError("--path is required in overall mode")
        _ = compute_overall_metrics_from_json(args.path, evaluate_tran=True)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")
    
