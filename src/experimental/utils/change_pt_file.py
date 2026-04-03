import os
import torch

def correct_pip_keys(path: str) -> None:
    """Load the PIP result, change the dict from
    acc, ori, pose, tran, betas, gender
    to
    pose, tran, betas, gender"""
    data = torch.load(path)
    corrected = {
        "pose": data["pose"],
        "tran": data["tran"],
        "betas": data["betas"],
        "gender": data["gender"]
    }
    torch.save(corrected, path)
    print(f"Corrected and saved {path}")
    return

def correct_custom(path: str) -> None:
    """Go through keys"""
    data = torch.load(path)
    corrected = {}
    for k, v in data.items():
        try:
            int_k = int(k)
            subdict = v
            filtered = {
                "pose": subdict["pose"],
                "tran": subdict["tran"],
                "betas": subdict["betas"],
                "gender": subdict["gender"]
            }
            corrected[int_k] = filtered
        except Exception as e:
            print(f"Skipping key {k}: {e}")
            continue

    print(f"Corrected {len(corrected)} sequences.")
    torch.save(corrected, "corrected.pt")

def correct_pip_output(path: str) -> None:
    """Goes through 0, 1, ..., N-1 and corrects each dictionary to only keep ['pose', 'tran', 'betas', 'gender']"""
    data = torch.load(path)
    # Only keep numeric top-level keys
    corrected = {}
    for k, v in data.items():
        try:
            int_k = int(k)
            # Only process numeric keys
            subdict = v
            # Only keep specified keys
            filtered = {
                "pose": subdict["pose"],
                "tran": subdict["tran"],
                "betas": subdict["betas"],
                "gender": subdict["gender"]
            }

            corrected[int_k] = filtered
            print(f"Copied {corrected[int_k]} for key {int_k}")
        except (ValueError, TypeError):
            continue  # skip non-numeric keys
    torch.save(corrected, "corrected.pt")
    print(f"Corrected pip output and saved corrected.pt")

def shorten_output(path: str) -> None:
    """Make a short version of the first 5 sequences"""
    data = torch.load(path)
    shortened = {
        "acc": data["acc"][:5],
        "ori": data["ori"][:5],
        "betas": data["betas"][:5],
        "gender": data["gender"][:5]
    }
    torch.save(shortened, os.path.splitext(path)[0] + "_short.pt")
    print(f"Shortened and saved {path}")
import os
import torch


import os
import torch


def correct_uip_output(path: str, gt_pt_path: str) -> None:
    """
    Reads per-sequence UIP outputs from `path` (files like i.pt),
    loads gender and betas from `gt_pt_path`,
    and saves a single merged dict as `corrected_uip_output.pt`.

    Assumptions:
    - Each file in `path` is named `<i>.pt`
    - Each `<i>.pt` contains (pose_p, tran_p)
    - `gt_pt_path` contains keys 'gender' and 'betas'
      which are either lists (indexed by i) or single tensors
    """
    assert gt_pt_path is not None, "gt_pt_path must be provided"
    gt_data = torch.load(gt_pt_path)

    if "gender" not in gt_data or "betas" not in gt_data:
        raise KeyError(f"'gender' or 'betas' not found in {gt_pt_path}")

    genders = gt_data["gender"]
    betas_all = gt_data["betas"]
    pose = gt_data.get("pose", None)

    print(f"Loaded betas with type {type(betas_all)}")
    print(f"Loaded genders with type {type(genders)}")
    results = {}

    for i in range(len(pose)) if pose is not None else range(len(os.listdir(path))):
        try:
            file = f"{i}.pt"
            full_path = os.path.join(path, file)
            data = torch.load(full_path)
        except:
            print(f"Skipping missing or unreadable file for index {i}")
            continue

        if not isinstance(data, (list, tuple)) or len(data) < 2:
            raise ValueError(f"Unexpected format in {full_path}")

        pose_p, tran_p = data[0], data[1]

        print(f"[{i}] pose {pose_p.shape}, tran {tran_p.shape}")

        # --- gender ---
        gender_i = genders[i] if isinstance(genders, (list, tuple)) else genders
        if isinstance(gender_i, torch.Tensor):
            gender_i = gender_i.item() if gender_i.numel() == 1 else gender_i

        # --- betas ---
        betas_i = betas_all[i] if isinstance(betas_all, (list, tuple)) else betas_all
        if not isinstance(betas_i, torch.Tensor):
            betas_i = torch.tensor(betas_i)

        # Ensure correct shape (10,)
        betas_i = betas_i.view(-1)
        if betas_i.numel() != 10:
            raise ValueError(f"betas[{i}] has shape {betas_i.shape}, expected (10,)")

        results[i] = {
            "pose": pose_p,
            "tran": tran_p,
            "betas": betas_i,
            "gender": gender_i,
        }

    sorted_results = {k: results[k] for k in sorted(results.keys())}

    out_path = "corrected_uip_output.pt"
    torch.save(sorted_results, out_path)

    print(f"Corrected {len(sorted_results)} sequences")
    print(f"Saved to {out_path}")

# Keys: ['acc', 'ori', 'pose', 'tran', 'vuwb', 'gt_uwb', 'gt_uwb_all', 'gt_vert', 'gt_ori', 'gt_acc', 'beta', 'offset', 'joint']
def get_gip_gt(path: str) -> None:
    data = torch.load(path)
    # Process the data as needed
    pose, tran, gt_ori, gt_acc, beta = data["pose"], data["tran"], data["gt_ori"], data["gt_acc"], data["beta"]
    N = len(pose)
    results = {}
    results = {
        "pose": pose,
        "tran": tran,
        "beta": beta,
        "ori": gt_ori,
        "acc": gt_acc,
        "gender": ["male"] * N,
    }
    torch.save(results, "gip_gt_corrected.pt")
    print(f"saved to gip_gt_corrected.pt")

import torch


def correct_uip_gender(path: str) -> None:
    data = torch.load(path)

    assert "gender" in data, "No 'gender' key found"

    n = len(data["gender"])
    data["gender"] = ["neutral"] * n

    out_path = path.replace(".pt", "_neutral.pt")
    torch.save(data, out_path)

    print(f"Overwrote gender to 'neutral' for {n} entries")
    print(f"Saved to {out_path}")


# Keys: ['acc', 'ori', 'pose', 'tran', 'vuwb', 'gt_uwb', 'gt_uwb_all', 'gt_vert', 'gt_ori', 'gt_acc', 'beta', 'offset', 'joint']
def get_gip_example_prediction(path: str) -> None:
    data = torch.load(path)
    # Process the data as needed
    pose, tran, beta = data["pose"], data["tran"], data["beta"]
    N = len(pose)
    results = {}
    for i in range(N):
        results[i] = {
            "pose": pose[i],
            "tran": tran[i],
            "beta": beta[i].squeeze(),  # removes the [1,] dimension
            "gender": "male", # not given
        }
    torch.save(results, "gip_normal_corrected.pt")
    print(f"saved to gip_normal_corrected.pt")

if __name__ == "__main__":
    # Use commandline input to specify method and path
    import sys
    if len(sys.argv) < 2:
        print("Usage: python change_pt_file.py <method> <file1.pt> [<file2.pt> ...]")
        sys.exit(1)
    file1 = sys.argv[2]
    print(f"Running {sys.argv[1]} on {file1}")
    if sys.argv[1] == "correct_pip_output" or sys.argv[1] == "correct_pnp_output":
        correct_pip_output(file1)
    elif sys.argv[1] == "shorten_output":
        shorten_output(file1)
    elif sys.argv[1] == "correct_pip_keys":
        correct_pip_keys(file1)
    elif sys.argv[1] == "correct_uip_output":
        file2 = sys.argv[3] if len(sys.argv) > 3 else None
        correct_uip_output(file1, file2)
    elif sys.argv[1] == "correct_custom":
        correct_custom(file1)
    elif sys.argv[1] == "get_gip_gt":
        get_gip_gt(file1)
    elif sys.argv[1] == "get_gip_example_prediction":
        get_gip_example_prediction(file1)
    elif sys.argv[1] == "correct_uip_gender":
        correct_uip_gender(file1)
