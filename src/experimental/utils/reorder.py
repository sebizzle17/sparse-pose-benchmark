import torch
import argparse
import os
from collections import defaultdict

def get_frame_counts_input(data):
    # input: dict[int -> dict]
    return [v["pose"].shape[0] for v in data.values()]

def get_frame_counts_gt(data):
    # ground truth: dict with list under "pose"
    return [p.shape[0] for p in data["pose"]]

def match_sequences(frames_input, frames_gt, tolerance=5):
    matches = {}
    used_gt = set()

    for i, t_in in enumerate(frames_input):
        best = None
        best_diff = float("inf")
        for j, t_gt in enumerate(frames_gt):
            diff = abs(t_in - t_gt)
            if diff < best_diff and diff <= tolerance and j not in used_gt:
                best, best_diff = j, diff
        if best is not None:
            matches[i] = best
            used_gt.add(best)
        else:
            print(f"[WARN] Could not match input seq {i} (len={t_in})")
    return matches

def reorder_input(input_data, matches):
    reordered = {}
    # Sort by GT order to align with ground truth
    sorted_pairs = sorted(matches.items(), key=lambda x: x[1])
    for new_idx, (old_idx, _) in enumerate(sorted_pairs):
        reordered[new_idx] = input_data[old_idx]
    return reordered

def main():
    parser = argparse.ArgumentParser(description="Reorder input sequences to match GT frame counts.")
    parser.add_argument("--input", required=True, help="Path to model input file (.pt)")
    parser.add_argument("--gt", required=True, help="Path to ground truth file (.pt)")
    parser.add_argument("--output", default=None, help="Path to save reordered input (.pt)")
    parser.add_argument("--tol", type=int, default=5, help="Tolerance for frame count mismatch")
    args = parser.parse_args()

    input_data = torch.load(args.input, map_location="cpu")
    gt_data = torch.load(args.gt, map_location="cpu")

    frames_input = get_frame_counts_input(input_data)
    frames_gt = get_frame_counts_gt(gt_data)

    # Check uniqueness
    if len(frames_input) != len(set(frames_input)):
        print("[WARN] Non-unique frame counts in input")
        duplicates = defaultdict(list)
        for idx, count in enumerate(frames_input):
            duplicates[count].append(idx)
        for count, indices in duplicates.items():
            if len(indices) > 1:
                print(f"  Frame count {count} occurs in input sequences: {indices}")
    if len(frames_gt) != len(set(frames_gt)):
        print("[WARN] Non-unique frame counts in ground truth")
        duplicates = defaultdict(list)
        for idx, count in enumerate(frames_gt):
            duplicates[count].append(idx)
        for count, indices in duplicates.items():
            if len(indices) > 1:
                print(f"  Frame count {count} occurs in GT sequences: {indices}")

    matches = match_sequences(frames_input, frames_gt, args.tol)

    print("Matched pairs (input → gt):")
    print(f"{'InputIdx':>8} {'InputFrames':>12} {'GTIdx':>6} {'GTFrames':>8} {'Delta':>6}")
    for k in range(len(frames_input)):
        v = matches.get(k, None)
        input_frames = frames_input[k]
        if v is not None:
            gt_frames = frames_gt[v]
            delta = abs(input_frames - gt_frames)
            print(f"{k:8d} {input_frames:12d} {v:6d} {gt_frames:8d} {delta:6d}")
        else:
            print(f"{k:8d} {input_frames:12d} {'-':>6} {'-':>8} {'-':>6}")

    reordered = reorder_input(input_data, matches)

    out_path = args.output or args.input.replace(".pt", "_reordered.pt")
    torch.save(reordered, out_path)
    print(f"✅ Saved reordered file to {out_path}")

if __name__ == "__main__":
    main()


# python reorder.py \
#   --input ../data/predictions.pt \
#   --gt ../data/groundtruth.pt \
#   --output ../data/predictions_reordered.pt \
#   --tol 5