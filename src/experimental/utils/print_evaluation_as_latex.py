import os
import json
import pandas as pd


def print_overall_latex(csv_path, precision=2):
    """
    Prints LaTeX-ready rows grouped by dataset:

    dataset: <dataset_name>
    <method> & angle & sip & joint_pos & jitter & abs_jitter & drift \\
    """

    method = os.path.basename(os.path.dirname(os.path.abspath(csv_path)))

    # --- Load data ---
    if csv_path.endswith(".json"):
        with open(csv_path, "r") as f:
            data = json.load(f)
    else:
        try:
            df = pd.read_csv(csv_path)
            if "overall" in df.columns:
                data = json.loads(df["overall"].iloc[0])
            else:
                raise ValueError
        except Exception:
            with open(csv_path, "r") as f:
                data = json.load(f)

    overall = data["overall"]

    keys = ["angle", "sip", "joint_pos", "jitter", "abs_jitter", "drift"]
    ext_keys = keys + ["foot_pen", "foot_sliding"]
    ext_ext_keys = ext_keys + ["mpjve", "trans_2m", "trans_5m"]

    def fmt(x):
        return f"{x:.{precision}f}"

    # --- Print grouped output ---
    for dataset, values in overall.items():
        print(f"\nDataset: {dataset}")
        row = [method] + [fmt(values[k]) for k in keys]
        print(" & ".join(row))

        ext_row = [method] + [fmt(values[k]) for k in ext_keys]
        print(" & ".join(ext_row))

        ext_ext_row = [method] + [fmt(values[k]) for k in ext_ext_keys]
        print(" & ".join(ext_ext_row))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Print overall evaluation metrics as LaTeX rows."
    )
    parser.add_argument(
        "path",
        type=str,
        help="Path to the CSV or JSON file containing evaluation metrics."
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=2,
        help="Number of decimal places for formatting."
    )

    args = parser.parse_args()
    print_overall_latex(args.path, args.precision)