import argparse
import torch

def count_nans(tensor):
    return torch.isnan(tensor).sum().item()

def main():
    parser = argparse.ArgumentParser(description="Count NaN values in a .pt file.")
    parser.add_argument('--path', type=str, required=True, help="Path to the .pt file")
    parser.add_argument('--key', type=str, default=None, help="Specific key to count NaNs for")
    args = parser.parse_args()

    data = torch.load(args.path, map_location="cpu")

    keys_to_check = [args.key] if args.key is not None else data.keys()

    for key in keys_to_check:
        value = data[key]
        if isinstance(value, list):
            total_nans = sum(count_nans(t) for t in value)
        else:
            total_nans = count_nans(value)
        print(f"{key}: {total_nans}")

if __name__ == "__main__":
    main()
