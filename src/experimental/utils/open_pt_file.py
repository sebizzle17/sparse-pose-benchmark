import torch
import sys
from pprint import pprint

def preview_tensor(t: torch.Tensor, n: int = 5):
    """Return a preview string for the first n elements of a tensor."""
    flat = t.flatten()
    values = flat[:n].tolist()
    return f"Tensor(shape={tuple(t.shape)}, dtype={t.dtype}, first {n} values={values})"

def open_pt(path: str, view: bool = False):
    """Load and inspect a .pt file with sample values"""
    data = torch.load(path, map_location="cpu")

    print(f"Type: {type(data)}")
    if isinstance(data, dict):
        print("Keys:", list(data.keys()))
        for k, v in data.items():
            if torch.is_tensor(v) and view:
                print(f"{k}: {preview_tensor(v)}")
            elif isinstance(v, (list, tuple)):
                print(f"{k}: list/tuple, length {len(v)}")
                if len(v) > 0:
                    first = v[0]
                    if torch.is_tensor(first):
                        if view: print(f"  first element: {preview_tensor(first)}")
                    else:
                        if view: print(f"  first element type: {type(first)} -> {first}")
            else:
                print(f"{k}: {type(v)} -> {v}")
    elif isinstance(data, (list, tuple)):
        print("List/Tuple, length", len(data))
        if view:
            for i, v in enumerate(data[:5]):  # show only first 5
                if torch.is_tensor(v):
                    print(f"[{i}]: {preview_tensor(v)}")
                else:
                    if view: print(f"[{i}]: {type(v)} -> {v}")
    else:
        pprint(data)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python open_pt_file.py <file.pt>")
        sys.exit(1)
    open_pt(sys.argv[1], view=False)