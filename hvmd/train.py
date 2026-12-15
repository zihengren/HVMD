import argparse
import torch

from .core import fit


def main():
    parser = argparse.ArgumentParser(
        description="Fit an HVMD gate from a teacher-forced cache."
    )
    parser.add_argument("cache")
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = torch.load(args.cache, map_location="cpu", weights_only=True)
    gate, trace = fit(data)
    torch.save(gate.state_dict(), args.output)
    print(f"Pre-update NLL at steps 1 and {len(trace)}: {trace[0]:.6f}, {trace[-1]:.6f}")


if __name__ == "__main__":
    main()
