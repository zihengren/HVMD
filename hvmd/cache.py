import json
from pathlib import Path

import torch

from .core import features, projection


@torch.inference_mode()
def extract(runtime, rows, image_root):
    project = projection(runtime.hidden_size).to(runtime.device)
    chunks = []
    for row in rows:
        pixels = runtime.pixels(Path(image_root) / row["image"])
        for pair in row["pairs"]:

            def teacher(history, image):
                target = runtime.target(history, pair["question"], pair["target"], image)
                return runtime.teacher(target, pixels if image else None)

            lv, hv, gv = teacher([], True)
            lb, hb, gb = teacher([], False)
            if not torch.equal(gv, gb):
                raise ValueError("Target differs between V and B")
            for history in pair["histories"]:
                lh, hh, gold = teacher(history, True)
                if not torch.equal(gold, gv):
                    raise ValueError("Target differs between H and V")
                idx = gold[:, None]
                chunks.append(
                    (
                        features(lh, lv, lb, hh, hv, hb, project).cpu(),
                        lh.gather(1, idx).squeeze(1).cpu(),
                        lv.gather(1, idx).squeeze(1).cpu(),
                    )
                )
    if not chunks:
        raise ValueError("No training views")
    cache = {
        k: torch.cat(x) for k, x in zip(("features", "logpH_gold", "logpV_gold"), zip(*chunks))
    }
    cache["weights"] = torch.cat(
        [torch.full((len(x),), 1 / (len(chunks) * len(x))) for x, _, _ in chunks]
    )
    return cache


def main():
    from .cli import model_parser, load_runtime

    parser = model_parser("Build an HVMD training cache.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = json.loads(Path(args.data).read_text(encoding="utf-8"))
    runtime = load_runtime(args)
    cache = extract(runtime, rows, args.images)
    torch.save(cache, args.output)
    print(f"Saved {len(cache['weights'])} positions")


if __name__ == "__main__":
    main()
