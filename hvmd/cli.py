import argparse
import json
from pathlib import Path

import torch
from .core import HVMD
from .decode import generate


def model_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--backbone", choices=["llava", "share", "mplug"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--vision")
    return parser


def load_runtime(args):
    from .backbones import Llava, Mplug

    if not torch.cuda.is_available():
        raise RuntimeError("The original backbone adapters require CUDA.")
    if args.backbone == "mplug":
        return Mplug(args.model)
    return Llava(args.model, args.vision)


def main():
    parser = model_parser("Decode one image and dialogue with HVMD.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--dialogue", required=True)
    parser.add_argument("--gate")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--seed", type=int, default=20261016)
    args = parser.parse_args()
    row = json.loads(Path(args.dialogue).read_text(encoding="utf-8"))
    rt = load_runtime(args)
    decoder = HVMD.load(args.gate or f"checkpoints/{args.backbone}.pt", rt.hidden_size).cuda()
    pixels = rt.pixels(args.image)
    torch.manual_seed(args.seed)
    tokens, weights = generate(
        rt,
        decoder,
        pixels,
        row["history"],
        row["question"],
        max_new_tokens=args.max_new_tokens,
        sample=args.sample,
        options=row.get("options"),
    )
    print(
        json.dumps(
            {
                "answer": rt.tok.decode(tokens, skip_special_tokens=True).strip(),
                "tokens": tokens,
                "visual_weights": weights,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
