# Mitigating Hallucinations in Multi-Turn Visual Question Answering via History–Vision Mixture Decoding

This repository contains the HVMD source code, three trained gate checkpoints, and examples for running inference and training the gate.

---

## Installation

```bash
conda create -n hvmd python=3.10 -y
conda activate hvmd
pip install -r requirements.txt
```

---

## Model and Input Preparation

For LLaVA-1.5-7B, install the [LLaVA implementation used by MMHalSnowball/RVD](https://github.com/whongzhong/MMHalSnowball/tree/main/residual_visual_decoding/LLaVA) and add its directory to `PYTHONPATH`. Use your own model weights and image. See [examples/dialogue.json](examples/dialogue.json) for the dialogue format.

---

## Inference

```bash
python -m hvmd.cli --backbone llava --model models/llava-v1.5-7b \
  --vision models/clip-vit-large-patch14-336 --image cup.jpg \
  --dialogue examples/dialogue.json --max-new-tokens 16
```

For gate training, see [examples/train.json](examples/train.json).
