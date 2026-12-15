import json
from pathlib import Path

import torch


class Mplug:
    device = "cuda"

    def __init__(self, model_path, vision_path=None):
        from transformers import AutoTokenizer, CLIPImageProcessor
        from mplug_owl2.model.modeling_mplug_owl2 import MPLUGOwl2LlamaForCausalLM
        from mplug_owl2.model.configuration_mplug_owl2 import MPLUGOwl2Config

        self.tok = AutoTokenizer.from_pretrained(
            model_path, use_fast=False, local_files_only=True
        )
        self.processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)
        config = MPLUGOwl2Config.from_pretrained(model_path, local_files_only=True)
        self.model, info = MPLUGOwl2LlamaForCausalLM.from_pretrained(
            model_path,
            config=config,
            torch_dtype=torch.float16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
            output_loading_info=True,
        )
        buffers = dict(self.model.named_buffers())
        for key in info["missing_keys"]:
            if (
                not key.endswith(("q_pos_embed", "k_pos_embed"))
                or key not in buffers
                or buffers[key].is_meta
            ):
                raise ValueError(f"Missing model tensor: {key}")
        self._freeze()

    def _freeze(self):
        self.model.eval().requires_grad_(False)
        self.config = self.model.config
        self.hidden_size = self.config.hidden_size
        self.eos = [self.tok.eos_token_id]

    def start(self, history, question, pixels):
        ids = self.ids(self.render(history, question, pixels is not None)).unsqueeze(0).cuda()
        return {
            "ids": ids,
            "kwargs": {
                "attention_mask": torch.ones_like(ids),
                "images": pixels,
                "use_cache": True,
            },
        }

    def step(self, state):
        inputs = self.model.prepare_inputs_for_generation(state["ids"], **state["kwargs"])
        out = self.model(**inputs, output_hidden_states=True, return_dict=True)
        state["kwargs"] = self.model._update_model_kwargs_for_generation(
            out, state["kwargs"], is_encoder_decoder=False
        )
        return out.logits[:, -1], out.hidden_states[-1][:, -1]

    def render(self, history, question, image=True):
        from mplug_owl2.conversation import conv_templates
        from mplug_owl2.constants import DEFAULT_IMAGE_TOKEN

        conv = conv_templates["mplug_owl2"].copy()
        for i, msg in enumerate(history + [{"role": "user", "content": question}]):
            text = msg["content"]
            if i == 0 and image:
                text = DEFAULT_IMAGE_TOKEN + text
            assert msg["role"] in ("user", "agent", "assistant")
            conv.append_message(conv.roles[0 if msg["role"] == "user" else 1], text)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    def ids(self, text):
        from mplug_owl2.mm_utils import tokenizer_image_token

        return tokenizer_image_token(text, self.tok, return_tensors="pt")

    def pixels(self, path):
        from PIL import Image
        from mplug_owl2.mm_utils import process_images

        with Image.open(path) as source:
            image = source.convert("RGB")
        size = max(image.size)
        image = image.resize((size, size))
        return process_images([image], self.processor).to(device="cuda", dtype=torch.float16)

    def target(self, history, question, target, image):
        prefix = self.render(history, question, image=image)
        a = self.ids(prefix)
        b = self.ids(prefix + " " + target)
        common = 0
        for x, y in zip(a.tolist(), b.tolist()):
            if x != y:
                break
            common += 1
        assert len(a) - common <= 2
        b = torch.cat([b, torch.tensor([self.tok.eos_token_id])])
        labels = b.clone()
        labels[:common] = -100
        assert common > 0
        return {"ids": b.tolist(), "labels": labels.tolist()}

    def teacher(self, branch, pixels):
        ids = torch.tensor(branch["ids"], device="cuda").unsqueeze(0)
        labels = torch.tensor(branch["labels"], device="cuda").unsqueeze(0)
        mask = torch.ones_like(ids)
        with torch.inference_mode():
            inp, modality, attn, _, embeds, expanded = (
                self.model.prepare_inputs_labels_for_multimodal(ids, mask, None, labels, pixels)
            )
            out = self.model.model(
                input_ids=inp,
                modality_indicators=modality,
                attention_mask=attn,
                inputs_embeds=embeds,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            positions = torch.where(expanded[0] != -100)[0]
            gold = expanded[0, positions]
            assert positions.min() > 0
            assert torch.equal(gold, labels[0, labels[0] != -100])
            hidden = out.hidden_states[-1][0, positions - 1].float()
            logp = (
                self.model.lm_head(out.last_hidden_state[:, positions - 1])[0]
                .float()
                .log_softmax(-1)
            )
        assert torch.isfinite(hidden).all() and torch.isfinite(logp).all()
        return logp, hidden, gold


class Llava(Mplug):
    def __init__(self, model_path, vision_path=None):
        from transformers import AutoTokenizer
        from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
        from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
        import llava.model.llava_arch as arch

        self.tok = AutoTokenizer.from_pretrained(
            model_path, use_fast=False, local_files_only=True
        )
        cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
        if cfg["model_type"] == "share4v":
            cfg.update(model_type="llava", architectures=["LlavaLlamaForCausalLM"])
        config = LlavaConfig.from_dict(cfg)
        builder = arch.build_vision_tower
        try:
            if vision_path:
                arch.build_vision_tower = lambda c, **kw: CLIPVisionTower(
                    str(vision_path), args=c, **kw
                )
            self.model = LlavaLlamaForCausalLM.from_pretrained(
                model_path,
                config=config,
                torch_dtype=torch.float16,
                device_map={"": 0},
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
        finally:
            arch.build_vision_tower = builder
        vt = self.model.get_vision_tower()
        if not vt.is_loaded:
            vt.load_model()
        vt.to(device="cuda", dtype=torch.float16)
        self.processor = vt.image_processor
        self._freeze()

    def render(self, history, question, image=True):
        from llava.conversation import conv_templates
        from llava.constants import DEFAULT_IMAGE_TOKEN

        conv = conv_templates["vicuna_v1"].copy()
        for i, msg in enumerate(history + [{"role": "user", "content": question}]):
            text = msg["content"]
            if i == 0 and image:
                text = DEFAULT_IMAGE_TOKEN + "\n" + text
            assert msg["role"] in ("user", "agent", "assistant")
            conv.append_message(conv.roles[0 if msg["role"] == "user" else 1], text)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    def ids(self, text):
        from llava.mm_utils import tokenizer_image_token
        from llava.constants import IMAGE_TOKEN_INDEX

        return tokenizer_image_token(text, self.tok, IMAGE_TOKEN_INDEX, return_tensors="pt")

    def pixels(self, path):
        from PIL import Image
        from llava.mm_utils import process_images

        with Image.open(path) as src:
            image = src.convert("RGB")
        return process_images([image], self.processor, self.config).half().cuda()

    def teacher(self, branch, pixels):
        ids = torch.tensor(branch["ids"], device="cuda").unsqueeze(0)
        labels = torch.tensor(branch["labels"], device="cuda").unsqueeze(0)
        mask = torch.ones_like(ids, dtype=torch.bool)
        with torch.inference_mode():
            if pixels is not None:
                inp, pos, attn, _, embeds, expanded = (
                    self.model.prepare_inputs_labels_for_multimodal(
                        ids, None, mask, None, labels, pixels
                    )
                )
                output = self.model(
                    input_ids=inp,
                    position_ids=pos,
                    attention_mask=attn,
                    inputs_embeds=embeds,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
            else:
                expanded = labels
                output = self.model(
                    input_ids=ids,
                    attention_mask=mask,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
            positions = torch.where(expanded[0] != -100)[0]
            gold = expanded[0, positions]
            assert positions.min() > 0 and torch.equal(gold, labels[0, labels[0] != -100])
            lp = output.logits[0, positions - 1].float().log_softmax(-1)
            hidden = output.hidden_states[-1][0, positions - 1].float()
        assert torch.isfinite(lp).all() and torch.isfinite(hidden).all()
        return lp, hidden, gold
