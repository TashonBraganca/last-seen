"""Load the published encoders and verify inference weights before use."""

import importlib.util
import json
import sys
import types
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import reference_common as reference
from market import ROOT, REFERENCE


CLIP_BASE = REFERENCE / "weights/ViT-B-16.pt"
CLIP_REID = REFERENCE / "weights/MSMT17_clipreid_ViT-B-16_60.pth"
SIGLIP = ROOT / "weights/siglip2"
SOURCES = ROOT / "src"
WEIGHTS = ROOT / "weights"
MODEL_NAMES = ("clip_reid", "personvit_s", "solider_s", "transreid_ssl_s")
COLOUR_NAMES = ("clip_vit_b16", "siglip2_base")
HALF = torch.float16


@dataclass
class Encoder:
    forward: object
    input_size: tuple
    mean: tuple
    std: tuple
    batch: int
    load_info: dict
    mode: str = "bilinear"

    def preprocess(self, crop):
        x = F.interpolate(crop, size=self.input_size, mode=self.mode, align_corners=False)
        if self.mode == "bicubic":
            x = x.clamp(0, 1)
        mean = x.new_tensor(self.mean)[None, :, None, None]
        std = x.new_tensor(self.std)[None, :, None, None]
        return (x - mean) / std


def import_source(name, path, omit=None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    if omit:
        source = path.read_text()
        old, new = omit if isinstance(omit, tuple) else (omit, "")
        assert source.count(old) == 1
        exec(compile(source.replace(old, new), str(path), "exec"), module.__dict__)
    else:
        spec.loader.exec_module(module)
    return module


def load_checked(model, raw, weights, select_prefix="", allowed=()):
    state = {}
    ignored = []
    for key, tensor in raw.items():
        name = key.removeprefix("module.")
        if name.startswith(select_prefix):
            state[name[len(select_prefix):]] = tensor
        else:
            ignored.append(name)
    expected = set(model.state_dict())
    missing = sorted(expected - set(state))
    unexpected = sorted(set(state) - expected)
    mismatch = sorted(key for key in expected & set(state)
                      if model.state_dict()[key].shape != state[key].shape)
    unaccounted = [key for key in ignored + unexpected if not key.startswith(allowed)]
    info = {
        "weights": str(weights), "sha256": reference.sha256(weights),
        "matched": len(expected & set(state)) - len(mismatch),
        "missing": missing, "unexpected": unexpected + sorted(ignored),
        "shape_mismatch": mismatch,
    }
    print("[state dict]", json.dumps(info, sort_keys=True), flush=True)
    if missing or mismatch or unaccounted:
        raise RuntimeError(f"Incompatible state dictionary: missing={missing}, shapes={mismatch}, extra={unaccounted}")
    model.load_state_dict({key: state[key] for key in expected}, strict=True)
    return info


def load_reid(name):
    size = (256, 128)
    mean = std = (0.5, 0.5, 0.5)
    mode = "bilinear"
    if name == "clip_reid":
        model = reference.ReIDNet(CLIP_BASE)
        raw = torch.load(CLIP_REID, map_location="cpu", weights_only=True)
        info = load_checked(model, raw, CLIP_REID,
                            allowed=("classifier", "prompt_learner.", "text_encoder."))
        # Only the image branch is needed at run time, but verify the BN state too.
        model.eval().to("cuda", dtype=HALF)
        forward, batch = model, 64
    elif name == "personvit_s":
        sys.modules["torchaudio"] = None  # The system audio extension has a different torch ABI.
        from safetensors.torch import load_file

        package_name = "_bakeoff_personvit"
        package = types.ModuleType(package_name)
        package.__path__ = [str(SOURCES)]
        sys.modules[package_name] = package
        config_api = import_source(package_name + ".configuration_personvit_reid",
                                   SOURCES / "personvit_config_py.py")
        model_api = import_source(package_name + ".modeling_personvit_reid",
                                  SOURCES / "personvit_modeling_personvit_reid.py")
        config = config_api.PersonViTReIDConfig.from_dict(
            json.loads((SOURCES / "personvit_config.json").read_text())
        )
        model = model_api.PersonViTReIDModel(config)
        path = WEIGHTS / "personvit_small.safetensors"
        info = load_checked(model, load_file(str(path)), path)
        model.eval().to("cuda", dtype=HALF)
        # Use the exported Re-ID checkpoint's configured embedding and preprocessor.
        forward = lambda x: model(x, return_dict=True).embeddings
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        mode, batch = "bicubic", 64
    elif name == "solider_s":
        path = WEIGHTS / "solider_small.pth"
        source = SOURCES / "SOLIDER-REID/model/backbones/swin_transformer.py"
        # The unused mmcv import belongs to the author's training dependencies.
        api = import_source("_bakeoff_solider", source,
                            omit="from mmcv.runner import load_checkpoint as _load_checkpoint")
        size = (384, 128)
        model = api.swin_small_patch4_window7_224(img_size=size, semantic_weight=1.0)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        info = load_checked(model, raw, path, "base.", ("classifier.", "bottleneck."))
        model.eval()
        model.to("cuda", dtype=HALF)
        forward = lambda x: model(x, semantic_weight=x.new_tensor([1.0, 0.0]).expand(len(x), -1))[0]
        batch = 24
    elif name == "transreid_ssl_s":
        path = WEIGHTS / "transreid_ssl_small.pth"
        api = import_source("_bakeoff_transreid",
                            SOURCES / "TransReID-SSL/transreid_pytorch/model/backbones/vit_pytorch.py",
                            omit=("from torch._six import container_abcs",
                                  "from collections import abc as container_abcs"))
        model = api.vit_small_patch16_224_TransReID(img_size=size, stride_size=(16, 16),
                                                   stem_conv=True, gem_pool=False)
        raw = torch.load(path, map_location="cpu", weights_only=True)
        info = load_checked(model, raw, path, "base.", ("classifier.", "bottleneck."))
        model.eval().to("cuda", dtype=HALF)
        forward, batch = model, 64
    else:
        raise ValueError(name)
    return Encoder(forward, size, mean, std, batch, info, mode)


def load_colour(name, prompts):
    if name == "clip_vit_b16":
        sys.path.insert(0, str(SOURCES / "CLIP"))
        import clip

        original = torch.jit.load(str(CLIP_BASE), map_location="cpu").state_dict()
        state = dict(original)
        model = clip.model.build_model(state).eval()
        info = load_checked(model, original, CLIP_BASE,
                            allowed=("input_resolution", "context_length", "vocab_size"))
        model.to("cuda", dtype=HALF)
        with torch.inference_mode(), torch.autocast("cuda", dtype=HALF):
            text = F.normalize(model.encode_text(clip.tokenize(prompts).cuda()).float(), dim=1)
        scale = model.logit_scale.detach().float().exp()
        forward = lambda x: scale * (F.normalize(model.encode_image(x).float(), dim=1) @ text.T)
        mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        return Encoder(forward, (224, 224), mean, std, 48, info, "bicubic")
    if name == "siglip2_base":
        sys.modules["torchaudio"] = None
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, SiglipConfig, SiglipModel

        config = SiglipConfig.from_pretrained(SIGLIP, local_files_only=True)
        model = SiglipModel(config).eval()
        path = SIGLIP / "model.safetensors"
        info = load_checked(model, load_file(str(path)), path)
        tokenizer = AutoTokenizer.from_pretrained(SIGLIP, local_files_only=True, use_fast=True)
        tokens = tokenizer([p.lower() for p in prompts], padding="max_length", max_length=64,
                           truncation=True, return_tensors="pt")
        model.text_model.to("cuda", dtype=HALF)
        with torch.inference_mode(), torch.autocast("cuda", dtype=HALF):
            text = model.text_model(input_ids=tokens.input_ids.cuda()).pooler_output
            text = F.normalize(text.float(), dim=1)
        model.text_model.cpu()
        vision = model.vision_model.to("cuda", dtype=HALF)
        scale = model.logit_scale.detach().float().exp().cuda()
        bias = model.logit_bias.detach().float().cuda()
        forward = lambda x: scale * (F.normalize(vision(pixel_values=x).pooler_output.float(), dim=1) @ text.T) + bias
        return Encoder(forward, (224, 224), (0.5,) * 3, (0.5,) * 3, 32, info)
    raise ValueError(name)

