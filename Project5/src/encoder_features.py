"""阶段 11 冻结特征缓存。局部序列打包为行向量，训练时还原。"""
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import (BertModel, RobertaModel, ResNetModel, ViTModel, BertTokenizerFast,
                          RobertaTokenizerFast, ConvNextImageProcessor, ViTImageProcessor)
from src.attention import pool
from src.features import (CACHE, cache_key, digest_bytes, input_identity, load_encoder,
                          tensor_hash, checked_tensor, read_cache)
from src.preprocessing import clean_text


def encoder(name, spec, folder, device):
    if name in ("tokens", "patches"):
        return load_encoder("text" if name == "tokens" else "image", spec, folder, device)
    kind, proc = {"bert": (BertModel, BertTokenizerFast), "roberta": (RobertaModel, RobertaTokenizerFast),
                  "resnet": (ResNetModel, ConvNextImageProcessor), "vit": (ViTModel, ViTImageProcessor)}[name]
    if name in ("bert", "roberta"):
        processor = proc(tokenizer_file=str(folder / "tokenizer.json"))
    else:
        processor = proc.from_pretrained(folder, local_files_only=True)
    kwargs = {} if name == "resnet" else dict(add_pooling_layer=False, attn_implementation="eager")
    model, info = kind.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                       output_loading_info=True, **kwargs)
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(str(info["missing_keys"]))
    return processor, model.requires_grad_(False).eval().to(device)


@torch.no_grad()
def extract(name, spec, folder, samples, split, device, limit, view, batch=32):
    text = name in ("tokens", "bert", "roberta")
    mode = "text" if text else "image"
    width = {"tokens": limit*769, "patches": 49*768, "resnet": 2048}.get(name, 768)
    source = digest_bytes(Path(__file__).with_name(p).read_bytes() for p in
                          ("encoder_features.py", "attention.py", "preprocessing.py"))
    key = cache_key(mode, [name, spec, limit, view, source], input_identity(samples, mode),
                    split, batch, device)
    path = CACHE / f"local-{key}.pt"
    ids = [s.guid for s in samples]
    if path.exists():
        x, params = read_cache(path, key, ids, width)
        return x, json.loads(path.with_suffix(".json").read_text())
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    proc, model = encoder(name, spec, folder, device)
    x = torch.empty(len(ids), width)
    for start in range(0, len(ids), batch):
        rows = samples[start:start+batch]
        if text:
            local = name == "tokens"
            inputs = proc([clean_text(s.read_text()[0], view) for s in rows],
                          padding="max_length" if local else True, truncation=True,
                          max_length=limit if local else 128, return_tensors="pt").to(device)
            h = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"]
            z = torch.cat((mask, h.flatten(1)), 1) if local else pool(h, mask)
        else:
            images = [s.read_image() for s in rows]
            try:
                inputs = proc(images=images, return_tensors="pt").to(device)
            finally:
                for im in images:
                    im.close()
            h = model(**inputs).last_hidden_state
            if name == "resnet":
                z = h.mean((2, 3))
            elif name == "vit":
                z = h[:, 0]
            else:
                z = h[:, 1:].flatten(1)
        x[start:start+len(rows)] = z.cpu()
    checked_tensor(x, len(ids), width)
    cost = dict(params=sum(p.numel() for p in model.parameters()), seconds=round(perf_counter()-started, 3),
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None,
                shape=list(x.shape), cache_key=key)
    if not text:
        cost.update(mean=proc.image_mean, std=proc.image_std)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.with_suffix(".json").write_text(json.dumps(cost))
    tmp = path.with_suffix(".tmp")
    torch.save(dict(features=x, ids=ids, key=key, sha256=tensor_hash(x), encoder_params=cost["params"]), tmp)
    tmp.replace(path)
    return x, cost
