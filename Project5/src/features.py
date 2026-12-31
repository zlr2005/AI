"""阶段 04 冻结编码器。缓存键不含情感标签，特征顺序与传入的 guid 严格对应。"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import BertweetTokenizer, CLIPImageProcessor, CLIPVisionModelWithProjection, RobertaModel

from src.data import PROJECT, Sample


CACHE = PROJECT / "outputs" / "features"


def digest_bytes(items) -> str:
    h = sha256()
    for item in items:
        h.update(len(item).to_bytes(8, "big"))
        h.update(item)
    return h.hexdigest()


def input_identity(samples: list[Sample], mode: str) -> str:
    """只哈希当前分支使用的字节；内容、顺序或编号改变均会失效。"""
    def read(s):
        path = s.text_path if mode == "text" else s.image_path
        return s.guid.encode("ascii") + b":" + sha256(path.read_bytes()).digest()

    with ThreadPoolExecutor(max_workers=4) as pool:
        return digest_bytes(pool.map(read, samples))


def cache_key(mode, spec, input_hash, split_hash, batch_size, device):
    # 当前 T0/I0 不做随机增强；未来新增视图需在 spec 中提供视图参数和种子。
    meta = {
        "mode": mode, "encoder": spec, "inputs": input_hash, "split": split_hash,
        "batch": batch_size, "device": str(device), "precision": "float32",
        "source": digest_bytes(p.read_bytes() for p in (Path(__file__), PROJECT / "src/data.py")),
        "packages": {p: version(p) for p in ("torch", "transformers", "Pillow", "emoji")},
    }
    return sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()


def checked_tensor(features, n, dim):
    if (not isinstance(features, torch.Tensor) or features.dtype != torch.float32
            or features.shape != (n, dim) or not torch.isfinite(features).all()):
        raise ValueError("特征维度、类型或数值非法")
    return features


def tensor_hash(features):
    return sha256(features.contiguous().numpy().tobytes()).hexdigest()


def read_cache(path, key, ids, dim):
    cached = torch.load(path, map_location="cpu", weights_only=True)
    if cached["key"] != key or cached["ids"] != ids:
        raise ValueError("缓存版本或 guid 顺序不匹配")
    features = checked_tensor(cached["features"], len(ids), dim)
    if tensor_hash(features) != cached["sha256"]:
        raise ValueError("特征校验失败")
    return features, cached["encoder_params"]


def load_encoder(mode, spec, folder, device):
    args = dict(local_files_only=True, weights_only=True, output_loading_info=True,
                attn_implementation="eager")
    if mode == "text":
        processor = BertweetTokenizer(vocab_file=str(folder / "vocab.txt"),
                                      merges_file=str(folder / "bpe.codes"),
                                      normalization=spec["normalization"])
        model, info = RobertaModel.from_pretrained(folder, add_pooling_layer=False, **args)
    else:
        processor = CLIPImageProcessor.from_pretrained(folder, local_files_only=True)
        model, info = CLIPVisionModelWithProjection.from_pretrained(folder, **args)
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise RuntimeError(f"{mode} 编码器权重加载不完整：{info['missing_keys']}")
    return processor, model.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def encode_batch(mode, processor, model, batch, spec, device):
    if mode == "text":
        texts = [s.read_text()[0] for s in batch]
        inputs = processor(texts, padding=True, truncation=True, max_length=spec["max_length"],
                           return_tensors="pt").to(device)
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
    images = [s.read_image() for s in batch]
    try:
        inputs = processor(images=images, return_tensors="pt").to(device)
        return model(**inputs).image_embeds
    finally:
        for image in images:
            image.close()


def features_for(samples, mode, spec, folder, split_hash, batch_size, device, *, cache=True):
    if mode not in ("text", "image") or spec["view"] != {"text": "T0", "image": "I0"}[mode]:
        raise ValueError("当前只实现 T0 与 I0")
    started = perf_counter()
    ids = [s.guid for s in samples]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("特征编号为空或重复")
    key = cache_key(mode, spec, input_identity(samples, mode), split_hash, batch_size, device)
    path = CACHE / f"{mode}-{key}.pt"
    hit = cache and path.is_file()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if hit:
        features, params = read_cache(path, key, ids, spec["dim"])
    else:
        processor, model = load_encoder(mode, spec, folder, device)
        params = sum(p.numel() for p in model.parameters())
        chunks = []
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start+batch_size]
            chunks.append(encode_batch(mode, processor, model, batch, spec, device).cpu())
            if start % (batch_size * 20) == 0:
                print(f"{mode}: {start + len(batch)}/{len(samples)}", flush=True)
        features = checked_tensor(torch.cat(chunks), len(ids), spec["dim"])
        del processor, model, chunks
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            torch.save({"features": features, "ids": ids, "key": key,
                        "sha256": tensor_hash(features), "encoder_params": params}, tmp)
            tmp.replace(path)
    stats = {"cache_hit": hit, "cache_key": key, "encoder_params": params,
             "feature_shape": list(features.shape), "seconds": round(perf_counter() - started, 3),
             "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
             if device.type == "cuda" else None}
    return features, stats
