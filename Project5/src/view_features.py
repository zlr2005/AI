"""阶段 06 的额外冻结向量。原始 T0/I0 继续调用阶段 04 的 features_for。"""

from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import torch
from transformers import BertweetTokenizer

from src.features import (CACHE, cache_key, checked_tensor, digest_bytes, input_identity,
                          load_encoder, read_cache, tensor_hash)
from src.preprocessing import clean_text, image_views


def view_key(samples, mode, settings, config, split_hash, device):
    sources = (Path(__file__), Path(__file__).with_name("preprocessing.py"))
    spec = {"encoder": config[mode], "settings": settings,
            "implementation": digest_bytes(p.read_bytes() for p in sources)}
    return cache_key(mode, spec, input_identity(samples, mode), split_hash,
                     config["batch_size"], device)


def packed_cache(samples, key, width, compute, device):
    """各视图横向拼接，沿用顺序、维度、非有限值与内容摘要校验。"""
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ids = [s.guid for s in samples]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("视图编号必须非空且唯一")
    path = CACHE / f"views-{key}.pt"
    hit = path.is_file()
    if hit:
        matrix, params = read_cache(path, key, ids, width)
    else:
        matrix, params = compute()
        matrix = checked_tensor(matrix.contiguous(), len(ids), width)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"features": matrix, "ids": ids, "key": key, "sha256": tensor_hash(matrix),
                    "encoder_params": params}, tmp)
        tmp.replace(path)
    return matrix, {"cache_key": key, "cache_hit": hit, "encoder_params": params,
                    "feature_shape": list(matrix.shape), "seconds": round(perf_counter() - started, 3),
                    "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2)
                    if device.type == "cuda" else None}


def token_inputs(tokenizer, texts, limit):
    """保留起止标记。超长样本交给原分词器截断，统计截断前长度。"""
    ids = tokenizer(texts, truncation=False, return_attention_mask=False)["input_ids"]
    lengths = [len(row) for row in ids]
    for i, length in enumerate(lengths):
        if length > limit:
            ids[i] = tokenizer(texts[i], max_length=limit, truncation=True)["input_ids"]
    return ids, lengths


def text_features(samples, n_train, views, folder, config, split_hash, device):
    spec, batch_size = config["text"], config["batch_size"]
    tokenizer = BertweetTokenizer(vocab_file=str(folder / "vocab.txt"),
                                  merges_file=str(folder / "bpe.codes"),
                                  normalization=spec["normalization"])
    original = [s.read_text()[0] for s in samples]
    inputs, stats = {}, {}
    for name in views:
        texts = [clean_text(t, name) for t in original]
        ids, lengths = token_inputs(tokenizer, texts, spec["max_length"])
        inputs[name] = ids
        stats[name] = {}
        ref = {"T2a": "T1", "T2b": "T2a", "T3": "T2b"}.get(name,
              "T3" if name.startswith("T3-") else "T0")
        for part, indices in (("train", range(n_train)), ("dev", range(n_train, len(texts)))):
            empty = sum(not texts[i] for i in indices)
            stats[name][part] = {
                "n": len(indices), "empty": empty, "empty_rate": empty / len(indices),
                "mean_tokens_before_truncation": sum(lengths[i] for i in indices) / len(indices),
                "truncated": sum(lengths[i] > spec["max_length"] for i in indices),
                "reference": ref, "changed_ids": sum(ids[i] != inputs[ref][i] for i in indices),
            }
    extra = [v for v in views if v != "T0"]

    @torch.inference_mode()
    def compute():
        _, model = load_encoder("text", spec, folder, device)
        columns = []
        for name in extra:
            chunks = []
            for start in range(0, len(samples), batch_size):
                batch = inputs[name][start:start+batch_size]
                tokens = tokenizer.pad({"input_ids": batch}, padding=True, return_tensors="pt").to(device)
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1)
                chunks.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu())
            columns.append(torch.cat(chunks))
            print("文本编码完成", name, flush=True)
        return torch.cat(columns, 1), sum(p.numel() for p in model.parameters())

    key = view_key(samples, "text", views, config, split_hash, device)
    matrix, cost = packed_cache(samples, key, spec["dim"] * len(extra), compute, device)
    return dict(zip(extra, matrix.split(spec["dim"], 1), strict=True)), stats, cost


def image_features(train_samples, views, augmentation, folder, config, split_hash, device):
    spec, batch_size = config["image"], config["batch_size"]
    extra = [v for v in views if v != "I0"]
    counts = {v: 1 if v == "I3" else len(augmentation["view_seeds"]) for v in extra}
    widths = [spec["dim"] * counts[v] for v in extra]

    @torch.inference_mode()
    def compute():
        processor, model = load_encoder("image", spec, folder, device)
        mean = torch.tensor(processor.image_mean, device=device)[None, :, None, None]
        std = torch.tensor(processor.image_std, device=device)[None, :, None, None]
        chunks = []
        for start in range(0, len(train_samples), batch_size):
            batch = train_samples[start:start+batch_size]
            ids = [s.guid for s in batch]
            with ExitStack() as stack:
                images = [stack.enter_context(s.read_image()) for s in batch]
                rgb = processor(images=images, do_normalize=False, return_tensors="pt").pixel_values
            by_view = defaultdict(list)
            for name, pixels in image_views(rgb.to(device), ids, augmentation, mean):
                if name in counts:
                    vector = model(pixel_values=(pixels - mean) / std).image_embeds
                    by_view[name].append(vector.cpu())
            chunks.append(torch.cat([x for v in extra for x in by_view[v]], dim=1))
            if start % (batch_size * 10) == 0 or start + len(batch) == len(train_samples):
                print("训练图像编码", start + len(batch), "/", len(train_samples), flush=True)
        return torch.cat(chunks), sum(p.numel() for p in model.parameters())

    key = view_key(train_samples, "image", [views, augmentation], config, split_hash, device)
    matrix, cost = packed_cache(train_samples, key, sum(widths), compute, device)
    features = {v: x.reshape(len(train_samples), counts[v], spec["dim"])
                for v, x in zip(extra, matrix.split(widths, 1), strict=True)}
    return features, cost
