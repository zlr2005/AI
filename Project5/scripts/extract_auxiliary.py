"""分别生成 BLIP 和 OCR 文本。只处理固定训练和开发样本。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from scripts.run_baselines import save_json, setup_device, select_ids
from scripts.download_models import model_dir
from src.data import PROJECT, DEFAULT_DATA, load_manifests
from src.features import input_identity
import json
import torch


def captions(samples, cfg, device):
    from transformers import BlipProcessor, BlipForConditionalGeneration
    folder = model_dir(cfg["blip"])
    proc = BlipProcessor.from_pretrained(folder, local_files_only=True)
    model = BlipForConditionalGeneration.from_pretrained(
        folder, local_files_only=True, weights_only=True, attn_implementation="eager").eval().to(device)
    if device.type == "cuda":
        model.half()
    size = cfg["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(samples), size):
            with ExitStack() as stack:
                images = [stack.enter_context(s.read_image()) for s in samples[start:start+size]]
                pixels = proc(images=images, return_tensors="pt").pixel_values.to(device, model.dtype)
            ids = model.generate(pixel_values=pixels, max_new_tokens=cfg["max_new_tokens"],
                                 do_sample=False, num_beams=1)
            yield from proc.batch_decode(ids, skip_special_tokens=True)


def ocr(samples, cfg):
    import numpy as np
    import cv2
    from rapidocr import RapidOCR
    cv2.setNumThreads(1)
    engine = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 1,
                              "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                              "Det.limit_side_len": cfg["ocr_long_side"], "Det.limit_type": "max",
                              "Global.text_score": cfg["confidence"], "Global.use_cls": False})

    def recognize(sample):
        with sample.read_image() as im:
            im.thumbnail((cfg["ocr_long_side"],)*2)
            result = engine(np.asarray(im)[:, :, ::-1].copy())
        words = " ".join(t for t, p in zip(result.txts or (), result.scores or ())
                         if p >= cfg["confidence"])
        return words if sum(c.isalnum() for c in words) >= cfg["min_chars"] else ""

    with ThreadPoolExecutor(max_workers=4) as pool:
        yield from pool.map(recognize, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["caption", "ocr"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    cfg = json.loads((PROJECT / "configs/auxiliary.json").read_text())
    train, dev = select_ids(False)
    ids = train + dev
    lookup = {s.guid: s for s in load_manifests(args.data_dir)[0]}
    samples = [lookup[i] for i in ids]
    folder = PROJECT / "outputs/auxiliary"
    folder.mkdir(exist_ok=True, parents=True)
    mode = args.mode
    device = setup_device(args.device if mode == "caption" else "cpu")
    start = perf_counter()
    stream = captions(samples, cfg, device) if mode == "caption" else ocr(samples, cfg)
    values = []
    for value in stream:
        values.append(value.strip())
        if len(values) % 200 == 0:
            print(mode, len(values), round(perf_counter()-start, 1), flush=True)
    if len(values) != len(ids) or not any(values):
        raise RuntimeError("输出长度不匹配或全部为空")
    stats = dict(seconds=round(perf_counter()-start, 2), device=str(device), failures=0,
                 implementation=version("transformers" if mode == "caption" else "rapidocr"),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None)
    save_json(folder / f"{mode}.json", dict(ids=ids, config=cfg, stats=stats, values=values,
                                           images=input_identity(samples, "image")))
