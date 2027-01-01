"""M3 的文本对照、图像视图及每轮训练时的视图选择。"""

import math
from random import Random
import re

import emoji
import torch
import torch.nn.functional as F


URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#(\w+)")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
FACE = re.compile(r"(?<!\w)(?:[:;=][-^']?[)(DPpOo/]|<3)(?!\w)")
TEXT_VIEWS = ("T0", "T1", "T2a", "T2b", "T3", "T3-noPunct", "T3-noEmoji",
              "T3-noPlaceholders")


def clean_text(text, view):
    """不猜测损坏字符。空字符串交由 BERTweet 添加起止标记，不删除样本。"""
    if view not in TEXT_VIEWS:
        raise ValueError("未知文本视图")
    if view == "T0":
        return text
    rich = view.startswith("T3")
    placeholders = rich and view != "T3-noPlaceholders"
    text = re.sub(r"^RT\b", "", text, flags=re.I)
    text = URL.sub(" HTTPURL " if placeholders else " ", text)
    text = MENTION.sub(" @USER " if placeholders else " ", text)

    def topic(match):
        word = match[1]
        if view == "T1":
            return " "
        if view != "T2a":
            word = CAMEL.sub(" ", word)
        return f" {word} "

    text = HASHTAG.sub(topic, text)
    if not rich or view == "T3-noEmoji":
        text = FACE.sub(" ", emoji.replace_emoji(text, replace=" "))
    if not rich:
        text = re.sub(r"[^\w\s]", " ", text)
    elif view == "T3-noPunct":
        # 保护占位符、表情和单词。去掉其余标点时避免同时删掉表情。
        spans = {e["match_start"]: e["match_end"] for e in emoji.emoji_list(text)}
        spans.update({m.start(): m.end() for m in FACE.finditer(text)})
        spans.update({m.start(): m.end() for m in re.finditer("@USER", text)})
        out, i = [], 0
        while i < len(text):
            if i in spans:
                out.append(text[i:spans[i]])
                i = spans[i]
            else:
                out.append(text[i] if text[i].isalnum() or text[i] == "_" else " ")
                i += 1
        text = "".join(out)
    return " ".join(text.split())


def transform_params(guid, seed, strength):
    """同一编号和视图种子共享随机数。I2 附加项与原 I2 严格配对。"""
    rng = Random(f"{seed}/{guid}")
    side = math.sqrt(rng.uniform(strength["min_area"], 1.0))
    theta = math.radians(rng.uniform(-1, 1) * strength["degrees"])
    c, s = side * math.cos(theta), side * math.sin(theta)
    x, y = [rng.uniform(-1, 1) * (1 - side) for _ in range(2)]
    gains = [1 + rng.uniform(-1, 1) * strength[k] for k in ("brightness", "contrast", "saturation")]
    return [c, -s, x, s, c, y, *gains, rng.random(), rng.random()]


def jitter(images, params):
    """输入为确定性 CLIP 中心裁剪后的 [0, 1] RGB。使用反射填充旋转边界。"""
    grid = F.affine_grid(params[:, :6].reshape(-1, 2, 3), images.shape, align_corners=False)
    x = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
    brightness, contrast, saturation = params[:, 6:9, None, None].split(1, dim=1)
    gray = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    mean = gray.mean((2, 3), keepdim=True)
    x = gray + (x - gray) * saturation
    return ((mean + (x - mean) * contrast) * brightness).clamp(0, 1)


def blur(images, sigma):
    dist = torch.arange(-2, 3, device=images.device, dtype=images.dtype)
    kernel = torch.softmax(-dist.square() / (2 * sigma**2), dim=0)
    weights = torch.outer(kernel, kernel).expand(3, 1, 5, 5).contiguous()
    return F.conv2d(F.pad(images, (2, 2, 2, 2), mode="reflect"), weights, groups=3)


def erase(images, positions, area, fill):
    h, w = images.shape[-2:]
    side = round(math.sqrt(area * h * w))
    rows = torch.arange(h, device=images.device)[None, :, None]
    cols = torch.arange(w, device=images.device)[None, None, :]
    y = (positions[:, 0, None, None] * (h - side + 1)).long().clamp(max=h-side)
    x = (positions[:, 1, None, None] * (w - side + 1)).long().clamp(max=w-side)
    mask = (rows >= y) & (rows < y + side) & (cols >= x) & (cols < x + side)
    return torch.where(mask[:, None], fill, images)


def image_views(images, ids, config, mean):
    """逐个产生一个批次的视图，控制峰值显存。仅供 train 调用。"""
    for seed in config["view_seeds"]:
        for name in ("I1", "I2"):
            params = images.new_tensor([transform_params(g, seed, config[name]) for g in ids])
            view = jitter(images, params)
            yield name, view
            if name == "I2":
                yield "I2-blur", blur(view, config["blur_sigma"])
                yield "I2-erase", erase(view, params[:, -2:], config["erase_area"], mean)
    yield "I3", images.flip(-1)


def epoch_selector(train_views, seed, flip_probability=None):
    """train_views 仅含增强图像向量 [训练样本数, 视图数, 维度]。独立 RNG 不改变训练顺序。"""
    n, count, dim = train_views.shape
    generator = torch.Generator().manual_seed(seed)
    offset = torch.randint(count + 1, (n,), generator=generator)

    def choose(epoch, base):
        if len(base) != n or base.shape[1] <= dim or epoch < 1:
            raise ValueError("训练视图与原特征不匹配")
        if flip_probability is None:
            index = (offset + epoch - 1) % (count + 1)
        else:
            rng = torch.Generator().manual_seed(seed + epoch)
            index = (torch.rand(n, generator=rng) < flip_probability).long()
        selected = index != 0
        result = base.clone()
        result[selected.to(base.device), -dim:] = train_views[selected, index[selected] - 1].to(base.device)
        return result

    return choose
