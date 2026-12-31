"""固定三分类口径。行是真值，列是预测；所有分数都在 [0, 1] 内。"""

from collections.abc import Mapping, Sequence

from src.data import LABELS

LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}


def evaluate(truth: Sequence[str], predictions: Sequence[str]) -> dict:
    """输入等长标签序列。缺失类别仍占宏平均的 1/3，分母为零时记 0。"""
    if len(truth) == 0 or len(truth) != len(predictions):
        raise ValueError("真值和预测须非空且等长")
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    for actual, predicted in zip(truth, predictions, strict=True):
        if actual not in LABEL_TO_ID or predicted not in LABEL_TO_ID:
            raise ValueError("无效标签，不能评估含 null 的测试模板")
        matrix[LABEL_TO_ID[actual]][LABEL_TO_ID[predicted]] += 1

    per_class = {}
    correct = 0
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        correct += tp
        support = sum(matrix[i])
        selected = sum(row[i] for row in matrix)
        per_class[label] = {
            "support": support,
            "precision": tp / selected if selected else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + selected) if support + selected else 0.0,
        }
    n = len(truth)
    return {
        "n": n,
        "labels": list(LABELS),
        "confusion_matrix": matrix,
        "per_class": per_class,
        "accuracy": correct / n,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(LABELS),
        "weighted_f1": sum(row["support"] * row["f1"] for row in per_class.values()) / n,
    }


def evaluate_by_guid(truth: Mapping[str, str], predictions: Mapping[str, str]) -> dict:
    """不同模型即使输出顺序不同，也必须覆盖完全相同的 guid。"""
    if truth.keys() != predictions.keys():
        raise ValueError("真值与预测的 guid 集合不一致")
    return evaluate(list(truth.values()), [predictions[g] for g in truth])
