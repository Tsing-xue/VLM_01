"""模块 3：Zero-shot vs LoRA 定量评测（IoU / Acc@0.5 / P / R / F1 / MAE）与三联对比图生成。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import pandas as pd
from PIL import Image
import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def setup_chinese_font() -> None:
    """注册可用的中文字体，避免图表中的中文标签变成方框。"""
    font_paths = [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
    ]
    for path in font_paths:
        if Path(path).exists():
            fm.fontManager.addfont(path)
            family = fm.FontProperties(fname=path).get_name()
            matplotlib.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return

    installed = {font.name for font in fm.fontManager.ttflist}
    for family in ["Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Zen Hei", "Source Han Sans SC", "SimHei"]:
        if family in installed:
            matplotlib.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return


setup_chinese_font()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM 微调前后定量评测与可视化对比脚本")
    parser.add_argument("--test_json", type=Path, default=Path("data/dataset_json/uav_test.json"))
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora_path", type=Path, default=Path("outputs/models/qwen2_5_vl_4090_lora_v2"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/eval_plots"))
    parser.add_argument("--image_max_pixels", type=int, default=12845056, help="与训练时 Qwen2VLImageProcessor longest_edge 一致（1024->1036x1036）")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--nms_iou", type=float, default=0.5, help="同类 NMS 去重阈值（<=0 关闭）")
    parser.add_argument("--num_vis_samples", type=int, default=5)
    parser.add_argument("--reuse_predictions", action="store_true", help="复用已保存的 raw_output，跳过模型推理")
    return parser.parse_args()


_LABEL_KEYS = ("label", "类别", "class", "name", "类型")
_BBOX_KEYS = ("bbox_2d", "bbox", "边界框", "边界框坐标", "box", "points")
_COORD_MAX_LIMIT = 1050

_LABEL_PATTERN = "|".join(re.escape(k) for k in _LABEL_KEYS)
_BBOX_PATTERN = "|".join(re.escape(k) for k in _BBOX_KEYS)
_OBJ_REGEX_LABEL_FIRST = re.compile(
    rf'\{{\s*"(?:{_LABEL_PATTERN})"\s*:\s*"([^"]+)"\s*,\s*"(?:{_BBOX_PATTERN})"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\][^}}]*\}}'
)
_OBJ_REGEX_BBOX_FIRST = re.compile(
    rf'\{{\s*"(?:{_BBOX_PATTERN})"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\s*,\s*"(?:{_LABEL_PATTERN})"\s*:\s*"([^"]+)"[^}}]*\}}'
)


def _is_valid_box(coords: list[int]) -> bool:
    x1, y1, x2, y2 = coords
    return x2 > x1 and y2 > y1 and x1 < _COORD_MAX_LIMIT and y1 < _COORD_MAX_LIMIT


def _coerce_bboxes(value) -> list[list[int]]:
    """兼容单框 [x1,y1,x2,y2]、多框 [[x1,y1,x2,y2], ...] 与多边形点集 [[x,y], ...]。"""
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        return []
    first = value[0]
    results: list[list[int]] = []
    try:
        if isinstance(first, (list, tuple)):
            if len(first) == 4 and all(isinstance(v, (int, float)) for v in first):
                for item in value:
                    if isinstance(item, (list, tuple)) and len(item) >= 4:
                        coords = [int(round(float(v))) for v in item[:4]]
                        if _is_valid_box(coords):
                            results.append(coords)
            elif len(first) == 2:
                xs = [float(point[0]) for point in value]
                ys = [float(point[1]) for point in value]
                coords = [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]
                if _is_valid_box(coords):
                    results.append(coords)
        elif len(value) >= 4 and all(isinstance(v, (int, float)) for v in value[:4]):
            coords = [int(round(float(v))) for v in value[:4]]
            if _is_valid_box(coords):
                results.append(coords)
    except (TypeError, ValueError, IndexError):
        return []
    return results


def _normalize_objects(obj, default_label: str | None = None) -> list[dict]:
    if not isinstance(obj, dict):
        return []
    label = next((obj.get(k) for k in _LABEL_KEYS if obj.get(k)), default_label)
    raw_bbox = next((obj.get(k) for k in _BBOX_KEYS if obj.get(k) is not None), None)
    if not label or raw_bbox is None:
        return []
    label_str = str(label).strip()
    if not label_str:
        return []
    return [{"label": label_str, "bbox_2d": coords} for coords in _coerce_bboxes(raw_bbox)]


def _salvage_truncated_objects(text: str) -> list[dict]:
    """当 JSON 被截断导致解析失败时，用正则抢救已完整生成的检测框。"""
    found: list[tuple[int, dict]] = []
    for m in _OBJ_REGEX_LABEL_FIRST.finditer(text):
        label = m.group(1).strip()
        coords = [int(round(float(m.group(i)))) for i in range(2, 6)]
        if label and _is_valid_box(coords):
            found.append((m.start(), {"label": label, "bbox_2d": coords}))
    for m in _OBJ_REGEX_BBOX_FIRST.finditer(text):
        coords = [int(round(float(m.group(i)))) for i in range(1, 5)]
        label = m.group(5).strip()
        if label and _is_valid_box(coords):
            found.append((m.start(), {"label": label, "bbox_2d": coords}))
    found.sort(key=lambda pair: pair[0])
    return [item for _, item in found]


def _dedup_objects(objs: list[dict]) -> list[dict]:
    seen: set[tuple[str, tuple[int, ...]]] = set()
    deduped: list[dict] = []
    for obj in objs:
        key = (obj["label"], tuple(obj["bbox_2d"]))
        if key not in seen:
            seen.add(key)
            deduped.append(obj)
    return deduped


def apply_class_nms(objs: list[dict], iou_thr: float) -> list[dict]:
    """按输出顺序执行同类 NMS 去重，抑制步进复读产生的重叠框。"""
    if iou_thr <= 0:
        return objs
    kept: list[dict] = []
    for obj in objs:
        if all(
            obj["label"] != k["label"] or compute_iou(obj["bbox_2d"], k["bbox_2d"]) < iou_thr
            for k in kept
        ):
            kept.append(obj)
    return kept


def postprocess_objects(
    objs: list[dict],
    orig_size: list[int] | None,
    proc_size: list[int] | None,
    rescale_to_orig: bool,
    nms_iou: float,
) -> list[dict]:
    """可选将坐标从推理网格映射回原图尺寸，裁剪边界并执行同类 NMS。"""
    if orig_size and len(orig_size) == 2:
        orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
    else:
        orig_w, orig_h = 1024, 1024

    sx, sy = 1.0, 1.0
    if rescale_to_orig and proc_size and len(proc_size) == 2:
        proc_w, proc_h = float(proc_size[0]), float(proc_size[1])
        if proc_w > 0 and proc_h > 0:
            sx = orig_w / proc_w
            sy = orig_h / proc_h

    cleaned: list[dict] = []
    for obj in objs:
        x1, y1, x2, y2 = obj["bbox_2d"]
        nx1 = max(0, min(orig_w, int(round(x1 * sx))))
        ny1 = max(0, min(orig_h, int(round(y1 * sy))))
        nx2 = max(0, min(orig_w, int(round(x2 * sx))))
        ny2 = max(0, min(orig_h, int(round(y2 * sy))))
        if nx2 > nx1 and ny2 > ny1:
            cleaned.append({"label": obj["label"], "bbox_2d": [nx1, ny1, nx2, ny2]})

    return apply_class_nms(cleaned, nms_iou)


def _is_truncated_raw(text: str) -> bool:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
        if starts:
            cleaned = cleaned[min(starts):].strip()
    if not cleaned:
        return False
    try:
        json.loads(cleaned)
        return False
    except json.JSONDecodeError:
        return True


def parse_detection_json(text: str) -> list[dict]:
    """从模型输出文本中鲁棒解析检测目标列表。

    兼容：标准 ``{"objects": [...]}``、顶层数组、按类别分组的字典、
    多框列表（如 ``"边界框": [[...], [...]]``）、中文键名，
    并对被截断的 JSON 执行正则抢救、越界过滤与去重。
    """
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
        if starts:
            cleaned = cleaned[min(starts):]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return _dedup_objects(_salvage_truncated_objects(cleaned))

    candidates: list[tuple[object, str | None]] = []
    if isinstance(data, list):
        candidates = [(item, None) for item in data]
    elif isinstance(data, dict):
        if isinstance(data.get("objects"), list):
            candidates = [(item, None) for item in data["objects"]]
        else:
            for key, value in data.items():
                if isinstance(value, list):
                    candidates.extend((item, key) for item in value)

    valid_objs: list[dict] = []
    for item, default_label in candidates:
        valid_objs.extend(_normalize_objects(item, default_label))
    return _dedup_objects(valid_objs)


def compute_iou(box_a: list[int], box_b: list[int]) -> float:
    """计算两个 [x1, y1, x2, y2] 边界框的交并比 IoU。"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0


def evaluate_sample(pred_objs: list[dict], gt_objs: list[dict], iou_thr: float = 0.5) -> dict:
    """计算单张样本的 IoU 匹配准确率、平均 IoU、计数 MAE 与分品类统计。"""
    matched_gt = set()
    matched_ious: list[float] = []
    tp = 0
    tp_per_class: Counter = Counter()

    for pred in pred_objs:
        best_iou = 0.0
        best_idx = -1
        for idx, gt in enumerate(gt_objs):
            if idx in matched_gt or pred["label"] != gt["label"]:
                continue
            iou = compute_iou(pred["bbox_2d"], gt["bbox_2d"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_thr:
            matched_gt.add(best_idx)
            matched_ious.append(best_iou)
            tp += 1
            tp_per_class[pred["label"]] += 1

    gt_count = len(gt_objs)
    pred_count = len(pred_objs)
    acc_05 = tp / gt_count if gt_count > 0 else (1.0 if pred_count == 0 else 0.0)
    miou = (sum(matched_ious) / gt_count) if gt_count > 0 else (1.0 if pred_count == 0 else 0.0)

    gt_cls = Counter(o["label"] for o in gt_objs)
    pred_cls = Counter(o["label"] for o in pred_objs)
    all_labels = set(gt_cls.keys()) | set(pred_cls.keys())
    if all_labels:
        mae = sum(abs(gt_cls[k] - pred_cls[k]) for k in all_labels) / len(all_labels)
    else:
        mae = 0.0

    return {
        "tp": tp,
        "gt_count": gt_count,
        "pred_count": pred_count,
        "acc_05": acc_05,
        "miou": miou,
        "mae": mae,
        "tp_per_class": dict(tp_per_class),
        "gt_per_class": dict(gt_cls),
        "pred_per_class": dict(pred_cls),
    }


def aggregate_metrics(metrics_list: list[dict], name: str) -> dict:
    n = max(len(metrics_list), 1)
    total_tp = sum(m["tp"] for m in metrics_list)
    total_pred = sum(m["pred_count"] for m in metrics_list)
    total_gt = sum(m["gt_count"] for m in metrics_list)
    precision = total_tp / total_pred if total_pred > 0 else 0.0
    recall = total_tp / total_gt if total_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "Method": name,
        "Acc@0.5": round(sum(m["acc_05"] for m in metrics_list) / n, 4),
        "mIoU": round(sum(m["miou"] for m in metrics_list) / n, 4),
        "Precision@0.5": round(precision, 4),
        "Recall@0.5": round(recall, 4),
        "F1@0.5": round(f1, 4),
        "Count_MAE": round(sum(m["mae"] for m in metrics_list) / n, 4),
        "Pred_Count": total_pred,
        "TP": total_tp,
        "GT_Count": total_gt,
    }


def aggregate_per_class(metrics_list: list[dict], name: str, classes: list[str]) -> list[dict]:
    n = max(len(metrics_list), 1)
    rows: list[dict] = []
    for cls in classes:
        total_tp = sum(m["tp_per_class"].get(cls, 0) for m in metrics_list)
        total_pred = sum(m["pred_per_class"].get(cls, 0) for m in metrics_list)
        total_gt = sum(m["gt_per_class"].get(cls, 0) for m in metrics_list)
        mae = sum(abs(m["gt_per_class"].get(cls, 0) - m["pred_per_class"].get(cls, 0)) for m in metrics_list) / n
        precision = total_tp / total_pred if total_pred > 0 else 0.0
        recall = total_tp / total_gt if total_gt > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        rows.append(
            {
                "Method": name,
                "Class": cls,
                "Precision@0.5": round(precision, 4),
                "Recall@0.5": round(recall, 4),
                "F1@0.5": round(f1, 4),
                "TP": total_tp,
                "Pred_Count": total_pred,
                "GT_Count": total_gt,
                "Count_MAE": round(mae, 4),
            }
        )
    return rows


@torch.inference_mode()
def run_inference(
    model,
    processor: AutoProcessor,
    samples: list[dict],
    image_max_pixels: int,
    max_new_tokens: int,
    repetition_penalty: float,
    rescale_to_orig: bool,
    nms_iou: float,
    model_tag: str,
) -> list[dict]:
    """在测试集上批量运行推理、解析并做尺度映射与同类 NMS。"""
    results: list[dict] = []
    for idx, sample in enumerate(samples):
        image_path = sample["images"][0]
        with Image.open(image_path) as im:
            orig_w, orig_h = im.size
        user_text = sample["messages"][0]["content"].replace("<image>\n", "").replace("<image>", "").strip()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path, "max_pixels": image_max_pixels},
                    {"type": "text", "text": user_text},
                ],
            }
        ]
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        proc_w, proc_h = image_inputs[0].size if image_inputs else (orig_w, orig_h)
        inputs = processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=repetition_penalty,
        )
        trimmed_ids = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0]
        raw_objs = parse_detection_json(output_text)
        pred_objs = postprocess_objects(
            raw_objs,
            orig_size=[orig_w, orig_h],
            proc_size=[proc_w, proc_h],
            rescale_to_orig=rescale_to_orig,
            nms_iou=nms_iou,
        )

        results.append(
            {
                "index": idx,
                "image_path": image_path,
                "model": model_tag,
                "orig_size": [orig_w, orig_h],
                "proc_size": [proc_w, proc_h],
                "raw_output": output_text,
                "objects": pred_objs,
            }
        )
    return results


def _draw_boxes(ax, image: Image.Image, objects: list[dict], title: str, color: str) -> None:
    ax.imshow(image)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    for obj in objects:
        x1, y1, x2, y2 = obj["bbox_2d"]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(
            x1,
            max(0, y1 - 4),
            obj["label"],
            color="white",
            fontsize=8,
            bbox={"facecolor": color, "alpha": 0.7, "pad": 1, "edgecolor": "none"},
        )


def save_comparison_plots(
    samples: list[dict],
    base_preds: list[dict],
    lora_preds: list[dict],
    gt_list: list[list[dict]],
    base_metrics: list[dict],
    lora_metrics: list[dict],
    output_dir: Path,
    num_vis_samples: int,
) -> None:
    """清理旧图并挑选提升最明显的非空样本绘制三联对比图。"""
    for old_plot in output_dir.glob("compare_*.png"):
        old_plot.unlink()

    non_empty_scored = []
    empty_scored = []
    for i, (bm, lm) in enumerate(zip(base_metrics, lora_metrics)):
        gain = (lm["acc_05"] - bm["acc_05"]) + 0.5 * (lm["miou"] - bm["miou"]) + 0.2 * (bm["mae"] - lm["mae"])
        if len(gt_list[i]) > 0:
            non_empty_scored.append((gain, i))
        else:
            empty_scored.append((gain, i))

    non_empty_scored.sort(reverse=True)
    empty_scored.sort(reverse=True)
    selected = (non_empty_scored + empty_scored)[:num_vis_samples]

    for rank, (_, idx) in enumerate(selected, start=1):
        img_path = Path(samples[idx]["images"][0])
        if not img_path.exists():
            continue
        image = Image.open(img_path).convert("RGB")
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        _draw_boxes(
            axes[0],
            image,
            base_preds[idx]["objects"],
            f"Baseline Zero-shot (N={len(base_preds[idx]['objects'])}, Acc@0.5={base_metrics[idx]['acc_05']:.2f})",
            "#e74c3c",
        )
        _draw_boxes(
            axes[1],
            image,
            lora_preds[idx]["objects"],
            f"Ours LoRA (N={len(lora_preds[idx]['objects'])}, Acc@0.5={lora_metrics[idx]['acc_05']:.2f})",
            "#2ecc71",
        )
        _draw_boxes(axes[2], image, gt_list[idx], f"Ground Truth (N={len(gt_list[idx])})", "#3498db")
        plt.tight_layout()
        out_path = output_dir / f"compare_{rank}_{img_path.stem}.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.test_json.exists():
        raise FileNotFoundError(f"未找到测试集: {args.test_json}")

    samples = json.loads(args.test_json.read_text(encoding="utf-8"))
    gt_list = [parse_detection_json(s["messages"][1]["content"]) for s in samples]

    base_pred_path = args.output_dir / "base_predictions.json"
    lora_pred_path = args.output_dir / "lora_predictions.json"

    if args.reuse_predictions:
        if not base_pred_path.exists() or not lora_pred_path.exists():
            raise FileNotFoundError(
                f"复用预测需要 {base_pred_path} 和 {lora_pred_path}，请先完整运行一次评测。"
            )
        print(f"[INFO] 复用已有预测结果，跳过模型推理：{base_pred_path} / {lora_pred_path} (nms_iou={args.nms_iou})")
        base_preds = json.loads(base_pred_path.read_text(encoding="utf-8"))
        lora_preds = json.loads(lora_pred_path.read_text(encoding="utf-8"))
        for preds, default_rescale in ((base_preds, True), (lora_preds, False)):
            for pred in preds:
                raw_objs = parse_detection_json(pred["raw_output"])
                tag = pred.get("model", "")
                rescale = True if tag == "baseline" else (False if tag == "ours_lora" else default_rescale)
                pred["objects"] = postprocess_objects(
                    raw_objs,
                    orig_size=pred.get("orig_size"),
                    proc_size=pred.get("proc_size"),
                    rescale_to_orig=rescale,
                    nms_iou=args.nms_iou,
                )
    else:
        processor = AutoProcessor.from_pretrained(
            args.base_model,
            max_pixels=args.image_max_pixels,
            trust_remote_code=True,
        )
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        base_model.eval()

        print(
            f"[INFO] 正在运行 Baseline ({args.base_model}) 推理，共 {len(samples)} 条 "
            f"(max_pixels={args.image_max_pixels}, max_new_tokens={args.max_new_tokens}, "
            f"rep_pen={args.repetition_penalty}, nms_iou={args.nms_iou}, rescale_to_orig=True)..."
        )
        base_preds = run_inference(
            base_model,
            processor,
            samples,
            args.image_max_pixels,
            args.max_new_tokens,
            args.repetition_penalty,
            True,
            args.nms_iou,
            "baseline",
        )

        print(f"[INFO] 正在加载 LoRA 权重 ({args.lora_path}) 并运行 Ours 推理 (rescale_to_orig=False)...")
        lora_model = PeftModel.from_pretrained(base_model, str(args.lora_path))
        lora_model.eval()
        lora_preds = run_inference(
            lora_model,
            processor,
            samples,
            args.image_max_pixels,
            args.max_new_tokens,
            args.repetition_penalty,
            False,
            args.nms_iou,
            "ours_lora",
        )

    base_trunc = sum(_is_truncated_raw(p["raw_output"]) for p in base_preds)
    lora_trunc = sum(_is_truncated_raw(p["raw_output"]) for p in lora_preds)
    print(f"[INFO] JSON 截断/无效样本数: Baseline={base_trunc}/{len(base_preds)}, Ours(LoRA)={lora_trunc}/{len(lora_preds)}")

    base_pred_path.write_text(json.dumps(base_preds, ensure_ascii=False, indent=2), encoding="utf-8")
    lora_pred_path.write_text(json.dumps(lora_preds, ensure_ascii=False, indent=2), encoding="utf-8")

    base_metrics = [evaluate_sample(p["objects"], gt) for p, gt in zip(base_preds, gt_list)]
    lora_metrics = [evaluate_sample(p["objects"], gt) for p, gt in zip(lora_preds, gt_list)]

    df = pd.DataFrame(
        [
            aggregate_metrics(base_metrics, "Baseline (Zero-shot)"),
            aggregate_metrics(lora_metrics, "Ours (LoRA)"),
        ]
    )
    csv_path = args.output_dir / "metrics_comparison.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[DONE] 定量评测结果已保存至 {csv_path}:\n{df.to_string(index=False)}")

    all_classes = sorted({o["label"] for gt in gt_list for o in gt})
    if not all_classes:
        all_classes = ["电动车", "汽车"]
    per_class_rows = (
        aggregate_per_class(base_metrics, "Baseline (Zero-shot)", all_classes)
        + aggregate_per_class(lora_metrics, "Ours (LoRA)", all_classes)
    )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_path = args.output_dir / "metrics_per_class.csv"
    per_class_df.to_csv(per_class_path, index=False, encoding="utf-8-sig")
    print(f"[DONE] 分品类评测结果已保存至 {per_class_path}:\n{per_class_df.to_string(index=False)}")

    save_comparison_plots(
        samples, base_preds, lora_preds, gt_list, base_metrics, lora_metrics, args.output_dir, args.num_vis_samples
    )
    print(f"[DONE] 三联对比图已保存至 {args.output_dir}")


if __name__ == "__main__":
    main()
