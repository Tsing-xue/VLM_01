"""模块 2：将原始标注转换为 LLaMA-Factory ShareGPT 格式并划分 80/20 训练测试集。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="标注转 ShareGPT 格式脚本")
    parser.add_argument("--ann_dir", type=Path, default=Path("data/annotations"))
    parser.add_argument("--meta_path", type=Path, default=Path("data/tiles/tiles_metadata.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/dataset_json"))
    parser.add_argument("--classes", type=str, default="电动车,汽车", help="逗号分隔的目标类别名称")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _clamp_bbox(x1: float, y1: float, x2: float, y2: float, size: int) -> list[int]:
    """将边界框裁剪并取整到 [0, size] 像素坐标内。"""
    ix1 = max(0, min(size, int(round(min(x1, x2)))))
    iy1 = max(0, min(size, int(round(min(y1, y2)))))
    ix2 = max(0, min(size, int(round(max(x1, x2)))))
    iy2 = max(0, min(size, int(round(max(y1, y2)))))
    return [ix1, iy1, ix2, iy2]


def _parse_xanylabeling_json(ann_path: Path, tile_size: int) -> list[dict]:
    """解析 X-AnyLabeling 导出的 JSON 标注。"""
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    tile_w = int(data.get("imageWidth", tile_size))
    tile_h = int(data.get("imageHeight", tile_size))
    max_dim = max(tile_w, tile_h)

    objects: list[dict] = []
    for shape in data.get("shapes", []):
        label = str(shape.get("label", "")).strip()
        points = shape.get("points", [])
        if not label or not points:
            continue
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        bbox = _clamp_bbox(min(xs), min(ys), max(xs), max(ys), max_dim)
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            objects.append({"label": label, "bbox_2d": bbox})
    return objects


def _parse_yolo_txt(ann_path: Path, tile_size: int, class_names: list[str]) -> list[dict]:
    """解析 YOLO 归一化 txt 标注（class_id cx cy w h）。"""
    objects: list[dict] = []
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, w, h = (float(v) * tile_size for v in parts[1:5])
        label = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"
        bbox = _clamp_bbox(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0, tile_size)
        if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
            objects.append({"label": label, "bbox_2d": bbox})
    return objects


def build_sharegpt_sample(
    image_path: str,
    objects: list[dict],
    class_names: list[str],
    altitude_m: float,
    gsd_cm: float,
) -> dict:
    """构造单条 LLaMA-Factory ShareGPT 格式样本。"""
    counts = Counter(obj["label"] for obj in objects)
    count_dict = {cls_name: counts.get(cls_name, 0) for cls_name in class_names}
    for cls_name, cnt in counts.items():
        if cls_name not in count_dict:
            count_dict[cls_name] = cnt

    class_prompt = "与".join(class_names) if len(class_names) <= 2 else "、".join(class_names)
    user_prompt = (
        f"<image>\n"
        f"[航测参数: 飞行高度{altitude_m:g}m, GSD={gsd_cm:g}cm/pixel, 正北朝上]\n"
        f"请检测图中所有的{class_prompt}，以标准 JSON 格式输出目标类别与边界框坐标，并统计各自数量。"
    )
    assistant_json = json.dumps({"objects": objects, "count": count_dict}, ensure_ascii=False)

    return {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_json},
        ],
        "images": [image_path],
    }


def _write_dataset_info(output_dir: Path) -> None:
    """生成 LLaMA-Factory dataset_info.json 注册文件。"""
    info = {
        "uav_campus_train": {
            "file_name": "uav_train.json",
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages",
                "images": "images",
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
            },
        },
        "uav_campus_test": {
            "file_name": "uav_test.json",
            "formatting": "sharegpt",
            "columns": {
                "messages": "messages",
                "images": "images",
            },
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
            },
        },
    }
    (output_dir / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]

    if not args.meta_path.exists():
        raise FileNotFoundError(f"未找到切片元数据文件: {args.meta_path}，请先运行 01_tile_geotiff.py")

    meta_payload = json.loads(args.meta_path.read_text(encoding="utf-8"))
    tiles_meta: dict[str, dict] = meta_payload.get("tiles", {})
    default_tile_size = int(meta_payload.get("tile_size", 1024))

    samples: list[dict] = []
    for tile_name, info in sorted(tiles_meta.items()):
        stem = Path(tile_name).stem
        json_ann = args.ann_dir / f"{stem}.json"
        txt_ann = args.ann_dir / f"{stem}.txt"

        if json_ann.exists():
            objects = _parse_xanylabeling_json(json_ann, int(info.get("tile_size", default_tile_size)))
        elif txt_ann.exists():
            objects = _parse_yolo_txt(txt_ann, int(info.get("tile_size", default_tile_size)), class_names)
        else:
            continue

        sample = build_sharegpt_sample(
            image_path=info["image_path"],
            objects=objects,
            class_names=class_names,
            altitude_m=float(info.get("altitude_m", 80.0)),
            gsd_cm=float(info.get("gsd_cm", 2.1)),
        )
        samples.append(sample)

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    split_idx = int(len(samples) * args.train_ratio)
    train_samples = samples[:split_idx]
    test_samples = samples[split_idx:]

    train_path = args.output_dir / "uav_train.json"
    test_path = args.output_dir / "uav_test.json"
    train_path.write_text(json.dumps(train_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    test_path.write_text(json.dumps(test_samples, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_dataset_info(args.output_dir)

    print(
        f"[DONE] 共转换 {len(samples)} 条样本 -> 训练集 {len(train_samples)} 条 ({train_path})，"
        f"测试集 {len(test_samples)} 条 ({test_path})"
    )


if __name__ == "__main__":
    main()
