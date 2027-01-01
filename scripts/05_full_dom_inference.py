"""模块 5：对整幅 DOM 切片执行全区 LoRA V2 推理、跨切片地理空间 NMS 去重并绘制总览图。"""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import time

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import rasterio
from shapely.geometry import Polygon
from shapely.strtree import STRtree


def _load_eval_module():
    eval_script = Path(__file__).with_name("03_eval_and_compare.py")
    spec = importlib.util.spec_from_file_location("eval_mod", eval_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pixel_to_geo(col: float, row: float, gt: list[float]) -> tuple[float, float]:
    """使用 GDAL 6 参数仿射变换矩阵将像素坐标 (col, row) 转为地理坐标。"""
    return gt[0] + col * gt[1] + row * gt[2], gt[3] + col * gt[4] + row * gt[5]


def bbox_to_polygon(bbox: list[int], gt: list[float]) -> Polygon:
    x1, y1, x2, y2 = bbox
    return Polygon(
        [
            pixel_to_geo(x1, y1, gt),
            pixel_to_geo(x2, y1, gt),
            pixel_to_geo(x2, y2, gt),
            pixel_to_geo(x1, y2, gt),
            pixel_to_geo(x1, y1, gt),
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="全幅 DOM 推理 + 跨切片地理空间 NMS")
    parser.add_argument("--meta_path", type=Path, default=Path("data/tiles/tiles_metadata.json"))
    parser.add_argument("--source_tif", type=str, default="东北区.tif")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora_path", type=Path, default=Path("outputs/models/qwen2_5_vl_4090_lora_v2"))
    parser.add_argument("--image_max_pixels", type=int, default=12845056)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--tile_nms_iou", type=float, default=0.5)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--shard_out", type=Path, default=Path("outputs/eval_plots/northeast_shard_0.json"))
    parser.add_argument("--merge_shards", type=Path, nargs="*", default=None, help="传入分片 JSON 执行合并与地理空间 NMS")
    parser.add_argument("--geo_nms_iou", type=float, default=0.35)
    parser.add_argument("--output_geojson", type=Path, default=Path("outputs/geojson/northeast_vlm_obstacles.geojson"))
    parser.add_argument("--merged_raw_json", type=Path, default=Path("outputs/geojson/northeast_vlm_obstacles_raw.json"))
    parser.add_argument("--plot_overview", type=Path, default=None, help="可选：生成全区叠合总览图 PNG 路径")
    parser.add_argument("--campus_gis_dir", type=Path, default=Path("data/campus_gis"))
    return parser.parse_args()


def run_shard_inference(args: argparse.Namespace, eval_mod) -> None:
    import torch
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    meta_payload = json.loads(args.meta_path.read_text(encoding="utf-8"))
    tiles = sorted(
        (v for v in meta_payload.get("tiles", {}).values() if v.get("source_tif") == args.source_tif),
        key=lambda x: x["file_name"],
    )
    shard_tiles = [t for idx, t in enumerate(tiles) if idx % args.num_shards == args.shard_id]
    print(
        f"[INFO] Shard {args.shard_id}/{args.num_shards}: 共 {len(shard_tiles)}/{len(tiles)} 张切片 "
        f"(max_pixels={args.image_max_pixels}, max_new_tokens={args.max_new_tokens})"
    )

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
    model = PeftModel.from_pretrained(base_model, str(args.lora_path))
    model.eval()

    results = []
    total_boxes = 0
    trunc_count = 0
    t0 = time.time()

    with torch.inference_mode():
        for i, info in enumerate(shard_tiles, start=1):
            image_path = info["image_path"]
            altitude_m = float(info.get("altitude_m", 115.0))
            gsd_cm = float(info.get("gsd_cm", 5.0))
            user_text = (
                f"[航测参数: 飞行高度{altitude_m:g}m, GSD={gsd_cm:g}cm/pixel, 正北朝上]\n"
                f"请检测图中所有的电动车与汽车，以标准 JSON 格式输出目标类别与边界框坐标，并统计各自数量。"
            )
            with Image.open(image_path) as im:
                orig_w, orig_h = im.size

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path, "max_pixels": args.image_max_pixels},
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
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=args.repetition_penalty,
            )
            trimmed_ids = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = processor.batch_decode(trimmed_ids, skip_special_tokens=True)[0]

            if eval_mod._is_truncated_raw(output_text):
                trunc_count += 1
            raw_objs = eval_mod.parse_detection_json(output_text)
            pred_objs = eval_mod.postprocess_objects(
                raw_objs,
                orig_size=[orig_w, orig_h],
                proc_size=[proc_w, proc_h],
                rescale_to_orig=False,
                nms_iou=args.tile_nms_iou,
            )
            total_boxes += len(pred_objs)
            results.append(
                {
                    "file_name": info["file_name"],
                    "image_path": image_path,
                    "model": "ours_lora_v2",
                    "orig_size": [orig_w, orig_h],
                    "proc_size": [proc_w, proc_h],
                    "truncated": eval_mod._is_truncated_raw(output_text),
                    "raw_output": output_text,
                    "objects": pred_objs,
                }
            )
            if i % 10 == 0 or i == len(shard_tiles):
                elapsed = time.time() - t0
                print(
                    f"[Shard {args.shard_id}] {i}/{len(shard_tiles)} | boxes={total_boxes} | "
                    f"trunc={trunc_count} | elapsed={elapsed:.1f}s ({elapsed/i:.2f}s/tile)",
                    flush=True,
                )

    args.shard_out.parent.mkdir(parents=True, exist_ok=True)
    args.shard_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Shard {args.shard_id} 已保存至 {args.shard_out} (共 {total_boxes} 框, 截断 {trunc_count} 张)")


def spatial_geo_nms(records: list[dict], geo_nms_iou: float) -> list[dict]:
    """在米制 CRS 下按类别执行地理空间 NMS，优先保留远离切片边缘的完整框。"""
    kept_all: list[dict] = []
    by_label: dict[str, list[dict]] = {}
    for rec in records:
        by_label.setdefault(rec["label"], []).append(rec)

    for label, group in by_label.items():
        dist_thr = 0.8 if label == "电动车" else 2.0
        group_sorted = sorted(group, key=lambda r: (r["border_margin"], r["area_m2"]), reverse=True)
        kept_geoms: list[Polygon] = []
        kept_centroids: list = []
        kept_group: list[dict] = []

        for rec in group_sorted:
            poly = rec["geometry"]
            c = poly.centroid
            suppress = False
            for kp, kc in zip(kept_geoms, kept_centroids):
                if c.distance(kc) < dist_thr:
                    suppress = True
                    break
                if poly.intersects(kp):
                    inter = poly.intersection(kp).area
                    if inter > 0:
                        union = poly.area + kp.area - inter
                        if union > 0 and (inter / union) >= geo_nms_iou:
                            suppress = True
                            break
            if not suppress:
                kept_geoms.append(poly)
                kept_centroids.append(c)
                kept_group.append(rec)
        kept_all.extend(kept_group)

    return kept_all


def merge_and_export(args: argparse.Namespace) -> None:
    meta_payload = json.loads(args.meta_path.read_text(encoding="utf-8"))
    tiles_meta = meta_payload.get("tiles", {})

    merged_tiles: dict[str, dict] = {}
    for shard_path in args.merge_shards:
        items = json.loads(Path(shard_path).read_text(encoding="utf-8"))
        for item in items:
            merged_tiles[item["file_name"]] = item

    merged_list = sorted(merged_tiles.values(), key=lambda x: x["file_name"])
    args.merged_raw_json.parent.mkdir(parents=True, exist_ok=True)
    args.merged_raw_json.write_text(json.dumps(merged_list, ensure_ascii=False, indent=2), encoding="utf-8")

    trunc_n = sum(bool(x.get("truncated")) for x in merged_list)
    non_empty_n = sum(len(x.get("objects", [])) > 0 for x in merged_list)
    print(f"[INFO] 合并切片数: {len(merged_list)} | 非空切片: {non_empty_n} | 截断切片: {trunc_n}")

    raw_records: list[dict] = []
    metric_crs = None
    for item in merged_list:
        tname = item["file_name"]
        info = tiles_meta.get(tname)
        if not info:
            continue
        gt = info["geotransform"]
        metric_crs = info.get("crs", "EPSG:32651")
        tile_size = int(info.get("tile_size", 1024))
        for obj in item.get("objects", []):
            x1, y1, x2, y2 = obj["bbox_2d"]
            border_margin = min(x1, y1, tile_size - x2, tile_size - y2)
            poly = bbox_to_polygon([x1, y1, x2, y2], gt)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.area <= 0:
                continue
            raw_records.append(
                {
                    "label": obj["label"],
                    "model": item.get("model", "ours_lora_v2"),
                    "tile_name": tname,
                    "flight_altitude": float(info.get("altitude_m", 115.0)),
                    "gsd_cm": float(info.get("gsd_cm", 5.0)),
                    "border_margin": float(border_margin),
                    "area_m2": round(float(poly.area), 3),
                    "geometry": poly,
                }
            )

    raw_cls = Counter(r["label"] for r in raw_records)
    print(f"[INFO] 地理空间 NMS 前: {len(raw_records)} 个框 {dict(raw_cls)}")

    kept_records = spatial_geo_nms(raw_records, args.geo_nms_iou)
    kept_cls = Counter(r["label"] for r in kept_records)
    print(f"[DONE] 地理空间 NMS 后: {len(kept_records)} 个框 {dict(kept_cls)} (去重 {len(raw_records)-len(kept_records)} 个)")

    crs = metric_crs or "EPSG:32651"
    gdf_m = gpd.GeoDataFrame(kept_records, geometry="geometry", crs=crs)
    gdf_wgs = gdf_m.to_crs("EPSG:4326")
    centroids_wgs = gdf_m.geometry.centroid.to_crs("EPSG:4326")
    gdf_wgs["lon"] = centroids_wgs.x.round(7)
    gdf_wgs["lat"] = centroids_wgs.y.round(7)

    args.output_geojson.parent.mkdir(parents=True, exist_ok=True)
    gdf_wgs.to_file(args.output_geojson, driver="GeoJSON")
    print(f"[DONE] 已导出全区地理矢量 -> {args.output_geojson} (EPSG:4326, {len(gdf_wgs)} 要素)")


def plot_full_overview(args: argparse.Namespace, eval_mod) -> None:
    dom_path = Path("data/raw_dom") / args.source_tif
    if not dom_path.exists() or not args.output_geojson.exists():
        print("[WARN] 缺少 DOM 或 GeoJSON，跳过总览图绘制。")
        return

    with rasterio.open(dom_path) as src:
        ds = 4
        h, w = src.height // ds, src.width // ds
        rgb = np.transpose(src.read([1, 2, 3], out_shape=(3, h, w)), (1, 2, 0))
        mask = src.read_masks(1, out_shape=(h, w))
        rgba = np.dstack([rgb, np.where(mask > 0, 255, 0).astype(np.uint8)])
        bounds = src.bounds
        crs_str = src.crs.to_string()
        extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    fig, ax = plt.subplots(figsize=(12, 11))
    ax.set_facecolor("#f5f7fa")
    ax.imshow(rgba, extent=extent, origin="upper")

    bldg_path = args.campus_gis_dir / "buildings.geojson"
    if bldg_path.exists():
        bldg = gpd.read_file(bldg_path).to_crs(crs_str)
        bldg.boundary.plot(ax=ax, color="#2c3e50", linewidth=0.9, alpha=0.75)

    water_path = args.campus_gis_dir / "water.geojson"
    if water_path.exists():
        water = gpd.read_file(water_path).to_crs(crs_str)
        water.plot(ax=ax, color="#3498db", linewidth=1.6, alpha=0.65)

    obs = gpd.read_file(args.output_geojson).to_crs(crs_str)
    eb = obs[obs["label"] == "电动车"]
    car = obs[obs["label"] == "汽车"]
    if len(eb):
        pts = eb.geometry.centroid
        ax.scatter(pts.x, pts.y, s=20, c="#ff8c00", edgecolors="white", linewidths=0.4, alpha=0.9, zorder=5)
    if len(car):
        car.plot(ax=ax, facecolor="none", edgecolor="#e74c3c", linewidth=1.6, zorder=6)
        cpts = car.geometry.centroid
        ax.scatter(cpts.x, cpts.y, s=26, c="#e74c3c", marker="s", edgecolors="white", linewidths=0.4, alpha=0.95, zorder=6)

    # Scale bar (100 m)
    x0 = bounds.left + 28
    y0 = bounds.bottom + 24
    ax.plot([x0, x0 + 100], [y0, y0], color="#111111", linewidth=3.5, zorder=10)
    ax.text(x0 + 50, y0 + 10, "100 m", ha="center", va="bottom", fontsize=10, fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.8, "pad": 2, "edgecolor": "none"})

    # North arrow
    nx, ny = bounds.right - 35, bounds.top - 75
    ax.annotate("N", xy=(nx, ny + 48), xytext=(nx, ny),
                ha="center", va="bottom", fontsize=13, fontweight="bold",
                arrowprops={"arrowstyle": "-|>", "color": "#111111", "lw": 2.2},
                bbox={"facecolor": "white", "alpha": 0.75, "pad": 2, "edgecolor": "none"})

    legend_handles = [
        Patch(facecolor="#ff8c00", edgecolor="white", label=f"电动车（VLM检出 {len(eb)} 处）"),
        Patch(facecolor="none", edgecolor="#e74c3c", linewidth=1.8, label=f"汽车（VLM检出 {len(car)} 处）"),
        Patch(facecolor="none", edgecolor="#2c3e50", linewidth=1.2, label="OSM 建筑轮廓"),
        Patch(facecolor="#3498db", edgecolor="#3498db", alpha=0.65, label="OSM 水系（樱桃河）"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=10, framealpha=0.9)
    ax.set_xlim(bounds.left, bounds.right)
    ax.set_ylim(bounds.bottom, bounds.top)
    ax.set_title(
        f"华东师范大学闵行校区东北片区全区 VLM 感知与空间 NMS 去重总览\n（共 160 张切片，去重后 {len(obs)} 个目标框，CRS: {crs_str}）",
        fontsize=13,
        pad=12,
    )
    ax.set_xlabel("Eastings (m)")
    ax.set_ylabel("Northings (m)")
    plt.tight_layout()
    args.plot_overview.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.plot_overview, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] 全区叠合总览图已保存至 {args.plot_overview}")


def main() -> None:
    args = parse_args()
    eval_mod = _load_eval_module()

    if args.merge_shards is not None and len(args.merge_shards) > 0:
        merge_and_export(args)
    elif args.plot_overview is not None and args.output_geojson.exists() and args.num_shards == 1 and args.merge_shards == []:
        plot_full_overview(args, eval_mod)
    else:
        run_shard_inference(args, eval_mod)

    if args.plot_overview is not None and args.merge_shards:
        plot_full_overview(args, eval_mod)


if __name__ == "__main__":
    main()
