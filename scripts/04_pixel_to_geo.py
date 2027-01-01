"""模块 4：像素坐标反算 WGS84/CGCS2000 地理坐标并导出 GeoJSON。"""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="像素坐标转地理坐标 GeoJSON 脚本")
    parser.add_argument("--pred_json", type=Path, default=Path("outputs/eval_plots/lora_predictions.json"))
    parser.add_argument("--meta_path", type=Path, default=Path("data/tiles/tiles_metadata.json"))
    parser.add_argument("--output_geojson", type=Path, default=Path("outputs/geojson/uav_detections.geojson"))
    parser.add_argument("--target_crs", type=str, default="EPSG:4326")
    return parser.parse_args()


def pixel_to_geo(col: float, row: float, gt: list[float]) -> tuple[float, float]:
    """使用 GDAL 6 参数仿射变换矩阵将像素坐标 (col, row) 转为地理坐标。"""
    x_geo = gt[0] + col * gt[1] + row * gt[2]
    y_geo = gt[3] + col * gt[4] + row * gt[5]
    return x_geo, y_geo


def bbox_to_polygon(bbox: list[int], gt: list[float]) -> Polygon:
    """将像素框 [x1, y1, x2, y2] 的四个角点转换为地理多边形。"""
    x1, y1, x2, y2 = bbox
    corners = [
        pixel_to_geo(x1, y1, gt),
        pixel_to_geo(x2, y1, gt),
        pixel_to_geo(x2, y2, gt),
        pixel_to_geo(x1, y2, gt),
        pixel_to_geo(x1, y1, gt),
    ]
    return Polygon(corners)


def main() -> None:
    args = parse_args()
    args.output_geojson.parent.mkdir(parents=True, exist_ok=True)

    if not args.pred_json.exists():
        raise FileNotFoundError(f"未找到预测结果文件: {args.pred_json}")
    if not args.meta_path.exists():
        raise FileNotFoundError(f"未找到切片元数据文件: {args.meta_path}")

    preds = json.loads(args.pred_json.read_text(encoding="utf-8"))
    meta_payload = json.loads(args.meta_path.read_text(encoding="utf-8"))
    tiles_meta: dict[str, dict] = meta_payload.get("tiles", {})

    records_by_crs: dict[str, list[dict]] = {}
    for item in preds:
        tile_name = Path(item["image_path"]).name
        tile_info = tiles_meta.get(tile_name)
        if not tile_info:
            continue

        gt = tile_info["geotransform"]
        src_crs = tile_info.get("crs", "EPSG:4326")
        model_name = item.get("model", "ours_lora")
        altitude = tile_info.get("altitude_m", 80.0)
        gsd_cm = tile_info.get("gsd_cm", 2.1)

        for obj in item.get("objects", []):
            bbox = obj.get("bbox_2d")
            if not bbox or len(bbox) != 4:
                continue
            poly = bbox_to_polygon(bbox, gt)
            records_by_crs.setdefault(src_crs, []).append(
                {
                    "label": obj.get("label", "unknown"),
                    "model": model_name,
                    "flight_altitude": altitude,
                    "gsd_cm": gsd_cm,
                    "tile_name": tile_name,
                    "geometry": poly,
                }
            )

    if not records_by_crs:
        empty_gdf = gpd.GeoDataFrame(
            columns=["label", "model", "flight_altitude", "gsd_cm", "tile_name", "geometry"],
            geometry="geometry",
            crs=args.target_crs,
        )
        empty_gdf.to_file(args.output_geojson, driver="GeoJSON")
        print(f"[WARN] 没有可导出的目标框，已生成空 GeoJSON: {args.output_geojson}")
        return

    gdfs = []
    for src_crs, rows in records_by_crs.items():
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=src_crs)
        if src_crs != args.target_crs:
            gdf = gdf.to_crs(args.target_crs)
        gdfs.append(gdf)

    merged_gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), geometry="geometry", crs=args.target_crs)
    merged_gdf.to_file(args.output_geojson, driver="GeoJSON")
    print(f"[DONE] 已导出 {len(merged_gdf)} 个地理目标框至 {args.output_geojson} ({args.target_crs})")


if __name__ == "__main__":
    main()
