"""模块 1：正射影像滑窗切片并保留 GeoTransform 元数据。"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GeoTIFF 滑窗切片脚本")
    parser.add_argument("--input_dir", type=Path, default=Path("data/raw_dom"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/tiles"))
    parser.add_argument("--tile_size", type=int, default=1024)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--max_nodata_ratio", type=float, default=0.4)
    parser.add_argument("--altitude_m", type=float, default=80.0)
    parser.add_argument("--gsd_cm", type=float, default=2.1)
    parser.add_argument("--jpeg_quality", type=int, default=95)
    return parser.parse_args()


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """将 (C, H, W) 波段数组转为 uint8 (H, W, 3) RGB 图像。"""
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    elif arr.shape[0] > 3:
        arr = arr[:3]

    rgb = np.transpose(arr, (1, 2, 0))
    if rgb.dtype == np.uint8:
        return rgb

    rgb_f = rgb.astype(np.float32)
    max_val = float(np.max(rgb_f))
    if max_val > 255.0:
        scale = 65535.0 if max_val > 4095.0 else 4095.0
        rgb_f = (rgb_f / scale) * 255.0
    elif 0.0 < max_val <= 1.0:
        rgb_f = rgb_f * 255.0
    return np.clip(rgb_f, 0, 255).astype(np.uint8)


def _compute_nodata_ratio(rgb: np.ndarray, mask: np.ndarray | None) -> float:
    """计算无效像素（掩膜无效或纯黑背景）占比。"""
    black_mask = np.all(rgb == 0, axis=-1)
    if mask is not None:
        invalid_mask = (mask == 0) | black_mask
    else:
        invalid_mask = black_mask
    return float(np.mean(invalid_mask))


def tile_single_geotiff(
    tif_path: Path,
    output_dir: Path,
    tile_size: int,
    stride: int,
    max_nodata_ratio: float,
    altitude_m: float,
    gsd_cm: float,
    jpeg_quality: int,
) -> dict[str, dict]:
    """对单个 GeoTIFF 执行滑窗切片，返回切片元数据字典。"""
    tiles_meta: dict[str, dict] = {}
    img_stem = tif_path.stem

    with rasterio.open(tif_path) as src:
        band_count = min(3, src.count)
        band_indices = list(range(1, band_count + 1))
        crs_str = src.crs.to_string() if src.crs else "EPSG:4326"

        for row_off in range(0, src.height, stride):
            for col_off in range(0, src.width, stride):
                window = Window(col_off, row_off, tile_size, tile_size)
                data = src.read(band_indices, window=window, boundless=True, fill_value=0)
                mask = src.read_masks(1, window=window, boundless=True)
                rgb = _to_uint8_rgb(data)

                nodata_ratio = _compute_nodata_ratio(rgb, mask)
                if nodata_ratio > max_nodata_ratio:
                    continue

                tile_name = f"{img_stem}_{row_off}_{col_off}.jpg"
                tile_path = output_dir / tile_name
                Image.fromarray(rgb, mode="RGB").save(tile_path, quality=jpeg_quality)

                tile_gt = list(src.window_transform(window).to_gdal())
                tiles_meta[tile_name] = {
                    "file_name": tile_name,
                    "image_path": str(tile_path.as_posix()),
                    "source_tif": tif_path.name,
                    "col_off": col_off,
                    "row_off": row_off,
                    "tile_size": tile_size,
                    "geotransform": tile_gt,
                    "crs": crs_str,
                    "altitude_m": altitude_m,
                    "gsd_cm": gsd_cm,
                    "nodata_ratio": round(nodata_ratio, 4),
                }

    return tiles_meta


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(args.tile_size * (1.0 - args.overlap)))

    tif_files = sorted(
        list(args.input_dir.glob("*.tif")) + list(args.input_dir.glob("*.tiff"))
    )
    if not tif_files:
        print(f"[WARN] 未在 {args.input_dir} 中找到 .tif/.tiff 文件。")

    all_tiles: dict[str, dict] = {}
    for tif_path in tif_files:
        print(f"[INFO] 正在切片: {tif_path.name} (tile_size={args.tile_size}, stride={stride})")
        meta = tile_single_geotiff(
            tif_path=tif_path,
            output_dir=args.output_dir,
            tile_size=args.tile_size,
            stride=stride,
            max_nodata_ratio=args.max_nodata_ratio,
            altitude_m=args.altitude_m,
            gsd_cm=args.gsd_cm,
            jpeg_quality=args.jpeg_quality,
        )
        all_tiles.update(meta)
        print(f"[INFO] {tif_path.name} 生成有效切片 {len(meta)} 张")

    meta_path = args.output_dir / "tiles_metadata.json"
    payload = {
        "tile_size": args.tile_size,
        "overlap": args.overlap,
        "stride": stride,
        "tiles": all_tiles,
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 共生成 {len(all_tiles)} 张切片，元数据已保存至 {meta_path}")


if __name__ == "__main__":
    main()
