# UAV-VLM-Spatial: 基于多模态大模型 QLoRA 微调的低空无人机航拍小目标检测与地理空间反算

基于 **`Qwen2.5-VL-7B-Instruct` + `LLaMA-Factory` + `4-bit NF4 QLoRA` + `GDAL/Rasterio/GeoPandas`** 的低空无人机正射影像（DOM）极小目标检测、定量评测、全幅分片推理与 WGS84 地理矢量反算完整代码仓库。

![总体技术路线图](results/fig_tech_roadmap.png)

---

## 目录结构

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── qwen2_5_vl_4090_lora.yaml      # V1 基线 QLoRA 配置（RTX 4090 24GB，700×700，27 步）
│   ├── qwen2_5_vl_4090_lora_v2.yaml   # V2 高清均衡版 QLoRA 配置（RTX 4090 24GB，1036×1036，208 步）
│   └── qwen2_5_vl_5090_lora.yaml      # 进阶配置（RTX 5090 32GB，可解冻视觉编码器）
├── scripts/
│   ├── 01_tile_geotiff.py             # 模块 1：正射影像滑窗切片（1024×1024，重叠 0.2）与 GeoTransform 保留
│   ├── 02_convert_to_sharegpt.py      # 模块 2：航测先验提示构造、ShareGPT 转换与 80/20 划分
│   ├── 03_eval_and_compare.py         # 模块 3：网格对齐定量评测、截断正则抢救解析、同类 NMS 与三联对比图
│   ├── 04_pixel_to_geo.py             # 模块 4：GDAL 6 参数仿射反算 WGS84 (EPSG:4326) GeoJSON
│   └── 05_full_dom_inference.py       # 模块 5：双卡分片全幅 DOM 推理 + 跨切片双准则地理空间 NMS 去重
└── results/
    ├── fig_tech_roadmap.png           # 总体技术路线图
    ├── fig_metrics_summary.png        # 定量对比、网格对齐消融与分品类三联图
    ├── training_loss.png              # V2 训练损失收敛曲线
    ├── metrics_comparison.csv         # 总体定量评测指标
    └── metrics_per_class.csv          # 分品类（汽车 / 电动车）定量评测指标
```

> 注：原始正射影像（`.tif`）、切片图像（`.jpg`）和 LoRA 模型权重（`adapter_model.safetensors`，约 309 MB）体积较大，已通过 `.gitignore` 排除。

---

## 环境配置

```bash
conda create -n uav_vlm python=3.11 -y
conda activate uav_vlm

# 安装 PyTorch（按 CUDA 版本调整）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 安装 LLaMA-Factory
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory && pip install -e ".[torch,metrics]" && cd ..

# 安装其余依赖
pip install -r requirements.txt
```

---

## 五步复现流程

### 1. 正射影像滑窗切片与元数据保留
```bash
python scripts/01_tile_geotiff.py \
  --input_dir data/raw_dom \
  --output_dir data/tiles \
  --tile_size 1024 \
  --overlap 0.2 \
  --altitude_m 115 \
  --gsd_cm 5.0
```

### 2. 构造航测先验 ShareGPT 微调集
```bash
python scripts/02_convert_to_sharegpt.py \
  --ann_dir data/annotations \
  --meta_path data/tiles/tiles_metadata.json \
  --output_dir data/dataset_json \
  --classes 电动车,汽车 \
  --train_ratio 0.8 \
  --seed 42
```

### 3. 启动 4-bit NF4 QLoRA V2 高清微调（单卡 RTX 4090 24GB，峰值显存 ≈ 17.9 GB）
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0 \
llamafactory-cli train configs/qwen2_5_vl_4090_lora_v2.yaml
```
- 可训练参数：`80,740,352 / 8,372,907,008`（**0.9643%**）
- 训练时长：`17 分 45 秒`（8 epoch / 208 步），`train_loss`: `0.3333`（末段 step 205: `0.1745`）

### 4. 网格严格对齐评测与三联对比可视化
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/03_eval_and_compare.py \
  --test_json data/dataset_json/uav_test.json \
  --base_model Qwen/Qwen2.5-VL-7B-Instruct \
  --lora_path outputs/models/qwen2_5_vl_4090_lora_v2 \
  --output_dir outputs/eval_plots \
  --image_max_pixels 12845056 \
  --max_new_tokens 2048 \
  --repetition_penalty 1.05 \
  --nms_iou 0.5
```
> 仅需在 CPU 上复用 `base_predictions.json` / `lora_predictions.json` 复现指标与重绘图表时，追加 `--reuse_predictions` 即可。

### 5. GDAL 6 参数仿射反算与全幅 DOM 跨切片地理空间 NMS
```bash
# 5a. 测试集像素框反算至 WGS84 GeoJSON (239 要素)
python scripts/04_pixel_to_geo.py \
  --pred_json outputs/eval_plots/lora_predictions.json \
  --meta_path data/tiles/tiles_metadata.json \
  --output_geojson outputs/geojson/uav_detections.geojson

# 5b. 东北片区 160 张切片双卡分片并行推理与地理空间双准则去重 (1,449 -> 997 要素)
CUDA_VISIBLE_DEVICES=0 python scripts/05_full_dom_inference.py --num_shards 2 --shard_id 0 --shard_out outputs/eval_plots/northeast_shard_0.json
CUDA_VISIBLE_DEVICES=1 python scripts/05_full_dom_inference.py --num_shards 2 --shard_id 1 --shard_out outputs/eval_plots/northeast_shard_1.json
python scripts/05_full_dom_inference.py \
  --merge_shards outputs/eval_plots/northeast_shard_0.json outputs/eval_plots/northeast_shard_1.json \
  --geo_nms_iou 0.35 \
  --output_geojson outputs/geojson/northeast_vlm_obstacles.geojson
```

---

## 核心实验结果（36 张独立测试切片，410 个真实目标）

![定量对比与消融图](results/fig_metrics_summary.png)

### 总体定量对比

| 方法 | Acc@0.5 | mIoU | P@0.5 | R@0.5 | F1@0.5 | Count_MAE | Pred | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline Zero-shot（V1 旧解析） | 0.2535 | 0.2086 | 0.4124 | 0.0976 | 0.1578 | 8.2361 | 97 | 40 |
| LoRA V1（27 步, 700×700） | 0.3994 | 0.3805 | **0.6786** | 0.0463 | 0.0868 | 8.7917 | 28 | 19 |
| Baseline Zero-shot（V2 对齐 + NMS） | 0.3042 | 0.2687 | 0.3018 | 0.1244 | 0.1762 | 6.5833 | 169 | 51 |
| **Ours LoRA V2（未对齐 1008×1008 消融）** | 0.3881 | 0.3559 | 0.0644 | 0.0610 | 0.0627 | 6.4861 | 388 | 25 |
| **Ours LoRA V2（对齐 1036×1036 + NMS）** | **0.5703** | **0.5218** | 0.2803 | **0.1634** | **0.2065** | **3.9028** | **239** | **67** |

### 分品类对比（对齐 + NMS 0.5）

| 方法 | 类别 | P@0.5 | R@0.5 | F1@0.5 | TP | Pred | GT | Count_MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Zero-shot | 汽车 | 0.4819 | **0.4878** | **0.4848** | **40** | 83 | 82 | 2.1944 |
| **Ours LoRA V2** | 汽车 | **1.0000** | 0.3171 | 0.4815 | 26 | 26 | 82 | **1.5556** |
| Baseline Zero-shot | 电动车 | 0.1279 | 0.0335 | 0.0531 | 11 | 86 | 328 | 8.1111 |
| **Ours LoRA V2** | 电动车 | **0.1925** | **0.1250** | **0.1516** | **41** | **213** | 328 | **3.9722** |

### 关键发现：动态分辨率网格对齐（`1008×1008` vs `1036×1036`）

- LLaMA-Factory 在训练阶段实际将 `1024×1024` 切片经 `Qwen2VLImageProcessor`（默认 `longest_edge=12,845,056`）规整至 **`1036×1036`**，而 `qwen_vl_utils` 若传入 `max_pixels=1,048,576` 会将其缩小至 **`1008×1008`**。
- 仅 `2.70%` 的尺度偏差在图像右侧（`x=930`）即可引发约 `25.1 px` 的几何漂移，直接超过测试集中电动车 `24.0 px` 的平均宽度，令 IoU 跌至 0；严格对齐至 **`1036×1036`** 后，`F1@0.5` 由 `0.0627` 跃升至 **`0.2065`（3.29×）**，命中 TP 由 `25` 提升至 **`67`**。

---

## License

仅供课程学习与学术研究交流使用。
