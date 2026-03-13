# bi_closed.py (modified to be importable and callable as a module)

# -*- coding: utf-8 -*-
import os
import cv2
import numpy as np
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def ensure_binary(img: np.ndarray, threshold: int | None = None) -> np.ndarray:
    """回傳單通道uint8二值(0/255)。threshold=None 則以>0 當前景。"""
    if img is None:
        raise ValueError("Input image is None")
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if threshold is None:
        _, bin_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY)
    else:
        _, bin_img = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)
    return bin_img

def keep_largest_component(bw255: np.ndarray) -> np.ndarray:
    """只保留最大連通元件，輸出0/255。"""
    bw01 = (bw255 > 0).astype('uint8')
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bw01, connectivity=8)
    if num <= 1:
        return bw255.copy()
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_label = 1 + np.argmax(areas)
    mask = (labels == keep_label).astype('uint8') * 255
    return mask

def fill_internal_holes(binary_mask: np.ndarray) -> np.ndarray:
    """填滿二值遮罩的內部黑洞洞(不改外輪廓)。"""
    mask = ensure_binary(binary_mask, threshold=None)
    flood = mask.copy()
    h, w = flood.shape
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, seedPoint=(0, 0), newVal=255)
    flood_inv = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(mask, flood_inv)
    _, filled = cv2.threshold(filled, 127, 255, cv2.THRESH_BINARY)
    return filled

def process_file(in_path: Path, out_path: Path, threshold: int | None, suffix: str):
    src = cv2.imread(str(in_path), cv2.IMREAD_UNCHANGED)
    if src is None:
        print(f"跳過：{in_path}（讀取失敗或不是圖片）")
        return

    # 1) 二值化（若 threshold=None 則視原圖>0為前景）
    bw = ensure_binary(src, threshold=threshold)
    # 2) 只保留最大主體
    main = keep_largest_component(bw)
    # 3) 填滿主體內部洞
    filled = fill_internal_holes(main)

    # 輸出路徑處理：out_path若是檔名->直接寫；若是資料夾->以原檔名+suffix輸出
    if out_path.suffix.lower() in IMG_EXTS:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_path = out_path
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        save_path = out_path / f"{in_path.stem}{suffix}{in_path.suffix}"

    ok = cv2.imwrite(str(save_path), filled)
    if ok:
        print(f"處理完成：{save_path}")
    else:
        print(f"寫檔失敗（可能是權限或路徑問題）：{save_path}")

def run(input_path, output_path, threshold: int | None = 128, suffix="-mainfilled"):
    """
    input_path: 檔案或資料夾
    output_path: 檔案路徑或資料夾
    threshold: 固定閾值；若給 None 表示輸入已是二值圖，直接以>0判定前景
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    if input_path.is_file():
        if input_path.suffix.lower() not in IMG_EXTS:
            print(f"跳過：{input_path}（不支援的副檔名）")
            return
        process_file(input_path, output_path, threshold, suffix)
    elif input_path.is_dir():
        imgs = [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if not imgs:
            print(f"資料夾內沒有支援的圖片：{input_path}")
            return
        for p in imgs:
            process_file(p, output_path, threshold, suffix)
    else:
        print(f"找不到輸入路徑：{input_path}")

# 移除原有的 __main__ 部分，讓它成為純模組
# 如果要測試，可以在其他檔案中 import bi_closed 並呼叫 bi_closed.run(...)