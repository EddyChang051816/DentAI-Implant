# -*- coding: utf-8 -*-
# implant_tech.py
import cv2
import numpy as np
from ultralytics import YOLO

# ==== 使用者設定（請依你的路徑調整）====
MODEL_PATH = r"C:\Users\user\Downloads\im_GUI_2\last.pt"
model = YOLO(MODEL_PATH)

# === 過濾框/缺牙判斷參數 ===
WIDTH_MULT   = 1.5
HEIGHT_FRAC  = 2.0/3.0
AREA_FRAC    = 0.5
TARGET_CLASS_FOR_GAP = 0
GAP_THRESH   = 30

# 繪圖
COLOR_PATH  = (255, 0, 0)   # 藍色(BGR)
PATH_THICK  = 4


def fit_axes_info(bin_mask):
    """由二值遮罩擬合外接橢圓，回傳主/短軸資訊"""
    if bin_mask is None:
        return None
    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if len(cnt) < 5:
        return None

    (xc, yc), (ax_w, ax_h), ang_deg = cv2.fitEllipse(cnt)

    if ax_w >= ax_h:
        major_len, minor_len = ax_w, ax_h
        major_theta = np.deg2rad(ang_deg)
        minor_theta = np.deg2rad(ang_deg + 90.0)
    else:
        major_len, minor_len = ax_h, ax_w
        major_theta = np.deg2rad(ang_deg + 90.0)
        minor_theta = np.deg2rad(ang_deg)

    return {
        "center": (float(xc), float(yc)),
        "major_len": float(major_len),
        "minor_len": float(minor_len),
        "major_theta": float(major_theta),
        "minor_theta": float(minor_theta),
    }


def minor_endpoints(info):
    """回傳短軸兩端點與方向單位向量"""
    xc, yc = info["center"]
    half = info["minor_len"] / 2.0
    theta = info["minor_theta"]
    u = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    c = np.array([xc, yc], dtype=float)
    q1 = c - half * u
    q2 = c + half * u
    return q1, q2, u


def draw_path_line(vis, mid_point, direction, color, thickness=4, length=500):
    """由中點與方向向量畫一條長線（雙向延伸）"""
    vx, vy = float(direction[0]), float(direction[1])
    n = np.hypot(vx, vy)
    if n < 1e-6:
        return
    vx, vy = vx / n, vy / n
    p1 = (int(round(mid_point[0] - vx * length)), int(round(mid_point[1] - vy * length)))
    p2 = (int(round(mid_point[0] + vx * length)), int(round(mid_point[1] + vy * length)))
    cv2.line(vis, p1, p2, color, thickness, lineType=cv2.LINE_AA)


def run_implant_path(img_path):
    """
    回傳：orig_img, final_img（皆為 BGR）
    - orig_img：原圖
    - final_img：畫上最佳路徑的結果；若無法產生路徑則回傳 None
    """
    results = model(img_path, iou=0.4)
    if not results:
        return None, None

    res = results[0]
    H, W = res.orig_img.shape[:2]
    img_orig = res.orig_img.copy()
    img_pathline = res.orig_img.copy()

    boxes_obj = res.boxes
    masks_obj = getattr(res, "masks", None)
    if (boxes_obj is None) or (len(boxes_obj) == 0):
        return img_orig, None

    boxes = boxes_obj.xyxy.cpu().numpy().astype(int)
    clses = boxes_obj.cls.cpu().numpy().astype(int)
    masks_tensor = masks_obj.data.cpu().numpy() if (masks_obj is not None and masks_obj.data is not None) else None

    # 統計 GAP 類別平均寬高（幫助過濾）
    widths0  = [(x2 - x1) for (x1, y1, x2, y2), c in zip(boxes, clses) if c == TARGET_CLASS_FOR_GAP]
    heights0 = [(y2 - y1) for (x1, y1, x2, y2), c in zip(boxes, clses) if c == TARGET_CLASS_FOR_GAP]
    avg_w = float(np.mean(widths0)) if len(widths0) > 0 else 0.0
    avg_h = float(np.mean(heights0)) if len(heights0) > 0 else 0.0
    max_allowed_w = avg_w * WIDTH_MULT if avg_w > 0 else None

    # 遮罩面積過濾
    avg_area_native = 0.0
    if masks_tensor is not None and masks_tensor.shape[0] > 0:
        areas = [float(np.sum(m)) for m in masks_tensor]
        avg_area_native = float(np.mean(areas)) if len(areas) > 0 else 0.0
    min_area_native = avg_area_native * AREA_FRAC if avg_area_native > 0 else None

    kept = []
    for idx, (b, cid) in enumerate(zip(boxes, clses)):
        x1, y1, x2, y2 = b
        w = x2 - x1
        h = y2 - y1
        drop = False

        if cid == TARGET_CLASS_FOR_GAP:
            if (max_allowed_w is not None) and (w > max_allowed_w):
                drop = True
            if (avg_h > 0) and (h < avg_h * HEIGHT_FRAC):
                drop = True

        # 取出對應 box 區域的二值遮罩
        bin_mask = None
        if masks_tensor is not None and idx < masks_tensor.shape[0]:
            native_area = float(np.sum(masks_tensor[idx]))
            if (min_area_native is not None) and (native_area < min_area_native):
                drop = True
            m255 = (masks_tensor[idx].astype(np.uint8) * 255)
            m_resz = cv2.resize(m255, (W, H), interpolation=cv2.INTER_NEAREST)
            mask_box = np.zeros_like(m_resz)
            mask_box[y1:y2, x1:x2] = m_resz[y1:y2, x1:x2]
            _, bin_mask = cv2.threshold(mask_box, 127, 255, cv2.THRESH_BINARY)

        if drop:
            continue

        info = fit_axes_info(bin_mask) if bin_mask is not None else None
        if info:
            kept.append({
                'bbox': (x1, y1, x2, y2),
                'xc': (x1 + x2) / 2.0,
                'ellipse': info
            })

    # 至少需要左右兩個物件
    if len(kept) < 2:
        return img_orig, None

    kept.sort(key=lambda it: it['xc'])
    drew_any = False

    # 掃相鄰配對，判斷中間是否為缺牙並畫出最佳路徑
    for i in range(len(kept) - 1):
        L, R = kept[i], kept[i + 1]
        gap = R['bbox'][0] - L['bbox'][2]
        if gap <= GAP_THRESH or (L['ellipse'] is None) or (R['ellipse'] is None):
            continue

        eL, eR = L['ellipse'], R['ellipse']
        qL1, qL2, uL = minor_endpoints(eL)
        anchor_L = qL2 if qL2[0] >= qL1[0] else qL1
        qR1, qR2, uR = minor_endpoints(eR)
        anchor_R = qR1 if qR1[0] <= qR2[0] else qR2

        # 方向統一讓兩向量面向缺牙
        if uL[0] < 0:
            uL = -uL
        if uR[0] > 0:
            uR = -uR

        # 角平分概念：取 uL + uR 為路徑方向（若退化則改用兩端點連線）
        s = uL + uR
        s_norm = np.linalg.norm(s)
        if s_norm < 1e-6:
            v = np.array([anchor_R[0] - anchor_L[0], anchor_R[1] - anchor_L[1]], dtype=float)
            vn = np.linalg.norm(v)
            s = v / vn if vn > 1e-6 else np.array([1.0, 0.0])
        else:
            s = s / s_norm

        mid = ((anchor_L[0] + anchor_R[0]) / 2.0,
               (anchor_L[1] + anchor_R[1]) / 2.0)

        draw_path_line(img_pathline, mid, s, COLOR_PATH, thickness=PATH_THICK)
        drew_any = True

    if not drew_any:
        return img_orig, None

    return img_orig, img_pathline
