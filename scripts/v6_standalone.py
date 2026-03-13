# -*- coding: utf-8 -*-
"""
Modified v5.py to align left/right border detection preprocessing with v3.py:
- Replaced apply_clahe_denoise with preprocess_high_noise_v1 in analyze_implant for enhanced preprocessing.
- Kept all other border detection logic (pick_lr_from_gradient_inward, clip_points_to_mask, etc.) unchanged.
- Main pipeline remains: YOLO seg -> crop/mask -> preprocess -> pick LR borders -> continuity filtering -> rasterize -> closing -> re-pick endpoints -> smoothing.
- Fixed Otsu bug retained from v5.py.
"""
import os
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from ultralytics import YOLO

import os

def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def _save_fig(path):
    import matplotlib.pyplot as plt
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()

def _save_points_npy(folder, name, arr):
    import numpy as np
    if arr is not None and len(arr) > 0:
        np.save(os.path.join(folder, name), arr)


# =========================
# Utility: slight mask edge soften
# =========================
def soften_mask_edge(mask: np.ndarray, iters: int = 1):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.erode(mask, ker, iterations=iters)

# =========================
# High-noise preprocessing (for rotated, axis-aligned gray crop)
# =========================
def preprocess_high_noise_v1(gray: np.ndarray,
                             mode: str = "medium",
                             use_nlm: bool = False):
    """
    高噪前處理（僅針對『轉正的灰階 crop』使用）：
    - 去除小顆粒噪點（中值）
    - 保邊降噪（雙邊）
    - 局部對比增強（CLAHE）
    - 橫向輕平滑（利於 gx）
    - 背景趨勢校正（Top-hat / Black-hat，自動選）
    mode: "light" / "medium" / "aggressive"
    """
    g = gray

    # 1) 先中值去鹽胡椒
    k_med = 3 if mode == "light" else (3 if mode == "medium" else 5)
    g = cv2.medianBlur(g, k_med)

    # 2) 雙邊濾波（保邊）
    if mode == "light":
        g = cv2.bilateralFilter(g, d=5, sigmaColor=35, sigmaSpace=35)
    elif mode == "medium":
        g = cv2.bilateralFilter(g, d=7, sigmaColor=50, sigmaSpace=50)
    else:  # aggressive
        g = cv2.bilateralFilter(g, d=9, sigmaColor=60, sigmaSpace=60)

    
    h = 5 if mode == "light" else (6 if mode == "medium" else 8)
    g = cv2.fastNlMeansDenoising(g, None, h=h, templateWindowSize=7, searchWindowSize=21)

    # 4) CLAHE（局部對比）
    clip = 1.8 if mode == "light" else (2.0 if mode == "medium" else 2.5)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8,8))
    g = clahe.apply(g)

    # 5) 背景趨勢校正（白/黑帽自動選）
    #    目標：抹掉大尺度亮/暗背景，讓邊緣更乾淨
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15) if mode!="aggressive" else (19,19))
    # 嘗試白帽（移除亮背景）
    white_hat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, se)
    # 嘗試黑帽（移除暗陰影）
    black_hat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se)
    # 自動挑對比更高的
    def contrast(x): return float(np.percentile(x, 95) - np.percentile(x, 5))
    g_wh = cv2.add(g, white_hat)
    g_bh = cv2.subtract(g, black_hat)
    g = g_wh if contrast(g_wh) >= contrast(g_bh) else g_bh

    # 6) 橫向輕平滑（抑制 gx 尖刺）
    g = cv2.GaussianBlur(g, (5,1), 0)
    return g

# =========================
# Optional CLAHE helper (kept for reference, not used in analyze_implant)
# =========================
def apply_clahe_denoise(gray, clip=2.0, tiles=(8, 8), use_bilateral=True):
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
    g = clahe.apply(gray)
    if use_bilateral:
        g = cv2.bilateralFilter(g, d=5, sigmaColor=40, sigmaSpace=40)
    else:
        g = cv2.GaussianBlur(g, (3, 3), 0)
    return g

# =========================
# Extract rotated patch by minAreaRect 4-point box
# =========================
def extract_rotated_patch(orig_img, box_pts):
    box_pts = box_pts.astype(np.float32)
    sorted_by_y = box_pts[np.argsort(box_pts[:, 1])]
    top2 = sorted_by_y[:2]
    bottom2 = sorted_by_y[2:]
    tl, tr = (top2[0], top2[1]) if top2[0][0] < top2[1][0] else (top2[1], top2[0])
    bl, br = (bottom2[0], bottom2[1]) if bottom2[0][0] < bottom2[1][0] else (bottom2[1], bottom2[0])
    ordered_box = np.array([tl, tr, br, bl], dtype=np.float32)
    W = int(np.linalg.norm(tr - tl))
    H = int(np.linalg.norm(bl - tl))
    dst_pts = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered_box, dst_pts)
    warped = cv2.warpPerspective(orig_img, M, (W, H))
    return warped, M

# =========================
# (Legacy) gradient scan (kept for reference)
# =========================
def detect_left_right(gray_img, gradient_thresh=3, safe_margin=2):
    H, W = gray_img.shape
    left_edge_points, right_edge_points = [], []
    sobel_x = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    edge_strength = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    edge_strength = gaussian_filter(edge_strength, sigma=1)
    for y in range(H):
        row_edge = edge_strength[y]
        x_min_safe, x_max_safe = 0 + safe_margin, W - 1 - safe_margin
        if x_max_safe <= x_min_safe:
            continue
        center_x = (x_min_safe + x_max_safe) // 2
        left_region = row_edge[x_min_safe:center_x][::-1]
        if len(left_region) > 3 and np.max(left_region) > gradient_thresh:
            left_offset = np.argmax(left_region)
            left_edge_points.append((center_x - left_offset, y))
        right_region = row_edge[center_x:x_max_safe]
        if len(right_region) > 3 and np.max(right_region) > gradient_thresh:
            right_offset = np.argmax(right_region)
            right_edge_points.append((center_x + right_offset, y))
    return np.array(left_edge_points), np.array(right_edge_points), edge_strength

# =========================
# Filter helpers
# =========================
def filter_near_border_points(points, mask, dist_thresh=10, image_edge_margin=10):
    if len(points) == 0:
        return np.empty((0, 2), dtype=int)
    H, W = mask.shape
    binary_mask = (mask > 0).astype(np.uint8)
    border = cv2.Canny(binary_mask * 255, 50, 150)
    dist_map = cv2.distanceTransform(1 - (border > 0).astype(np.uint8), distanceType=cv2.DIST_L2, maskSize=5)
    filtered = []
    for x, y in points:
        if x < image_edge_margin or x >= W - image_edge_margin:
            continue
        if y < image_edge_margin or y >= H - image_edge_margin:
            continue
        if y >= dist_map.shape[0] or x >= dist_map.shape[1]:
            continue
        if dist_map[y, x] >= dist_thresh:
            filtered.append((x, y))
    return np.array(filtered)

# =========================
# YOLOv8 segmentation & crop/warp
# =========================
def run_yolov8_seg_all_implants(image_path, model_path):
    model = YOLO(model_path)
    results = model(image_path)
    r = results[0]
    if r.masks is None or len(r.masks.data) == 0:
        print("❌ 沒有偵測到遮罩")
        return []
    orig = cv2.imread(image_path)
    H, W = orig.shape[:2]
    all_implants = []
    masks_raw = r.masks.data.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy()
    masks = [cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) for m in masks_raw]
    masks = np.array(masks, dtype=np.uint8)

    centers = []
    for m in masks:
        y, x = np.where(m > 0)
        cx = np.mean(x) if len(x) > 0 else 0
        cy = np.mean(y) if len(y) > 0 else 0
        centers.append([cx, cy])
    centers = np.array(centers)

    implant_ids = [i for i, c in enumerate(classes) if int(c) == 0]
    carrier_ids = [i for i, c in enumerate(classes) if int(c) == 2]

    pairing_map = {}
    if implant_ids and carrier_ids:
        D = cdist(centers[implant_ids], centers[carrier_ids])
        for ii, imp_idx in enumerate(implant_ids):
            closest_j = np.argmin(D[ii])
            pairing_map[imp_idx] = carrier_ids[closest_j]

    output_dir = os.path.dirname(image_path)
    os.makedirs(os.path.join(output_dir, "debug_patches"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "debug_masks"), exist_ok=True)

    for i, m in enumerate(masks):
        cls = int(classes[i])
        if cls != 0:
            continue
        mask = (m * 255).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"⚠️ 植牙 {i+1}：無有效輪廓")
            continue
        cnt = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect).astype(np.float32)

        crop_rot, M_rot = extract_rotated_patch(orig, box)
        mask_rot = cv2.warpPerspective(mask, M_rot, crop_rot.shape[1::-1], flags=cv2.INTER_NEAREST)
        all_implants.append({
            'orig': orig,
            'crop_rot': crop_rot,
            'mask_rot': mask_rot,
            'transform_rot': M_rot,
            'box': box,
            'offset': (0, 0)
        })

    return all_implants

# =========================
# Pick LR from gradient (inward narrow band)
# =========================
def pick_lr_from_gradient_inward(gray: np.ndarray, mask: np.ndarray, band_px: int = 5, estimate_polarity: bool = True):
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_strength = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    if estimate_polarity:
        gx_mid = sobel_x[mask > 0].mean()
        polarity = 1 if gx_mid >= 0 else -1
    else:
        polarity = 1

    H, W = gray.shape
    left_pts, right_pts = [], []
    for y in range(H):
        row_mask = mask[y]
        if np.sum(row_mask) == 0:
            continue
        xL, xR = np.where(row_mask > 0)[0][[0, -1]]
        if xR - xL < 2 * band_px:
            continue

        left_band = edge_strength[y, max(0, xL):min(W, xL + band_px + 1)]
        if len(left_band) > 1:
            peakL = np.argmax(left_band) + xL
            left_pts.append([peakL, y])

        right_band = edge_strength[y, max(0, xR - band_px):min(W, xR + 1)][::-1]
        if len(right_band) > 1:
            peakR = xR - np.argmax(right_band)
            right_pts.append([peakR, y])

    return np.array(left_pts), np.array(right_pts), sobel_x

# =========================
# Clip points to mask with y-margin
# =========================
def clip_points_to_mask(pts: np.ndarray, mask: np.ndarray, y_margin: int = 5):
    if pts.size == 0:
        return pts
    H, W = mask.shape
    filtered = []
    for x, y in pts:
        y_start = max(0, y - y_margin)
        y_end = min(H, y + y_margin + 1)
        if np.any(mask[y_start:y_end, int(x)] > 0):
            filtered.append([x, y])
    return np.array(filtered)

# =========================
# Enforce continuity from mid
# =========================
def enforce_continuity_from_mid(pts: np.ndarray, mask: np.ndarray, max_jump: int = 8, y_margin: int = 5):
    if len(pts) < 3:
        return pts
    pts_sorted = pts[np.argsort(pts[:, 1])]
    mid_y = len(pts_sorted) // 2
    filtered = [pts_sorted[mid_y]]
    # Upward
    for i in range(mid_y - 1, -1, -1):
        prev = filtered[0]
        curr = pts_sorted[i]
        if abs(curr[0] - prev[0]) <= max_jump and mask[int(curr[1]), int(curr[0])] > 0:
            filtered.insert(0, curr)
        else:
            break
    # Downward
    for i in range(mid_y + 1, len(pts_sorted)):
        prev = filtered[-1]
        curr = pts_sorted[i]
        if abs(curr[0] - prev[0]) <= max_jump and mask[int(curr[1]), int(curr[0])] > 0:
            filtered.append(curr)
        else:
            break
    return np.array(filtered)

# =========================
# Rasterize points to binary image
# =========================
def rasterize_points(pts: np.ndarray, shape: tuple, thickness: int = 1):
    if len(pts) < 2:
        return np.zeros(shape, dtype=np.uint8)
    img = np.zeros(shape, dtype=np.uint8)
    cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], False, 255, thickness)
    return img

# =========================
# Pick LR from binary (after closing)
# =========================
def pick_lr_from_binary(binary: np.ndarray, mask: np.ndarray):
    left_pts, right_pts = [], []
    H, W = binary.shape
    for y in range(H):
        row = binary[y]
        if np.sum(row) == 0:
            continue
        xL, xR = np.where(row > 0)[0][[0, -1]]
        if mask[y, xL] > 0:
            left_pts.append([xL, y])
        if mask[y, xR] > 0:
            right_pts.append([xR, y])
    return np.array(left_pts), np.array(right_pts)

# =========================
# Moving average smoothing
# =========================
def moving_average_curve(pts: np.ndarray, k: int = 7):
    if len(pts) < k:
        return pts
    padded = np.pad(pts[:, 0], (k//2, k//2), mode='edge')
    smoothed_x = np.convolve(padded, np.ones(k)/k, mode='valid')
    return np.column_stack([smoothed_x, pts[:, 1]]).astype(int)

# =========================
# Main analysis function
# =========================
def analyze_implant(gray_crop, gray_orig, mask, gray_mask, x_offset, y_offset, image_path, implant_index,
                    transform, box, clahe_clip=2.0, clahe_tiles=(8,8), use_bilateral=True,
                    closing_kernel=(3,3)):
    # Enhance with high-noise preprocessing (v3.py style)
    
    mask_safe = soften_mask_edge(mask, iters=1)
    gray_enh = preprocess_high_noise_v1(gray_crop, mode="medium", use_nlm=False)

    # Pick LR borders (inward band)
    left_pts, right_pts, sobel_x = pick_lr_from_gradient_inward(gray_enh, mask_safe, band_px=5, estimate_polarity=True)

    # Clip to mask & margin
    left_pts = clip_points_to_mask(left_pts, mask_safe, y_margin=5)
    right_pts = clip_points_to_mask(right_pts, mask_safe, y_margin=5)

    # Quick viz
    # Removed plt.imshow

    # Sort and continuity filter
    left_sorted = left_pts[np.argsort(left_pts[:, 1])] if len(left_pts) > 0 else left_pts
    right_sorted = right_pts[np.argsort(right_pts[:, 1])] if len(right_pts) > 0 else right_pts
    left_sorted = enforce_continuity_from_mid(left_sorted, mask=mask, max_jump=8, y_margin=5)
    right_sorted = enforce_continuity_from_mid(right_sorted, mask=mask, max_jump=8, y_margin=5)

    # Rasterize -> closing -> re-pick endpoints within mask
    if left_sorted.size > 0 or right_sorted.size > 0:
        lineL = rasterize_points(left_sorted, gray_enh.shape, thickness=1)
        lineR = rasterize_points(right_sorted, gray_enh.shape, thickness=1)
        line_img = cv2.bitwise_or(lineL, lineR)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, closing_kernel)
        line_closed = cv2.morphologyEx(line_img, cv2.MORPH_CLOSE, ker)
        line_closed = cv2.bitwise_and(line_closed, mask)
        L_after, R_after = pick_lr_from_binary(line_closed, mask=mask)
        if L_after.size >= left_sorted.size:
            left_sorted = L_after
        if R_after.size >= right_sorted.size:
            right_sorted = R_after
    else:
        line_closed = np.zeros_like(gray_enh)

    # Smooth curves
    left_smooth = moving_average_curve(left_sorted, k=7)
    right_smooth = moving_average_curve(right_sorted, k=7)

    # Visualization
    # Removed plt.imshow

    curve_img = cv2.cvtColor(gray_enh, cv2.COLOR_GRAY2BGR)
    if len(left_smooth) > 1:
        cv2.polylines(curve_img, [left_smooth.reshape(-1, 1, 2)], False, (255, 0, 255), 1)
    if len(right_smooth) > 1:
        cv2.polylines(curve_img, [right_smooth.reshape(-1, 1, 2)], False, (0, 255, 255), 1)

    # Fill region between curves
    binary_img = None
    if len(left_smooth) >= 2 and len(right_smooth) >= 2:
        polygon_points = np.concatenate([left_smooth, right_smooth[::-1]])
        polygon_points = polygon_points.reshape(-1, 1, 2).astype(np.int32)
        overlay = np.zeros_like(curve_img)
        cv2.fillPoly(overlay, [polygon_points], color=(0, 255, 0))
        curve_img = cv2.addWeighted(overlay, 0.5, curve_img, 0.5, 0)
        print(f"✅ 植牙 {implant_index + 1}：已填充曲線之間的區域（綠色，半透明）")

        filled_mask = np.zeros_like(gray_enh, dtype=np.uint8)
        cv2.fillPoly(filled_mask, [polygon_points], color=255)

        # Show filled mask
        # Removed plt.imshow

        # ROI-only Otsu (FIXED)
        gray_smoothed = cv2.GaussianBlur(gray_enh, (3, 3), 0)
        region_pixels = gray_smoothed[filled_mask > 0]
        if len(region_pixels) > 0:
            ret, _dst = cv2.threshold(region_pixels.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh_val = ret

            binary_img = np.zeros_like(gray_enh, dtype=np.uint8)
            sel = (filled_mask > 0)
            binary_img[sel] = np.where(gray_smoothed[sel] > thresh_val, 255, 0).astype(np.uint8)

            # Removed plt.imshow

            implant_body = np.where(binary_img > 0, gray_enh, 0)
            # Removed plt.imshow

            output_dir = os.path.dirname(image_path)
            binary_path = os.path.join(output_dir, f"binary_implant_{implant_index + 1}.png")
            cv2.imwrite(binary_path, binary_img)
            print(f"✅ 已儲存二值化圖像至 {binary_path}")

        else:
            print(f"⚠️ 植牙 {implant_index + 1}：填充區域無像素，無法計算")
    else:
        print(f"⚠️ 植牙 {implant_index + 1}：點數不足，無法填充區域或二值化")

    # Show filled result overlay
    # Removed plt.imshow

    return left_smooth, right_smooth, binary_img

# =========================
# Draw on original
# =========================
def draw_on_original(orig_img, left_smooth, right_smooth, thread_result, M_rot_crop, M_threads_rot):
    import numpy as np
    import cv2

    canvas = orig_img.copy()
    if thread_result is None:
        return canvas

    # ---------- helpers ----------
    def _as_list(x):
        if x is None: return []
        if isinstance(x, (list, tuple)): return list(x)
        if hasattr(x, "tolist"): return x.tolist()
        return []

    def _get_peaks(side_dict):
        # try common keys: peaks_x -> peaks -> xs
        for k in ("peaks_x", "peaks", "xs"):
            if k in side_dict:
                return _as_list(side_dict[k])
        return []

    def _get_y0y1(side_dict):
        # accept: 4-tuple (x0,x1,y0,y1) OR dict with y0,y1 OR 'y_range' (y0,y1)
        if "range" in side_dict:
            r = side_dict["range"]
            if isinstance(r, (list, tuple)) and len(r) >= 4:
                return float(r[2]), float(r[3])
        if "y_range" in side_dict:
            yr = side_dict["y_range"]
            if isinstance(yr, (list, tuple)) and len(yr) >= 2:
                return float(yr[0]), float(yr[1])
        y0 = side_dict.get("y0", None)
        y1 = side_dict.get("y1", None)
        if y0 is not None and y1 is not None:
            return float(y0), float(y1)
        # fallback
        return 0.0, 0.0

    # ---------- unpack result ----------
    upper = thread_result.get("upper", {}) if isinstance(thread_result, dict) else {}
    lower = thread_result.get("lower", {}) if isinstance(thread_result, dict) else {}

    upper_peaks = _get_peaks(upper)
    lower_peaks = _get_peaks(lower)
    uy0, uy1 = _get_y0y1(upper)
    ly0, ly1 = _get_y0y1(lower)

    min_len = min(len(upper_peaks), len(lower_peaks))
    if min_len == 0:
        # 沒有對應的峰列可畫，就直接回傳原圖
        return canvas

    # 逆矩陣（crop_rot -> orig）
    ok_inv, M_rot_crop_inv = cv2.invert(M_rot_crop)
    if ok_inv == 0:
        # 若奇異，仍嘗試使用回傳內容，但可能會不可見
        pass
    M_threads_rot_inv = cv2.invertAffineTransform(M_threads_rot)

    def threads_to_orig(x_threads: float, y_threads: float) -> np.ndarray:
        pt_threads = np.array([x_threads, y_threads, 1.0], dtype=np.float32)  # (3,)
        pt_crop = (M_threads_rot_inv @ pt_threads)[:2]                         # (2,)
        pt_crop_h = np.append(pt_crop, 1.0).astype(np.float32)                # (3,)
        num = (M_rot_crop_inv @ pt_crop_h)
        if num[2] == 0:
            return np.array([int(num[0]), int(num[1])], dtype=np.int32)
        return (num[:2] / num[2]).astype(np.int32)

    # 畫螺紋連線（上頂 → 下底），用較粗線確保清楚
    for i in range(min_len):
        x_u = float(upper_peaks[i])
        x_l = float(lower_peaks[i])

        pt_u_top = threads_to_orig(x_u, uy0)   # 上半部頂端 y
        pt_l_bot = threads_to_orig(x_l, ly1)   # 下半部底端 y

        cv2.line(canvas, tuple(pt_u_top), tuple(pt_l_bot), (0, 255, 255), 1)  # 黃色、粗 3

    return canvas


if __name__ == "__main__":
    import os
    import cv2
    from kmeans_lr_helper import kmeans_lr_lowest
    import bi_closed_open as bc  # 你提供的檔案：ensure_binary, keep_largest_component, fill_internal_holes

    model_path = r"C:\Users\user\Downloads\best.pt"
    image_path = r"C:\Users\USER\Downloads\1-37_a.jpg"
    output_dir = os.path.dirname(image_path)
    os.makedirs(output_dir, exist_ok=True)

    all_implants = run_yolov8_seg_all_implants(image_path, model_path)
    if not all_implants:
        print("❌ 無植體可分析")
        raise SystemExit(0)

    for i, imp in enumerate(all_implants):
        gray_crop = cv2.cvtColor(imp['crop_rot'], cv2.COLOR_BGR2GRAY)
        mask = imp['mask_rot'].astype(np.uint8)
        gray_orig = cv2.cvtColor(imp['orig'], cv2.COLOR_BGR2GRAY)
        x_offset, y_offset = imp['offset']
        transform = imp['transform_rot']  # M_rot_crop
        box = imp.get('box', None)
        gray_mask = np.where(mask > 0, gray_crop, 0).astype(np.uint8)

        step_dir = os.path.join(output_dir, f"impl_{i+1}_steps")
        _ensure_dir(step_dir)

        cv2.imwrite(os.path.join(step_dir, "s01_crop.png"), gray_crop)
        cv2.imwrite(os.path.join(step_dir, "s02_mask.png"), mask)


        # 執行植牙分析（返回 left/right smooth coords 和 binary_img）
        left_smooth, right_smooth, binary_img = analyze_implant(
            gray_crop, gray_orig, mask, gray_mask,
            x_offset, y_offset, image_path, i,
            transform, box,
            clahe_clip=2.0, clahe_tiles=(8,8), use_bilateral=True,
            closing_kernel=(3,3)
        )

        # 分析螺紋：binary_img → bi_closed_open → analyze_and_display_threads
        import find_threads
        if binary_img is not None:
    # === Step 5: 主體清洗三步（逐步存檔） ===
            bw = bc.ensure_binary(binary_img, threshold=None)
            cv2.imwrite(os.path.join(step_dir, "s13_bw.png"), bw)

            main = bc.keep_largest_component(bw)
            cv2.imwrite(os.path.join(step_dir, "s14_main_lcc.png"), main)

            filled = bc.fill_internal_holes(main)
            cv2.imwrite(os.path.join(step_dir, "s15_filled_holes.png"), filled)

            threads_input_path = os.path.join(output_dir, f"binary_for_threads_{i+1}.png")
            cv2.imwrite(threads_input_path, filled)
            cv2.imwrite(os.path.join(step_dir, "s16_threads_input.png"), filled)

            # === Step 6: 螺紋分析 ===
            thread_result = find_threads.analyze_and_display_threads(
                threads_input_path, output_dir=output_dir, implant_index=i + 1
            )
        else:
            thread_result = None


       # 在原圖上繪製並儲存
        if thread_result:
            orig_with_all = draw_on_original(
                imp['orig'], None, None,
                thread_result['result'], transform, thread_result['M_threads_rot']
            )


            # === Step 7: KMeans 最低點 + 可視化 ===
            gray_patch = cv2.cvtColor(imp['crop_rot'], cv2.COLOR_BGR2GRAY)
            mask_patch = imp['mask_rot'].astype(np.uint8)
            Minv = np.linalg.inv(transform)
            km_out = kmeans_lr_lowest(gray_patch, mask_patch, Minv=Minv)

            # 可選：把左右 edge-band + 聚類結果畫出來
            kb_vis_bgr = cv2.cvtColor(gray_patch, cv2.COLOR_GRAY2BGR)
            if 'left_lowest' in km_out and km_out['left_lowest'] is not None:
                lx, ly = map(int, km_out['left_lowest'])
                cv2.circle(kb_vis_bgr, (lx, ly), 5, (255,0,255), -1)
            if 'right_lowest' in km_out and km_out['right_lowest'] is not None:
                rx, ry = map(int, km_out['right_lowest'])
                cv2.circle(kb_vis_bgr, (rx, ry), 5, (0,255,255), -1)
            cv2.imwrite(os.path.join(step_dir, "s18_kmeans_bands.png"), kb_vis_bgr)

            # 在原圖上標記最低點
            if 'left_lowest_orig' in km_out and km_out['left_lowest_orig'] is not None:
                lx, ly = map(int, km_out['left_lowest_orig'])
                cv2.circle(orig_with_all, (lx, ly), 6, (255, 0, 255), -1)
            if 'right_lowest_orig' in km_out and km_out['right_lowest_orig'] is not None:
                rx, ry = map(int, km_out['right_lowest_orig'])
                cv2.circle(orig_with_all, (rx, ry), 6, (0, 255, 255), -1)

            # 連接左右最低點
            if 'left_lowest_orig' in km_out and km_out['left_lowest_orig'] is not None and 'right_lowest_orig' in km_out and km_out['right_lowest_orig'] is not None:
                left_pt = tuple(map(int, km_out['left_lowest_orig']))
                right_pt = tuple(map(int, km_out['right_lowest_orig']))
                cv2.line(orig_with_all, left_pt, right_pt, (0, 255, 0), 1)  # 綠色線，粗細1

            final_path = os.path.join(output_dir, f"original_with_edges_threads_{i+1}.png")
            cv2.imwrite(final_path, orig_with_all)
            cv2.imwrite(os.path.join(step_dir, "s19_final_overlay.png"), orig_with_all)