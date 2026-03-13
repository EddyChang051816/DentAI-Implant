# Modified find_bl_final_v1.py
# Removed all plt.imshow and cv2.imshow
# Removed unnecessary cv2.imwrite (for binary, gum, etc.)
# Added call to bi_closed_open.run to create corrected binary
# Modified analyze_implant to return {'left_smooth': left_smooth, 'right_smooth': right_smooth}
# Added logic to compute and draw edges and threads on original image
# Only save the final original_with_edges_threads.png
# Set output_dir=None for thread analysis to avoid saving intermediates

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

# Import other modules
from gingiva_binpatch import detect_gum_by_binary_rect, draw_gum_overlay_on_orig, _homography_pts
import bi_closed_open as bi_closed
import find_threads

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

    # Removed debug os.makedirs and saves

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
# Main analysis function (modified to return edges)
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

    # Removed visualizations

    # Fill region between curves (kept for binary)
    if len(left_smooth) >= 2 and len(right_smooth) >= 2:
        polygon_points = np.concatenate([left_smooth, right_smooth[::-1]])
        polygon_points = polygon_points.reshape(-1, 1, 2).astype(np.int32)
        print(f"✅ 植牙 {implant_index + 1}：已填充曲線之間的區域（綠色，半透明）")

        filled_mask = np.zeros_like(gray_enh, dtype=np.uint8)
        cv2.fillPoly(filled_mask, [polygon_points], color=255)

        # ROI-only Otsu (FIXED)
        gray_smoothed = cv2.GaussianBlur(gray_enh, (3, 3), 0)
        region_pixels = gray_smoothed[filled_mask > 0]
        if len(region_pixels) > 0:
            ret, _dst = cv2.threshold(region_pixels.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh_val = ret

            binary_img = np.zeros_like(gray_enh, dtype=np.uint8)
            sel = (filled_mask > 0)
            binary_img[sel] = np.where(gray_smoothed[sel] > thresh_val, 255, 0).astype(np.uint8)

            output_dir = os.path.dirname(image_path)
            binary_path = os.path.join(output_dir, f"binary_implant_{implant_index + 1}.png")
            cv2.imwrite(binary_path, binary_img)  # Keep this write for later processing
            print(f"✅ 已儲存二值化圖像至 {binary_path}")

        else:
            print(f"⚠️ 植牙 {implant_index + 1}：填充區域無像素，無法計算")
    else:
        print(f"⚠️ 植牙 {implant_index + 1}：點數不足，無法填充區域或二值化")

    # Removed filled result overlay

    return {'left_smooth': left_smooth, 'right_smooth': right_smooth}

# Affine transform for points
def transform_affine_points(pts, M, inverse=False):
    pts = np.array(pts, dtype=float)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)
    M = np.array(M, dtype=float)
    if M.shape == (2, 3):
        M3 = np.vstack((M, [0, 0, 1]))
    else:
        M3 = M
    if inverse:
        M3 = np.linalg.inv(M3)
    ones = np.ones((pts.shape[0], 1))
    ph = np.hstack((pts, ones))
    qh = ph @ M3.T
    q = qh[:, :2] / (qh[:, 2:3] + 1e-8)
    return q

if __name__ == "__main__":
    model_path = r"C:\Users\user\Downloads\best.pt"
    image_path = r"C:\Users\USER\Downloads\1-37_a.jpg"
    output_dir = os.path.dirname(image_path)
    os.makedirs(output_dir, exist_ok=True)

    all_implants = run_yolov8_seg_all_implants(image_path, model_path)
    if not all_implants:
        print("❌ 無植體可分析")
        raise SystemExit(0)

    orig_bgr = cv2.imread(image_path)

    for i, imp in enumerate(all_implants):
        gray_crop = cv2.cvtColor(imp['crop_rot'], cv2.COLOR_BGR2GRAY)
        mask = imp['mask_rot'].astype(np.uint8)
        gray_orig = cv2.cvtColor(imp['orig'], cv2.COLOR_BGR2GRAY)
        x_offset, y_offset = imp['offset']
        transform = imp['transform_rot']
        box = imp.get('box', None)
        gray_mask = np.where(mask > 0, gray_crop, 0).astype(np.uint8)

        # 牙齦分析 (kept but no save)
        if box is not None:
            gum_out = detect_gum_by_binary_rect(
                img_gray_or_bgr=imp['orig'],
                box_pts=box,
                thr=20,
                smooth_lr=5
            )
            print(f"[Implant {i+1}] gum-by-binary-rect: L/R rows = {len(gum_out['L_orig'])}/{len(gum_out['R_orig'])}")
        else:
            print(f"[Implant {i+1}] ⚠️ 沒有 box 四頂點，略過 gum-by-binary-rect")

        # Removed basic image displays

        # 執行植牙分析
        edges = analyze_implant(
            gray_crop, gray_orig, mask, gray_mask,
            x_offset, y_offset, image_path, i,
            transform, box,
            clahe_clip=2.0, clahe_tiles=(8,8), use_bilateral=True,
            closing_kernel=(3,3)
        )

        # Get binary_path from inside analyze_implant (assume it's saved)
        binary_path = os.path.join(output_dir, f"binary_implant_{i + 1}.png")
        corrected_path = os.path.join(output_dir, f"binary_implant_corrected_{i + 1}.png")
        bi_closed.run(binary_path, corrected_path, threshold=None)

        # 分析完成後才做螺紋分析
        if os.path.exists(corrected_path):
            print(f"\n=== 開始分析植牙 {i + 1} 的螺紋 ===")
            binary_corrected = cv2.imread(corrected_path, cv2.IMREAD_GRAYSCALE)
            thread_result = find_threads.analyze_and_display_threads_from_array(
                binary_corrected, 
                output_dir=None,  # No intermediates
                implant_index=i + 1
            )
        else:
            print(f"⚠️ 找不到修正後的二值化圖像: {corrected_path}")
            continue

        # Transform edges to orig
        left_smooth_crop = edges['left_smooth']
        right_smooth_crop = edges['right_smooth']
        left_smooth_orig = _homography_pts(left_smooth_crop[:, [0,1]], transform, inverse=True)
        right_smooth_orig = _homography_pts(right_smooth_crop[:, [0,1]], transform, inverse=True)

        # Draw edges
        if len(left_smooth_orig) > 1:
            cv2.polylines(orig_bgr, [left_smooth_orig.astype(int).reshape(-1,1,2)], isClosed=False, color=(255,0,255), thickness=2)
        if len(right_smooth_orig) > 1:
            cv2.polylines(orig_bgr, [right_smooth_orig.astype(int).reshape(-1,1,2)], isClosed=False, color=(255,255,0), thickness=2)

        # Transform threads to orig
        thread_lines_rot = thread_result['thread_lines']
        M_affine = thread_result['M_threads_rot']
        thread_lines_crop = []
        for p1, p2 in thread_lines_rot:
            p1_crop = transform_affine_points(p1, M_affine, inverse=True)[0]
            p2_crop = transform_affine_points(p2, M_affine, inverse=True)[0]
            thread_lines_crop.append((p1_crop, p2_crop))

        thread_lines_orig = []
        for p1_crop, p2_crop in thread_lines_crop:
            p1_orig = _homography_pts(np.array([p1_crop]), transform, inverse=True)[0]
            p2_orig = _homography_pts(np.array([p2_crop]), transform, inverse=True)[0]
            thread_lines_orig.append((p1_orig, p2_orig))

        # Draw threads
        for p1_orig, p2_orig in thread_lines_orig:
            cv2.line(orig_bgr, tuple(p1_orig.astype(int)), tuple(p2_orig.astype(int)), (0,255,255), 2)

    # Save the final image
    final_path = os.path.join(output_dir, "original_with_edges_threads.png")
    cv2.imwrite(final_path, orig_bgr)
    print(f"已儲存最終圖像至 {final_path}")