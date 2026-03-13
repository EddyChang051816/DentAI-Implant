# Modified find_threads.py
# Removed all cv2.imshow calls
# Only save threads_connected_{implant_index}.png if output_dir is provided (but user will set to None)
# Added computation of thread_lines regardless of output_dir
# Returned 'thread_lines' in the dict

# v44.py (modified to be importable, callable as a module, and save all steps)

# -*- coding: utf-8 -*-
"""
Plan B (standalone, step-by-step visualization)
- Input: binary implant image (white=implant)
- Steps visualized & saved:
  1) rotated mask (long axis -> horizontal)
  2) half selection overlay (upper/lower line)
  3) per-column projection signal Sx with peaks
  4) peaks overlay on rotated mask
  5) extended peaks overlay with y-diff filtering (red dots)
  6) connected peaks (top of upper to bottom of lower)
"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ============== utils ==============

def ensure_binary(img, threshold=None):
    try:
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    except cv2.error:
        # 如果已經是灰階，就直接跳過
        pass

    if threshold is None:
        _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_OTSU)
    else:
        _, bw = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)

    return bw



def rotate_horizontal_by_mask(mask: np.ndarray):
    """
    Rotate so that the implant's long axis becomes horizontal (x-axis),
    and EXPAND the canvas so nothing is cropped.
    Returns: mask_rot, M (2x3), (x0, x1, y0, y1) bbox on rotated mask.
    """
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        h, w = mask.shape[:2]
        I = np.float32([[1,0,0],[0,1,0]])
        return mask.copy(), I, (0, w-1, 0, h-1)

    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), angle = rect

    # Make the long side horizontal
    rot_deg = angle if rw >= rh else angle + 90.0

    (h, w) = mask.shape[:2]
    # rotate around the image center
    M = cv2.getRotationMatrix2D((w/2.0, h/2.0), rot_deg, 1.0)

    # compute expanded canvas to avoid cropping
    cos = abs(M[0, 0]); sin = abs(M[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    # shift to center in the new canvas
    M[0, 2] += (new_w / 2.0) - (w / 2.0)
    M[1, 2] += (new_h / 2.0) - (h / 2.0)

    mask_rot = cv2.warpAffine(mask, M, (new_w, new_h),
                              flags=cv2.INTER_NEAREST, borderValue=0)

    ys2, xs2 = np.where(mask_rot > 0)
    x0, x1 = int(xs2.min()), int(xs2.max())
    y0, y1 = int(ys2.min()), int(ys2.max())
    return mask_rot, M, (x0, x1, y0, y1)

def gaussian1d(signal: np.ndarray, sigma: float) -> np.ndarray:
    if sigma is None or sigma <= 0:
        return signal.astype(np.float32)
    radius = max(int(3 * sigma), 1)
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-(x**2) / (2.0 * sigma * sigma))
    k /= np.sum(k)
    s = signal.astype(np.float32)
    pad = np.pad(s, (radius, radius), mode='reflect')
    return np.convolve(pad, k, mode='valid')

def estimate_pitch_autocorr(sig: np.ndarray, min_pitch: int, max_pitch: int) -> int:
    s = sig.astype(np.float32) - float(np.mean(sig))
    if len(s) < min_pitch * 3:
        return max((min_pitch + max_pitch)//2, 1)
    ac = np.correlate(s, s, mode='full'); ac = ac[len(s)-1:]
    ac[0] = 0
    lo, hi = int(min_pitch), min(len(ac)-1, int(max_pitch))
    if hi <= lo:
        return max((min_pitch + max_pitch)//2, 1)
    k = int(np.argmax(ac[lo:hi+1])) + lo
    return int(max(k, 1))

def find_peaks_simple(S: np.ndarray, min_distance: int, prominence_frac: float = 0.35) -> np.ndarray:
    S = S.astype(np.float32)
    if len(S) < 3:
        return np.array([], dtype=int)
    loc = np.where((S[1:-1] > S[:-2]) & (S[1:-1] > S[2:]))[0] + 1
    if loc.size == 0:
        return np.array([], dtype=int)
    thr = max(np.percentile(S, 90) * prominence_frac, 1e-3)
    loc = loc[S[loc] >= thr]
    if loc.size == 0:
        return np.array([], dtype=int)
    order = loc[np.argsort(S[loc])[::-1]]
    keep, taken = [], np.zeros(len(S), dtype=bool)
    for p in order:
        if taken[p]:
            continue
        keep.append(p)
        L, R = max(0, p - min_distance), min(len(S), p + min_distance + 1)
        taken[L:R] = True
    return np.array(sorted(keep), dtype=int)

def postprocess_peaks_by_gap(
    Sx_raw: np.ndarray,
    peaks_x_abs: np.ndarray,
    x0: int,
    min_gap: int = 15,
    max_gap: int = 35,
    mid_search_radius: int = 5
) -> np.ndarray:
    """
    規則：
      - 相鄰間距 < min_gap  -> 刪掉欄和較小者
      - 相鄰間距 > max_gap  -> 只在 (a,b) 的「中點±5px」範圍內尋找欄和最大的 x 來補點
        （若該範圍內找不到有效像素，就不補點）
    注意：
      - 使用未平滑欄和 Sx_raw（避免平滑影響大小比較）
      - 為避免極端情況久迴圈，增加 max_loops 上限
    """
    if peaks_x_abs is None or len(peaks_x_abs) == 0:
        return peaks_x_abs

    peaks = sorted(int(p) for p in peaks_x_abs.tolist())
    W = len(Sx_raw)

    def colsum_at_absx(absx: int) -> float:
        idx = absx - x0
        if 0 <= idx < W:
            return float(Sx_raw[idx])
        return -1e9  # 越界給極小

    # 迴圈上限：和寬度/點數成比例，避免卡住
    max_loops = 2 * max(1, len(peaks)) + max(1, W // max(1, min_gap))
    loops = 0

    changed = True
    while changed and len(peaks) >= 1 and loops < max_loops:
        loops += 1
        changed = False
        if len(peaks) == 1:
            break

        i = 0
        while i < len(peaks) - 1:
            a, b = peaks[i], peaks[i+1]
            gap = b - a

            if gap < min_gap:
                # 刪掉欄和較小者
                sa = colsum_at_absx(a)
                sb = colsum_at_absx(b)
                if sa <= sb:
                    del peaks[i]
                else:
                    del peaks[i+1]
                changed = True
                continue  # 刪完再檢查新的相鄰

            elif gap > max_gap:
                # 只在中點±mid_search_radius範圍內找最大欄和
                mid = (a + b) // 2
                L = max(mid - mid_search_radius, a + 1, x0)
                R = min(mid + mid_search_radius, b - 1, x0 + W - 1)

                best_x = None
                best_s = -1e9
                if L <= R:
                    Lidx, Ridx = L - x0, R - x0
                    seg = Sx_raw[Lidx:Ridx + 1]
                    if seg.size > 0:
                        k_rel = int(np.argmax(seg))
                        cand_x = L + k_rel
                        if a < cand_x < b:
                            best_x = cand_x
                            best_s = colsum_at_absx(cand_x)

                if best_x is not None:
                    peaks.insert(i + 1, int(best_x))
                    changed = True
                    i += 1
                    continue
                else:
                    # 找不到合適的新點就不補（維持間距過大），避免無限循環
                    i += 1
            else:
                i += 1

    return np.array(peaks, dtype=int)

# ============== core ==============

def planB_from_binary(binary_implant: np.ndarray, half: str = "both",
                      smooth_sigma: float = 2.0, min_pitch: int = 6, max_pitch: int = 30,
                      prominence_frac: float = 0.35):
    bin_img = ensure_binary(binary_implant)
    mask_rot, M, (x0, x1, y0, y1) = rotate_horizontal_by_mask(bin_img)

    base_bgr = cv2.cvtColor(mask_rot, cv2.COLOR_GRAY2BGR)

    def _one_half(_roi_mask, _x0, _x1, _y0, _y1):
        Sx = _roi_mask.sum(axis=0).astype(np.float32)
        Sx_s = gaussian1d(Sx, smooth_sigma)
        d0 = estimate_pitch_autocorr(Sx_s, min_pitch=min_pitch, max_pitch=max_pitch)
        min_distance = max(int(0.7*d0), 1)
        peaks_local = find_peaks_simple(Sx_s, min_distance=min_distance, prominence_frac=prominence_frac)
        peaks_x = peaks_local + _x0

        # Filter peaks based on y-coordinate difference between peak and extended points
        filtered_peaks_x = []
        extension = 10
        for px in peaks_x:
            local_idx = px - _x0
            if local_idx < 0 or local_idx >= _roi_mask.shape[1]:
                continue
            # Calculate y-diff for peak point
            ys_peak = np.where(_roi_mask[:, local_idx] > 0)[0]
            if len(ys_peak) == 0:
                continue
            y_diff_peak = ys_peak.max() - ys_peak.min()

            # Calculate y-diff for left extension (px - 10)
            left_x = max(px - extension, _x0)
            left_idx = left_x - _x0
            y_diff_left = 0
            if left_idx >= 0 and left_idx < _roi_mask.shape[1]:
                ys_left = np.where(_roi_mask[:, left_idx] > 0)[0]
                if len(ys_left) > 0:
                    y_diff_left = ys_left.max() - ys_left.min()

            # Calculate y-diff for right extension (px + 10)
            right_x = min(px + extension, _x1)
            right_idx = right_x - _x0
            y_diff_right = 0
            if right_idx >= 0 and right_idx < _roi_mask.shape[1]:
                ys_right = np.where(_roi_mask[:, right_idx] > 0)[0]
                if len(ys_right) > 0:
                    y_diff_right = ys_right.max() - ys_right.min()

            # Keep peak if |y_diff_peak - y_diff_left| >= 5 and |y_diff_peak - y_diff_right| >= 5
            if abs(y_diff_peak - y_diff_left) >= 2 and abs(y_diff_peak - y_diff_right) >= 2:
                filtered_peaks_x.append(px)

        filtered_peaks_x = np.array(filtered_peaks_x, dtype=int)

        # Calculate maximum peak value
        max_peak_value = 0.0
        if len(filtered_peaks_x) > 0:
            peak_indices = filtered_peaks_x - _x0
            valid_indices = peak_indices[(peak_indices >= 0) & (peak_indices < len(Sx_s))]
            if len(valid_indices) > 0:
                max_peak_value = float(np.max(Sx_s[valid_indices]))

        filtered_peaks_x = postprocess_peaks_by_gap(Sx, filtered_peaks_x, _x0,
                                              min_gap=15, max_gap=35)

        # Original peaks overlay (yellow)
        overlay = base_bgr.copy()
        for x in filtered_peaks_x:
            cv2.line(overlay, (int(x), _y0), (int(x), _y1), (0,255,255), 3)

        # Extended overlay with red dots for non-zero columns
        extended_overlay = base_bgr.copy()
        for px in filtered_peaks_x:
            left = max(px - 10, _x0)
            right = min(px + 10, _x1)
            for ex in range(left, right + 1):
                local_idx = ex - _x0
                if local_idx >= 0 and local_idx < _roi_mask.shape[1]:
                    ys = np.where(_roi_mask[:, local_idx] > 0)[0]
                    if len(ys) > 0:
                        y_min = _y0 + ys.min()
                        y_max = _y0 + ys.max()
                        cv2.circle(extended_overlay, (int(ex), y_min), 2, (0, 0, 255), -1)
                        cv2.circle(extended_overlay, (int(ex), y_max), 2, (0, 0, 255), -1)

        return {
            'peaks_x': filtered_peaks_x,
            'overlay': overlay,
            'extended_overlay': extended_overlay,
            'Sx': Sx_s,
            'Sx_x': np.arange(_x0, _x1 + 1),
            'max_peak_value': max_peak_value,
            'range': (_x0, _x1, _y0, _y1)
        }

    # Half split (horizontal line)
    y_split = y0 + (y1 - y0) // 2
    half_bgr = base_bgr.copy()
    cv2.line(half_bgr, (x0, y_split), (x1, y_split), (255, 0, 0), 3)

    if half == "upper":
        roi_up = mask_rot[y0:y_split if y_split > y0 else y0 + 1, x0:x1 + 1]
        up = _one_half(roi_up, x0, x1, y0, max(y_split, y0 + 1))
        return {'rotated_bgr': base_bgr, 'half_overlay_bgr': half_bgr, 'upper': up, 'lower': None, 'M': M}
    elif half == "lower":
        roi_lo = mask_rot[y_split:y1 + 1, x0:x1 + 1]
        lo = _one_half(roi_lo, x0, x1, y_split, y1)
        return {'rotated_bgr': base_bgr, 'half_overlay_bgr': half_bgr, 'upper': None, 'lower': lo, 'M': M}
    else:  # both
        roi_up = mask_rot[y0:y_split if y_split>y0 else y0+1, x0:x1+1]
        roi_lo = mask_rot[y_split:y1+1, x0:x1+1]
        up = _one_half(roi_up, x0, x1, y0, max(y_split, y0+1))
        lo = _one_half(roi_lo, x0, x1, y_split, y1)
        comb = base_bgr.copy()
        for x in up['peaks_x']:
            cv2.line(comb, (int(x), y0), (int(x), max(y_split, y0+1)), (0,255,255), 3)
        for x in lo['peaks_x']:
            cv2.line(comb, (int(x), y_split), (int(x), y1), (0,200,0), 3)

        # Combined extended overlay with red dots
        comb_extended = base_bgr.copy()
        for px in up['peaks_x']:
            left = max(px - 10, x0)
            right = min(px + 10, x1)
            for ex in range(left, right + 1):
                local_idx = ex - x0
                if local_idx >= 0 and local_idx < roi_up.shape[1]:
                    ys = np.where(roi_up[:, local_idx] > 0)[0]
                    if len(ys) > 0:
                        y_min = y0 + ys.min()
                        y_max = y0 + ys.max()
                        cv2.circle(comb_extended, (int(ex), y_min), 2, (0, 0, 255), -1)
                        cv2.circle(comb_extended, (int(ex), y_max), 2, (0, 0, 255), -1)
        for px in lo['peaks_x']:
            left = max(px - 10, x0)
            right = min(px + 10, x1)
            for ex in range(left, right + 1):
                local_idx = ex - x0
                if local_idx >= 0 and local_idx < roi_lo.shape[1]:
                    ys = np.where(roi_lo[:, local_idx] > 0)[0]
                    if len(ys) > 0:
                        y_min = y_split + ys.min()
                        y_max = y_split + ys.max()
                        cv2.circle(comb_extended, (int(ex), y_min), 2, (0, 0, 255), -1)
                        cv2.circle(comb_extended, (int(ex), y_max), 2, (0, 0, 255), -1)

        # Connect top of upper peak → bottom of lower peak (上頂→下底)
        connected_overlay = comb_extended.copy()  # 保留紅點底圖

        upper_peaks = up['peaks_x']
        lower_peaks = lo['peaks_x']
        upper_sorted = sorted(upper_peaks)   # 左→右
        lower_sorted = sorted(lower_peaks)   # 左→右
        min_len = min(len(upper_sorted), len(lower_sorted))

        for i in range(min_len):
            x_u = upper_sorted[i]
            x_l = lower_sorted[i]

            # 上半部：取峰點所在 column 的頂端 y
            local_idx_u = x_u - x0
            if 0 <= local_idx_u < roi_up.shape[1]:
                ys_u = np.where(roi_up[:, local_idx_u] > 0)[0]
                if ys_u.size == 0:
                    continue
                y_u_top = y0 + int(ys_u.min())
            else:
                continue

            # 下半部：取峰點所在 column 的底端 y
            local_idx_l = x_l - x0
            if 0 <= local_idx_l < roi_lo.shape[1]:
                ys_l = np.where(roi_lo[:, local_idx_l] > 0)[0]
                if ys_l.size == 0:
                    continue
                y_l_bot = y_split + int(ys_l.max())
            else:
                continue

            # 連接「上頂 ↔ 下底」
            cv2.line(connected_overlay, (int(x_u), y_u_top), (int(x_l), y_l_bot), (0, 255, 255), 3)

        return {'rotated_bgr': base_bgr, 'half_overlay_bgr': half_bgr,
                'upper': up, 'lower': lo, 'combined_overlay_bgr': comb,
                'combined_extended_overlay_bgr': comb_extended,
                'connected_overlay_bgr': connected_overlay, 'M': M}

# ============== helpers for GUI ==============

def render_signal_image(xs: np.ndarray, Sx: np.ndarray, peaks_x: np.ndarray, x0: int, x1: int, h: int = 220) -> np.ndarray:
    """Render 1D signal to an image for cv2.imshow (no matplotlib needed)."""
    if Sx.size == 0:
        return np.full((h, max(1, x1-x0+1), 3), 240, np.uint8)
    sig = Sx.astype(np.float32)
    m, M = float(sig.min()), float(sig.max())
    if M - m < 1e-6:
        M = m + 1.0
    # normalize to [0,1]
    y = (sig - m) / (M - m)
    W = len(sig)
    H = h
    img = np.full((H, W, 3), 255, np.uint8)
    # draw polyline
    ys_pix = (H-10 - y*(H-20)).astype(int)
    for i in range(1, W):
        cv2.line(img, (i-1, int(ys_pix[i-1])), (i, int(ys_pix[i])), (40, 40, 40), 3)
    # axes
    cv2.rectangle(img, (0, 0), (W-1, H-1), (200,200,200), 3)
    # peaks (orange)
    for px in peaks_x:
        i = int(px - x0)
        if 0 <= i < W:
            cv2.line(img, (i, 0), (i, H-1), (0,165,255), 3)
    # legend text
    cv2.putText(img, f"range x:[{x0},{x1}]", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60,60,60), 1, cv2.LINE_AA)
    return img

# 修改：從檔案讀取並分析
def analyze_and_display_threads(binary_img_path, output_dir=None, implant_index=1):
    """
    讀取二值化圖片，分析螺紋，並顯示所有過程圖片
    """
    # 讀取圖片
    binary_img = cv2.imread(binary_img_path, cv2.IMREAD_GRAYSCALE)
    if binary_img is None:
        print(f"無法讀取圖片: {binary_img_path}")
        return None
        
    return analyze_and_display_threads_from_array(binary_img, output_dir, implant_index)

# 修改：從 array 直接分析，並儲存每一步
def analyze_and_display_threads_from_array(binary_img, output_dir=None, implant_index=1):
    # 確保輸出目錄
    if output_dir:
        step_dir = os.path.join(output_dir, f"impl_{implant_index}_steps")
        os.makedirs(step_dir, exist_ok=True)
    
    # 分析螺紋
    out = planB_from_binary(
        binary_img, half="both",
        smooth_sigma=2.0, min_pitch=6, max_pitch=30,
        prominence_frac=0.35
    )
    
    # 儲存每一步結果 (只儲存最後一個，如果 output_dir 提供)
    if output_dir:
        # 只儲存最後一個
        threads_path = os.path.join(output_dir, f"threads_connected_{implant_index}.png")
        cv2.imwrite(threads_path, out['connected_overlay_bgr'])
        print(f"已儲存螺紋連接圖像至 {threads_path}")
    
    # 計算螺紋數量
    upper_peaks = out['upper']['peaks_x'] if out['upper'] else []
    lower_peaks = out['lower']['peaks_x'] if out['lower'] else []
    upper_count = len(upper_peaks)
    lower_count = len(lower_peaks)
    total_threads = upper_count + lower_count
    
    print(f"植牙 {implant_index} 螺紋數量: 上半部 {upper_count}, 下半部 {lower_count}, 總計 {total_threads}")

    # Compute thread_lines
    thread_lines = []
    if 'upper' in out and out['upper'] and 'lower' in out and out['lower']:
        mask_rot = out['rotated_bgr'][:,:,0]
        x0, x1 = out['upper']['range'][0], out['upper']['range'][1]
        y_split = out['lower']['range'][2]  # lower's _y0
        upper_sorted = sorted(out['upper']['peaks_x'])
        lower_sorted = sorted(out['lower']['peaks_x'])
        min_len = min(len(upper_sorted), len(lower_sorted))
        for i in range(min_len):
            x_u = upper_sorted[i]
            local_idx_u = x_u - x0
            ys_u = np.where(mask_rot[out['upper']['range'][2]:out['upper']['range'][3], local_idx_u] > 0)[0]
            if ys_u.size == 0:
                continue
            y_u_top = out['upper']['range'][2] + ys_u.min()
            x_l = lower_sorted[i]
            local_idx_l = x_l - x0
            ys_l = np.where(mask_rot[out['lower']['range'][2]:out['lower']['range'][3], local_idx_l] > 0)[0]
            if ys_l.size == 0:
                continue
            y_l_bot = out['lower']['range'][2] + ys_l.max()
            thread_lines.append(((x_u, y_u_top), (x_l, y_l_bot)))
    
    return {
        'upper_count': upper_count,
        'lower_count': lower_count, 
        'total_threads': total_threads,
        'result': out,
        'M_threads_rot': out['M'],
        'thread_lines': thread_lines  # Added
    }