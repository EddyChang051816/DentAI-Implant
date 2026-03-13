import cv2
import numpy as np
from sklearn.cluster import KMeans

__all__ = ["kmeans_lr_lowest"]

def _kmeans_on_side(gray_patch, mask_patch, side="left", band_ratio=0.12, n_clusters=2):
    H, W = gray_patch.shape[:2]
    band_w = max(2, int(W * band_ratio))
    if side == "left":
        x0, x1 = 0, min(band_w, W)
    else:
        x0, x1 = max(0, W - band_w), W

    roi = (mask_patch > 0).astype(np.uint8)[:, x0:x1]
    ys, xs = np.where(roi > 0)
    if len(ys) == 0:
        return [], None, (x0, x1)

    vals = gray_patch[:, x0:x1][ys, xs].astype(np.float32).reshape(-1, 1)
    coords = [(x + x0, y) for y, x in zip(ys, xs)]

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
    km.fit(vals)
    return coords, km.labels_, (x0, x1)

def _second_stage_on_small_group(coords, labels, gray_patch, mask_patch, side="left", band_ratio=0.12, n_clusters=2):
    if labels is None or not coords:
        return []
    
    # 第一次 KMeans 找出點數最少的群組
    counts = np.bincount(labels)
    small_gid = np.argmin(counts)
    idx = np.where(labels == small_gid)[0]
    small_group_coords = [coords[i] for i in idx]
    
    if len(small_group_coords) < 3:  # 確保有足夠的點進行第二次 KMeans
        return []
    
    # 提取最小群組的像素值
    vals = np.array([gray_patch[int(y), int(x)] for x, y in small_group_coords], dtype=np.float32).reshape(-1, 1)
    
    # 第二次 KMeans
    km2 = KMeans(n_clusters=n_clusters, n_init=10, random_state=0)
    km2.fit(vals)
    labels2 = km2.labels_
    
    # 計算每個群組的像素值均值，選出像素值最低的群組
    cluster_means = []
    for i in range(n_clusters):
        cluster_vals = vals[labels2 == i]
        if len(cluster_vals) > 0:
            cluster_means.append((i, np.mean(cluster_vals)))
        else:
            cluster_means.append((i, np.inf))  # 空群組給無限大均值
    lowest_pixel_cluster = min(cluster_means, key=lambda x: x[1])[0]
    
    # 選出像素值最低群組的座標
    lowest_pixel_coords = [small_group_coords[i] for i in np.where(labels2 == lowest_pixel_cluster)[0]]
    
    return lowest_pixel_coords if len(lowest_pixel_coords) >= 3 else []

def _lowest_point(points):
    return max(points, key=lambda p: p[1]) if points else None

def _warp_back(points, Minv):
    if not points:
        return []
    pts = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, Minv)
    return [(float(p[0][0]), float(p[0][1])) for p in out]

def kmeans_lr_lowest(gray_patch, mask_patch, Minv=None, band_ratio=0.12):
    """
    參數：
      gray_patch: 轉正後灰階 HxW
      mask_patch: 與 patch 對齊之 0/255 二值遮罩 HxW
      Minv: patch→原圖 的 3x3 逆矩陣（若你手上是 orig→patch 的 M，請先 np.linalg.inv(M)）
    回傳 dict：
      {
        'left_lowest_patch':  (x,y) or None,
        'right_lowest_patch': (x,y) or None,
        'left_lowest_orig':   (x,y) or None,
        'right_lowest_orig':  (x,y) or None
      }
    """
    mask_patch = (mask_patch > 0).astype(np.uint8)

    L_coords, L_labels, _ = _kmeans_on_side(gray_patch, mask_patch, side="left", band_ratio=band_ratio)
    L_small = _second_stage_on_small_group(L_coords, L_labels, gray_patch, mask_patch, side="left", band_ratio=band_ratio)
    L_lowest_patch = _lowest_point(L_small)

    R_coords, R_labels, _ = _kmeans_on_side(gray_patch, mask_patch, side="right", band_ratio=band_ratio)
    R_small = _second_stage_on_small_group(R_coords, R_labels, gray_patch, mask_patch, side="right", band_ratio=band_ratio)
    R_lowest_patch = _lowest_point(R_small)

    out = {
        "left_lowest_patch": L_lowest_patch,
        "right_lowest_patch": R_lowest_patch,
        "left_lowest_orig": None,
        "right_lowest_orig": None,
    }
    if Minv is not None:
        if L_lowest_patch:
            out["left_lowest_orig"] = _warp_back([L_lowest_patch], Minv)[0]
        if R_lowest_patch:
            out["right_lowest_orig"] = _warp_back([R_lowest_patch], Minv)[0]
    return out