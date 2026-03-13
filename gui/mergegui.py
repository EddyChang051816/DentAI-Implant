import os
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk, ImageOps, ImageDraw
import cv2
import numpy as np
from ultralytics import YOLO

# ==== 視圖固定尺寸（可自行調整）====
VIEW_W = 1000
VIEW_H = 450

# ==== 使用者設定 ====
MODEL_PATH = r"C:\Users\USER\Desktop\implant path\SAVE_BASE2\v8s_run1\train\weights\last.pt"
model = YOLO(MODEL_PATH)

# === 過濾框/缺牙判斷參數 ===
WIDTH_MULT   = 1.5
HEIGHT_FRAC  = 2.0/3.0
AREA_FRAC    = 0.5
TARGET_CLASS_FOR_GAP = 0
GAP_THRESH   = 30

COLOR_PATH  = (255, 0, 0)   # 藍色(BGR)
PATH_THICK  = 4


# =============== 演算法函式 ===============
def fit_axes_info(bin_mask):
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
    xc, yc = info["center"]
    half = info["minor_len"] / 2.0
    theta = info["minor_theta"]
    u = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    c = np.array([xc, yc], dtype=float)
    q1 = c - half * u
    q2 = c + half * u
    return q1, q2, u

def draw_path_line(vis, mid_point, direction, color, thickness=4, length=500):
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
    回傳：orig_img, final_img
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

    widths0  = [(x2 - x1) for (x1, y1, x2, y2), c in zip(boxes, clses) if c == TARGET_CLASS_FOR_GAP]
    heights0 = [(y2 - y1) for (x1, y1, x2, y2), c in zip(boxes, clses) if c == TARGET_CLASS_FOR_GAP]
    avg_w = float(np.mean(widths0)) if len(widths0) > 0 else 0.0
    avg_h = float(np.mean(heights0)) if len(heights0) > 0 else 0.0
    max_allowed_w = avg_w * WIDTH_MULT if avg_w > 0 else None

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

    if len(kept) < 2:
        return img_orig, None

    kept.sort(key=lambda it: it['xc'])
    drew_any = False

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

        if uL[0] < 0:
            uL = -uL
        if uR[0] > 0:
            uR = -uR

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


# =============== 影像顯示工具（固定畫布、等比縮放置中） ===============
def pil_fit_to_box(pil_img, box_w=VIEW_W, box_h=VIEW_H, bg=(0, 0, 0)):
    """將 PIL 影像等比縮放到固定框，置中並以 bg 填充"""
    if pil_img is None:
        canvas = Image.new("RGB", (box_w, box_h), bg)
        return canvas
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    img = ImageOps.contain(pil_img, (box_w, box_h))  # 等比縮放至最接近尺寸
    canvas = Image.new("RGB", (box_w, box_h), bg)
    ox = (box_w - img.width) // 2
    oy = (box_h - img.height) // 2
    canvas.paste(img, (ox, oy))
    return canvas

def cv2_to_pil(cv_img):
    b, g, r = cv2.split(cv_img)
    return Image.fromarray(cv2.merge((r, g, b)))

def make_text_panel(text, box_w=VIEW_W, box_h=VIEW_H, fg=(255,255,0), bg=(0,0,0)):
    img = Image.new("RGB", (box_w, box_h), bg)
    draw = ImageDraw.Draw(img)
    # 簡易置中（粗略估算字寬，避免依賴字型檔）
    tw, th = draw.textlength(text), 24
    x = (box_w - tw) // 2
    y = (box_h - th) // 2
    draw.text((x, y), text, fill=fg)
    return img


# =============== GUI ===============
class ImplantGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("植牙輔助系統")
        # 視窗高度 = 控制列(約90) + 上下兩個視圖 + 邊距
        win_w = VIEW_W + 24
        win_h = 90 + VIEW_H * 2 + 48
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.resizable(False, False)  # 固定視窗大小

        # 控制列
        control_frame = tk.Frame(root)
        control_frame.pack(side=tk.TOP, fill=tk.X, pady=8)

        self.btn_select = tk.Button(control_frame, text="選擇圖片", command=self.select_file)
        self.btn_select.pack(side=tk.LEFT, padx=6)

        self.mode_var = tk.StringVar(value="植牙路徑")
        self.combo_mode = ttk.Combobox(control_frame, textvariable=self.mode_var, state="readonly", width=12)
        self.combo_mode["values"] = ["植牙路徑", "植體分析"]
        self.combo_mode.pack(side=tk.LEFT, padx=6)

        self.btn_run = tk.Button(control_frame, text="執行", command=self.update_views)
        self.btn_run.pack(side=tk.LEFT, padx=6)

        # 上下兩格（固定大小）
        view_frame = tk.Frame(root)
        view_frame.pack(fill=tk.BOTH, expand=False, padx=8, pady=(0,8))

        self.lbl_top = tk.Label(view_frame, width=VIEW_W, height=VIEW_H, bg="#000000")
        self.lbl_top.pack(padx=4, pady=4)

        self.lbl_bottom = tk.Label(view_frame, width=VIEW_W, height=VIEW_H, bg="#000000")
        self.lbl_bottom.pack(padx=4, pady=4)

        # Caption
        cap_frame = tk.Frame(root)
        cap_frame.pack(fill=tk.X, padx=12)
        self.cap_top = tk.Label(cap_frame, text="原圖", font=("Microsoft JhengHei", 12, "bold"))
        self.cap_top.pack(side=tk.LEFT)
        self.cap_bottom = tk.Label(cap_frame, text="最終結果", font=("Microsoft JhengHei", 12, "bold"))
        self.cap_bottom.pack(side=tk.RIGHT)

        self.img_path = None
        self.tkimg_top = None
        self.tkimg_bottom = None

        # 初始佔位
        self.show_message(self.lbl_top, "請選擇圖片")
        self.show_message(self.lbl_bottom, "請選擇模式並執行")

    def select_file(self):
        file = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg;*.jpeg;*.png;*.bmp;*.tif")]
        )
        if file:
            self.img_path = file
            self.show_placeholder()

    def update_views(self):
        if self.img_path is None:
            return
        mode = self.mode_var.get()

        # 上方固定顯示原圖
        try:
            pil_top = Image.open(self.img_path)
        except Exception:
            self.show_message(self.lbl_top, "讀檔失敗")
            return
        self.show_pil(pil_fit_to_box(pil_top), self.lbl_top, which="top")

        if mode == "植牙路徑":
            orig, final_img = run_implant_path(self.img_path)
            if final_img is not None:
                pil_bottom = cv2_to_pil(final_img)
                self.show_pil(pil_fit_to_box(pil_bottom), self.lbl_bottom, which="bottom")
            else:
                self.show_message(self.lbl_bottom, "未產生最佳路徑")
        elif mode == "植體分析":
            # 之後把分析結果影像替換進來即可
            self.show_message(self.lbl_bottom, "待分析結果")

    # ====== 顯示工具 ======
    def show_pil(self, pil_img, tk_label, which="top"):
        tk_img = ImageTk.PhotoImage(pil_img)
        tk_label.config(image=tk_img, text="")
        if which == "top":
            self.tkimg_top = tk_img
        else:
            self.tkimg_bottom = tk_img

    def show_message(self, tk_label, text, fg=(255,255,0)):
        img = make_text_panel(text, fg=fg)
        tk_img = ImageTk.PhotoImage(img)
        tk_label.config(image=tk_img, text="")
        # 維持引用，避免被 GC
        if tk_label is self.lbl_top:
            self.tkimg_top = tk_img
        else:
            self.tkimg_bottom = tk_img

    def show_placeholder(self):
        # 選圖片後還沒按「執行」時
        try:
            pil_top = Image.open(self.img_path)
            self.show_pil(pil_fit_to_box(pil_top), self.lbl_top, which="top")
        except Exception:
            self.show_message(self.lbl_top, "讀檔失敗")
        self.show_message(self.lbl_bottom, "請選擇模式並執行")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImplantGUI(root)
    root.mainloop()
