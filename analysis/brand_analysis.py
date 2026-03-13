"""
DentAI Implant — 品牌識別模組
gui/brand_analysis.py

純邏輯，不含任何 GUI 元件。
提供唯一對外接口：run_brand_analysis(img_path) -> (result_cv, rows)
  - result_cv : numpy BGR 圖，已畫上 ROI bounding box
  - rows       : list[dict]，每顆植體的分析結果，直接填入 utils 的表格
"""

import cv2
import numpy as np
import torch
import timm
from torchvision import transforms
from ultralytics import YOLO
from PIL import Image


# ───────────────────────────────────────────────────────────────────
#  ⚙️  模型路徑 — 改成你自己的路徑
# ───────────────────────────────────────────────────────────────────
DET_MODEL_PATH   = r"C:\Users\user\Desktop\GUI_AI\brand_models\orgyolo.pt"
SEG_MODEL_PATH   = r"C:\Users\user\Desktop\GUI_AI\brand_models\newyolo.pt"
CLASS_MODEL_PATH = r"C:\Users\user\Desktop\GUI_AI\brand_models\best_model.pth"


# ───────────────────────────────────────────────────────────────────
#  分類設定（與原始程式碼保持一致）
# ───────────────────────────────────────────────────────────────────
BRAND_CLASSES = ['3i', 'ITI', 'Xive']
STATE_CLASSES = ['emerged', 'healing_cap', 'prosthesis']
CLASS_COMBINATIONS = [
    f'{b}_{s}' for b in BRAND_CLASSES for s in STATE_CLASSES
]

MATERIAL_MAP = {
    '3i':   'Ti-6Al-4V ELI',
    'Xive': 'CP-Ti G4',
    'ITI':  'Ti-Zr',
}

BRAND_NORMALIZE = {'3i': '3i', 'iti': 'ITI', 'xive': 'Xive'}

TRANSFORM = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ───────────────────────────────────────────────────────────────────
#  BrandAnalyzer — 封裝三個模型的懶加載
# ───────────────────────────────────────────────────────────────────
class BrandAnalyzer:
    """
    單例模式，確保模型只載入一次。
    使用方式：BrandAnalyzer.get().analyze(img_path)
    """
    _instance = None

    @classmethod
    def get(cls) -> "BrandAnalyzer":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[BrandAnalyzer] 載入模型中（device={self.device}）...")

        self.det_model   = YOLO(DET_MODEL_PATH)
        self.seg_model   = YOLO(SEG_MODEL_PATH)

        self.class_model = timm.create_model(
            'efficientnet_b3', pretrained=False,
            num_classes=len(CLASS_COMBINATIONS)
        )
        self.class_model.load_state_dict(
            torch.load(CLASS_MODEL_PATH, map_location=self.device)
        )
        self.class_model = self.class_model.to(self.device)
        self.class_model.eval()

        print("[BrandAnalyzer] 模型載入完成。")

    # ── 偵測植體 ROI ────────────────────────────────────────────────
    def _detect(self, img_cv) -> list:
        """
        回傳 sorted list[(box_xyxy, conf)]，只保留 class=='p' 的框。
        """
        results = self.det_model(img_cv)
        boxes   = results[0].boxes
        xyxy    = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()
        conf_arr= boxes.conf.cpu().numpy()
        names   = self.det_model.names

        detections = [
            (box, conf)
            for box, cls_id, conf in zip(xyxy, cls_arr, conf_arr)
            if names[int(cls_id)] == 'p'
        ]
        # 依 x 座標由左到右排序
        return sorted(detections, key=lambda x: x[0][0])

    # ── 分類單一 ROI ─────────────────────────────────────────────────
    def _classify(self, roi_bgr) -> tuple[str, str]:
        """回傳 (brand, state)"""
        try:
            img_pil = Image.fromarray(
                cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
            tensor  = TRANSFORM(img_pil).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out      = self.class_model(tensor)
                pred_idx = torch.argmax(out, dim=1).item()
            pred_class = CLASS_COMBINATIONS[pred_idx]
            raw_brand, state = pred_class.split('_', 1)
            brand = BRAND_NORMALIZE.get(raw_brand.lower(), raw_brand)
            return brand, state
        except Exception as e:
            return "錯誤", str(e)

    # ── mask overlay（傳回疊加後的 BGR 圖）──────────────────────────
    def _mask_overlay(self, img_cv, detections: list) -> np.ndarray:
        """在圖上疊加 YOLOv8-seg 的 carrier mask（半透明藍色）。"""
        h, w = img_cv.shape[:2]
        seg_result = self.seg_model(img_cv)
        if seg_result[0].masks is None:
            return img_cv.copy()

        masks      = seg_result[0].masks.data.cpu().numpy()
        classes    = seg_result[0].boxes.cls.cpu().numpy()
        mask_names = self.seg_model.names
        overlay    = np.zeros_like(img_cv)

        for det, _ in detections:
            x1, y1, x2, y2 = map(int, det)
            for m, cls_id in zip(masks, classes):
                if mask_names[int(cls_id)] != "carrier":
                    continue
                m_resized = cv2.resize(
                    (m * 255).astype(np.uint8), (w, h),
                    interpolation=cv2.INTER_NEAREST)
                crop     = m_resized[y1:y2, x1:x2]
                crop_bin = (crop > 127).astype(np.uint8)
                if np.sum(crop_bin) == 0:
                    continue
                # 過濾小碎塊
                num_lbl, labels, stats, _ = \
                    cv2.connectedComponentsWithStats(crop_bin, connectivity=8)
                valid = np.zeros_like(crop_bin)
                for lbl in range(1, num_lbl):
                    if stats[lbl, cv2.CC_STAT_AREA] > 9000:
                        valid[labels == lbl] = 1
                if np.sum(valid) == 0:
                    continue
                roi_layer = np.zeros((y2-y1, x2-x1, 3), dtype=np.uint8)
                roi_layer[..., 0] = valid * 255   # 藍色 channel（BGR）
                overlay[y1:y2, x1:x2] = np.maximum(
                    overlay[y1:y2, x1:x2], roi_layer)

        return cv2.addWeighted(img_cv, 1, overlay, 0.5, 0.0)

    # ── ROI bounding box 疊加 ────────────────────────────────────────
    @staticmethod
    def _draw_roi_boxes(img_cv, detections: list) -> np.ndarray:
        out = img_cv.copy()
        for i, (det, _) in enumerate(detections):
            x1, y1, x2, y2 = map(int, det)
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 100, 0), 2)
            cv2.putText(out, f"NO.{i+1}",
                        (x1, max(y1 - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 100, 0), 2)
        return out

    # ── 主要對外方法 ─────────────────────────────────────────────────
    def analyze(self, img_path: str) -> tuple:
        """
        Parameters
        ----------
        img_path : str  PA 圖路徑

        Returns
        -------
        result_cv : np.ndarray  BGR，已畫 ROI + mask overlay
        rows      : list[dict]  表格資料
            每筆 dict 包含 keys:
            no, brand, state, material, condition, confidence
            （condition 留空，由骨喪失模組填入）
        """
        img_cv = cv2.imdecode(
            np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_cv is None:
            raise ValueError(f"無法讀取圖片：{img_path}")

        detections = self._detect(img_cv)

        rows = []
        for i, (det, conf) in enumerate(detections[:5]):
            x1, y1, x2, y2 = map(int, det)
            roi    = img_cv[y1:y2, x1:x2]
            brand, state = self._classify(roi)
            material     = MATERIAL_MAP.get(brand, "未知")
            rows.append({
                "no":         i + 1,
                "brand":      brand,
                "state":      state,
                "material":   material,
                "condition":  "—",           # 骨喪失模組填入
                "confidence": f"{conf:.0%}",
            })

        # 結果圖：mask overlay + ROI 框
        result_cv = self._mask_overlay(img_cv, detections)
        result_cv = self._draw_roi_boxes(result_cv, detections)

        return result_cv, rows


# ───────────────────────────────────────────────────────────────────
#  對外接口（utils.py 直接呼叫這個）
# ───────────────────────────────────────────────────────────────────
def run_brand_analysis(img_path: str) -> tuple:
    """
    utils.py 的呼叫點：
        result_cv, rows = run_brand_analysis(img_path)

    result_cv : np.ndarray BGR，傳給 _cv2_to_pixmap 顯示
    rows      : list[dict]，傳給 win.update_table(rows) 填入表格
    """
    return BrandAnalyzer.get().analyze(img_path)