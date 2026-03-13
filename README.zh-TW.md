# 🦷 DentAI Implant

**繁體中文 | [English](README.md)**

> AI 驅動的牙科植體分析系統 — 整合 YOLOv8 分割、植體品牌辨識、骨喪失量化、螺紋偵測及植牙路徑評估，適用於根尖片（Periapical Radiograph）影像分析。

---

## 專案概述

DentAI Implant 是一套模組化的電腦視覺工具包，專為根尖片上的牙科植體分析所設計。系統結合多種深度學習模型與傳統影像處理演算法，整合為統一的桌面應用程式，協助牙科專業人員進行以下工作：

- **植牙路徑評估** — 利用 YOLOv8 實例分割偵測相鄰牙齒，透過橢圓擬合短軸角平分法，計算最佳植入角度。
- **骨喪失分析** — 以梯度邊緣偵測擷取植體輪廓，透過 Otsu 二值化提取植體主體區域，並使用階層式雙階段 K-Means 演算法定位齒槽骨嵴（ALC）。
- **品牌辨識** — 使用 EfficientNet-B3 骨幹網路，分類植體品牌（3i / ITI / Xive）及治療階段（已萌出 / 癒合帽 / 贋復體），並自動對應材質資訊。
- **螺紋偵測** — 將植體旋轉至水平方向後，透過逐欄投影與自相關法估算螺紋間距，偵測螺紋峰值位置。
- **二值遮罩處理** — 保留最大連通區域並填補內部孔洞，清理分割輸出結果。

## 專案結構

```
DentAI-Implant/
├── analysis/                    # 核心分析模組
│   ├── implant_analysis.py      # 主流程：分割 → 邊緣偵測 → 螺紋分析 → ALC 定位
│   ├── implant_tech.py          # 植牙路徑評估（橢圓短軸角平分法）
│   ├── brand_analysis.py        # 品牌辨識（EfficientNet-B3 + YOLOv8 偵測）
│   ├── find_threads.py          # 螺紋偵測（投影峰值法）
│   ├── find_bl_final_v1.py      # 骨喪失分析（含邊緣與螺紋疊加於原圖）
│   ├── bi_closed_open.py        # 二值遮罩清理（最大連通區域 + 孔洞填補）
│   └── kmeans_lr_helper.py      # 雙階段 K-Means 左右側 ALC 定位
│
├── gui/                         # GUI 模組
│   ├── utils.py                 # PyQt5 GUI 邏輯（按鈕事件、分析分派、繪圖工具）
│   └── mergegui.py              # Tkinter GUI（舊版 / 獨立版本）
│
├── scripts/
│   └── v6_standalone.py         # 獨立分析腳本（含逐步中間輸出）
│
├── docs/images/                 # 文件資源
├── requirements.txt
├── LICENSE
└── .gitignore
```

## 模組說明

### `analysis/implant_analysis.py`
GUI 呼叫的主要分析流程。輸入 PA 影像路徑後，依序執行：YOLOv8-seg 偵測所有植體 → 透視轉換擷取軸對齊裁切區域 → 梯度窄帶邊緣掃描 + 連續性過濾 + 形態學閉合 → 生成二值植體主體 → 螺紋分析 → K-Means 計算 ALC 最低點。所有結果轉換回原圖座標系後繪製疊加。

### `analysis/implant_tech.py`
植牙路徑評估模組。使用 YOLOv8 實例分割偵測齒狀物體，對遮罩擬合橢圓，計算相鄰牙齒間隙足夠時的短軸方向角平分線。產出的路徑線代表建議的植入角度方向。

### `analysis/brand_analysis.py`
植體品牌辨識模組。採用三模型架構：(1) YOLOv8 偵測定位植體 ROI；(2) EfficientNet-B3 進行品牌 × 階段分類（9 類）；(3) YOLOv8-seg 疊加 carrier 遮罩視覺化。

### `analysis/find_threads.py`
由二值遮罩偵測植體螺紋。將植體旋轉至水平方向後，分為上下兩半，計算逐欄白色像素投影，透過自相關法估算螺紋間距，辨識峰值位置。包含基於間距的峰值合併/分裂後處理。

### `analysis/bi_closed_open.py`
二值遮罩清理工具。將粗糙的二值分割結果處理為乾淨的單一連通填充遮罩，步驟為：二值化 → 最大連通區域擷取 → 洪水填充內部孔洞。

### `analysis/kmeans_lr_helper.py`
階層式雙階段 K-Means ALC 定位。在旋轉裁切區域的植體遮罩左右窄帶上操作。第一階段 K-Means 以像素強度分離前景/背景；第二階段 K-Means 在較小群組中，隔離最暗像素群集（代表骨嵴邊界）。該群集中的最低點映射回原圖即為 ALC 位置。

### `gui/utils.py`
PyQt5 GUI 邏輯層。實作病患資料夾載入（PA 影像、JSON 基本資訊、看診紀錄）、分析模式分派（路徑 / 骨喪失 / 品牌）、結果快取、繪圖工具（DrawableImageArea 自由手繪標註）、備註儲存、CSV 匯出及問題回報功能。

### `gui/mergegui.py`
舊版 Tkinter GUI。提供較簡潔的雙面板介面（原圖 + 結果），搭配植牙路徑分析功能。保留供向下相容使用。

## 系統需求

- Python 3.9+
- 建議使用支援 CUDA 的 GPU 加速 YOLOv8 推論
- 預訓練模型權重（未包含於此 repository 中）：
  - YOLOv8-seg 植體/牙齒分割模型（`.pt`）
  - YOLOv8 品牌 ROI 偵測模型（`.pt`）
  - YOLOv8-seg carrier 分割模型（`.pt`）
  - EfficientNet-B3 分類權重（`.pth`）

## 安裝方式

```bash
git clone https://github.com/YOUR_USERNAME/DentAI-Implant.git
cd DentAI-Implant
pip install -r requirements.txt
```

## 設定

執行前請更新各模組中的模型路徑，指向您本機的權重檔案：

| 模組 | 變數名稱 | 說明 |
|------|----------|------|
| `analysis/implant_tech.py` | `MODEL_PATH` | YOLOv8-seg 牙齒分割模型 |
| `analysis/implant_analysis.py` | `model_path`（於 `run_implant_analysis` 中） | YOLOv8-seg 植體分割模型 |
| `analysis/brand_analysis.py` | `DET_MODEL_PATH` | YOLOv8 植體 ROI 偵測模型 |
| `analysis/brand_analysis.py` | `SEG_MODEL_PATH` | YOLOv8-seg carrier 分割模型 |
| `analysis/brand_analysis.py` | `CLASS_MODEL_PATH` | EfficientNet-B3 分類權重 |

## 使用方式

### PyQt5 GUI（主要介面）

PyQt5 GUI 需搭配另一個 `gui.py` 版面檔案（未包含於此 — `utils.py` 提供所有邏輯）。從您的主入口點啟動：

```python
from gui.utils import register_window
# register_window(your_main_window_instance)
```

### Tkinter GUI（舊版）

```bash
python gui/mergegui.py
```

### 獨立分析腳本

```bash
python scripts/v6_standalone.py
```
執行前請編輯腳本底部的 `model_path` 及 `image_path` 變數。

## 技術亮點

- **梯度窄帶邊緣偵測**：不做全圖邊緣偵測，而是僅掃描遮罩邊界內側的窄帶區域，更穩健地定位植體邊緣。
- **中點雙向連續性過濾**：從垂直中點向上下兩方向過濾邊緣點，排除超過閾值的跳躍，產生平滑連續的邊界線。
- **階層式雙階段 K-Means ALC 定位**：第一階段依像素強度分離前景/背景；第二階段在少數群組中隔離最暗像素，對應骨嵴位置。
- **自相關法螺紋間距估算**：對逐欄投影訊號使用自相關函數，穩健估算螺紋間距，再以間距後處理精煉峰值位置。
- **橢圓短軸角平分法路徑評估**：對相鄰牙齒遮罩擬合橢圓，計算短軸方向的角平分線，決定最佳植入方向。

## 授權條款

本專案採用 MIT License 授權 — 詳見 [LICENSE](LICENSE)。

## 免責聲明

本軟體僅供研究與教育用途。**並非**經認證的醫療器材，**不應**在未經合格牙科專業人員適當驗證的情況下，用於臨床診斷或治療計畫。
