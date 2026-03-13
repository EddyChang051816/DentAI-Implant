"""
DentAI Implant — 功能邏輯
gui/utils.py

負責所有按鈕的實際功能，透過 register_window() 拿到主視窗的參考。
gui.py 只做版面，所有業務邏輯都在這裡。
"""

import os
import json
from pathlib import Path
from datetime import datetime

from PyQt5.QtWidgets import (
    QFileDialog, QMessageBox, QDialog,
    QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QTextEdit, QRadioButton,
    QButtonGroup, QScrollArea, QWidget
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt

import cv2
import numpy as np


# ───────────────────────────────────────────────────────────────────
#  全域狀態
# ───────────────────────────────────────────────────────────────────
_win          = None          # DentAIWindow 實例
_folder_path  = ""            # 目前載入的病患資料夾
_pa_images    = []            # PA 圖片路徑列表
_pa_index     = 0             # 目前顯示的 PA 圖索引
_result_cache = {}            # {img_path: {mode: cv2_img}}，避免重複分析
_current_mode = "植牙路徑"    # 目前分析模式

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


# ───────────────────────────────────────────────────────────────────
#  初始化：gui.py 呼叫此函式登記主視窗
# ───────────────────────────────────────────────────────────────────
def register_window(win):
    global _win
    _win = win
    _install_drawable_area()   # ★ 把 QLabel 換成 DrawableImageArea


# ───────────────────────────────────────────────────────────────────
#  輔助工具
# ───────────────────────────────────────────────────────────────────
def _timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _cv2_to_pixmap(img_cv) -> QPixmap:
    """OpenCV BGR/BGRA/灰階圖 → QPixmap"""
    if img_cv is None:
        return QPixmap()
    if img_cv.ndim == 2:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2RGB)
    elif img_cv.shape[2] == 4:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGRA2RGBA)
        fmt = QImage.Format_RGBA8888
        h, w, ch = img_cv.shape
        return QPixmap.fromImage(
            QImage(img_cv.data, w, h, w * ch, fmt))
    else:
        img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    h, w, ch = img_cv.shape
    return QPixmap.fromImage(
        QImage(img_cv.data, w, h, w * ch, QImage.Format_RGB888))


def _path_to_pixmap(path: str) -> QPixmap:
    """圖片路徑 → QPixmap（直接用 Qt 讀，支援中文路徑）"""
    px = QPixmap(path)
    if px.isNull():
        img = cv2.imdecode(
            np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            return _cv2_to_pixmap(img)
    return px


def _show_err(msg: str):
    QMessageBox.critical(_win, "錯誤", msg)


def _show_info(msg: str):
    QMessageBox.information(_win, "完成", msg)


def _update_page_label():
    total = len(_pa_images)
    current = _pa_index + 1 if total > 0 else 0
    _win.set_page_index(current, total)


# ───────────────────────────────────────────────────────────────────
#  📁 開啟資料夾
# ───────────────────────────────────────────────────────────────────
def on_open_folder():
    """
    選擇病患資料夾，結構應為：
      patient_folder/
        ├── ID_photo/   (一張照片)
        ├── PA_images/  (一或多張 X 光)
        └── info/       (一個 JSON)
    """
    global _folder_path, _pa_images, _pa_index

    folder = QFileDialog.getExistingDirectory(_win, "選擇病患資料夾", "")
    if not folder:
        return

    _folder_path = folder
    folder_p = Path(folder)

    # ── 讀取 PA_images ──────────────────────────────────────────
    pa_dir = folder_p / "PA_images"
    if not pa_dir.exists():
        _show_err(f"找不到 PA_images 資料夾：\n{pa_dir}")
        return

    _pa_images = sorted([
        str(f) for f in pa_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTS
    ])
    if not _pa_images:
        _show_err("PA_images 資料夾中沒有圖片。")
        return

    _pa_index = 0
    _show_pa_image(_pa_index)
    _update_page_label()

    # ── 讀取 ID_photo ───────────────────────────────────────────
    id_dir = folder_p / "ID_photo"
    # （選用，若無則略過）

    # ── 讀取 info JSON ──────────────────────────────────────────
    info_dir = folder_p / "info"
    if info_dir.exists():
        jsons = list(info_dir.glob("*.json"))
        if jsons:
            _load_patient_json(str(jsons[0]))

    # ── 讀取 visit_record.txt ───────────────────────────────────
    _load_visit_record(folder_p)

    print(f"[INFO] 已載入資料夾：{folder}，共 {len(_pa_images)} 張 PA 圖")


def _show_pa_image(idx: int):
    if not _pa_images:
        return
    px = _path_to_pixmap(_pa_images[idx])
    if not px.isNull():
        _win.set_original_image(px)
    else:
        _show_err(f"無法讀取圖片：{_pa_images[idx]}")


def _load_patient_json(json_path: str):
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        _win.set_patient_info(
            name   = data.get("name",   ""),
            date   = data.get("date",   ""),
            gender = data.get("gender", ""),
            pid    = data.get("patient_id", ""),
            age    = str(data.get("age", ""))
        )
    except Exception as e:
        print(f"[WARN] JSON 讀取失敗：{e}")


def _load_visit_record(folder_p: Path):
    """
    讀取 <folder>/notes/visit_record.txt，顯示在左下方唯讀區。
    若檔案不存在則清空顯示區並提示尚無紀錄。
    """
    record_path = folder_p / "notes" / "visit_record.txt"
    if record_path.exists():
        try:
            text = record_path.read_text(encoding="utf-8")
            _win.set_visit_record(text, filename="notes/visit_record.txt")
            print(f"[INFO] 已載入看診紀錄：{record_path}")
        except Exception as e:
            _win.set_visit_record("", filename="")
            print(f"[WARN] 看診紀錄讀取失敗：{e}")
    else:
        _win.set_visit_record("", filename="（尚無看診紀錄）")
        print("[INFO] 未找到 notes/visit_record.txt，顯示空白")


# ───────────────────────────────────────────────────────────────────
#  ← → 切換 PA 圖
# ───────────────────────────────────────────────────────────────────
def on_prev_image():
    global _pa_index
    if not _pa_images:
        return
    _pa_index = (_pa_index - 1) % len(_pa_images)
    _show_pa_image(_pa_index)
    _update_page_label()


def on_next_image():
    global _pa_index
    if not _pa_images:
        return
    _pa_index = (_pa_index + 1) % len(_pa_images)
    _show_pa_image(_pa_index)
    _update_page_label()


# ───────────────────────────────────────────────────────────────────
#  模式切換
# ───────────────────────────────────────────────────────────────────
def on_set_mode(mode: str):
    global _current_mode
    _current_mode = mode
    print(f"[INFO] 模式切換：{mode}")


def get_mode() -> str:
    return _current_mode


# ───────────────────────────────────────────────────────────────────
#  ▶ 執行分析
# ───────────────────────────────────────────────────────────────────
def on_run_analyze():
    """
    對目前 PA 圖執行選定模式的分析，結果顯示在右側 AI Analysis 區。
    實際分析函式需在下方 TODO 處接入你的模組。
    """
    if not _pa_images:
        QMessageBox.warning(_win, "提醒", "請先開啟病患資料夾並載入 PA 圖片。")
        return

    img_path = _pa_images[_pa_index]
    mode     = _current_mode
    cache_key = (img_path, mode)

    # 若已有快取直接顯示
    if cache_key in _result_cache:
        _display_result(_result_cache[cache_key])
        return

    # 讀取圖片
    img_cv = cv2.imdecode(
        np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_cv is None:
        _show_err(f"無法讀取圖片：{img_path}")
        return

    try:
        result_cv = _run_model(img_cv, img_path, mode)
    except Exception as e:
        _show_err(f"分析失敗：{e}")
        import traceback; traceback.print_exc()
        return

    if result_cv is None:
        _show_err("分析結果為空，請確認模型是否正確載入。")
        return

    _result_cache[cache_key] = result_cv
    _display_result(result_cv)
    print(f"[INFO] 分析完成：模式={mode}, 圖片={img_path}")


def _run_model(img_cv, img_path: str, mode: str):
    """
    呼叫對應的分析模組。
    ─────────────────────────────────────────────────────────────
    TODO：把下面三個 import 換成你的實際模組
    ─────────────────────────────────────────────────────────────
    """
    if mode == "植牙路徑":
        from implant_tech import run_implant_path
        out = run_implant_path(img_path)

    elif mode == "骨喪失分析":
        from implant_analysis import run_implant_analysis
        out = run_implant_analysis(img_path)

    elif mode == "品牌識別":
        from brand_analysis import run_brand_analysis
        result_cv, rows = run_brand_analysis(img_path)
        # 把表格資料同步填入 GUI
        if _win is not None:
            _win.update_table(rows)
        return result_cv

    else:
        raise ValueError(f"未知模式：{mode}")

    # 若模組回傳 tuple，取最後一個元素為結果圖
    if isinstance(out, tuple):
        return out[-1]
    return out


def _display_result(result_cv):
    px = _cv2_to_pixmap(result_cv)
    if not px.isNull():
        _win.set_analysis_image(px)


# ───────────────────────────────────────────────────────────────────
#  分析結果 ← → 切換（預留，目前只有單張）
# ───────────────────────────────────────────────────────────────────
def on_prev_result():
    print("[INFO] 分析結果 上一張（尚未實作多結果切換）")


def on_next_result():
    print("[INFO] 分析結果 下一張（尚未實作多結果切換）")


# ───────────────────────────────────────────────────────────────────
#  🔍 放大檢視
# ───────────────────────────────────────────────────────────────────
def on_zoom_original():
    if not _pa_images:
        QMessageBox.warning(_win, "提醒", "尚無圖片可放大。")
        return
    _open_zoom_dialog(_path_to_pixmap(_pa_images[_pa_index]), "原圖放大")


def on_zoom_result():
    cache_key = (_pa_images[_pa_index] if _pa_images else "", _current_mode)
    if cache_key not in _result_cache:
        QMessageBox.warning(_win, "提醒", "尚無分析結果可放大，請先執行分析。")
        return
    _open_zoom_dialog(_cv2_to_pixmap(_result_cache[cache_key]), "分析結果放大")


def _open_zoom_dialog(px: QPixmap, title: str):
    dlg = QDialog(_win)
    dlg.setWindowTitle(title)
    dlg.resize(1200, 800)
    layout = QVBoxLayout(dlg)
    lbl = QLabel()
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setPixmap(px.scaled(1180, 760,
                            Qt.KeepAspectRatio, Qt.SmoothTransformation))
    layout.addWidget(lbl)
    btn = QPushButton("關閉")
    btn.clicked.connect(dlg.accept)
    layout.addWidget(btn, alignment=Qt.AlignRight)
    dlg.exec_()


# ───────────────────────────────────────────────────────────────────
#  ✏ DrawableImageArea
#
#  仿照 impalnt_utils.py（tkinter Canvas）的設計：
#    - 線條儲存為座標資料清單 _lines，不合成到 QPixmap
#    - paintEvent 每次從頭：填黑底 → 縮放底圖 → 疊畫線條
#    - clear 只清空 _lines 再 update()，底圖完全不受影響
#    - 換底圖（set_base_pixmap）同時清空線條，確保不殘留
#
#  對應關係：
#    tkinter  canvas.create_line(...)  → self._lines.append(...)
#    tkinter  canvas.delete(item_id)   → self._lines.clear()
#    tkinter  canvas.itemconfig(...)   → self.update()
# ───────────────────────────────────────────────────────────────────
from PyQt5.QtWidgets import QWidget, QSizePolicy as _QSP
from PyQt5.QtGui import QPainter, QPen, QColor


class DrawableImageArea(QWidget):
    """原圖顯示區，支援畫筆繪製直接在 paintEvent 合成，不操作 QPixmap。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._base_px  = None   # 原始 QPixmap（未縮放）
        self._lines    = []     # [(x0,y0,x1,y1), ...] — 畫布座標，同 tkinter _drawn_items
        self._last_pt  = None   # QPoint，上一個滑鼠點
        self._draw_on  = False  # 畫筆開關
        self.setMinimumHeight(260)
        self.setSizePolicy(_QSP.Expanding, _QSP.Expanding)
        self.setStyleSheet("background: #1A1A2E; border-radius: 8px;")

    # ── 外部介面 ───────────────────────────────────────────────
    def set_base_pixmap(self, px: QPixmap):
        """換底圖，同時清空所有線條（對應 tkinter 換圖後重新顯示）。"""
        self._base_px = QPixmap(px)
        self._lines.clear()          # ★ 換圖就清線，不留殘影
        self.update()

    def set_draw_mode(self, enabled: bool):
        """切換畫筆模式（對應 tkinter canvas.bind / unbind）。"""
        self._draw_on = enabled
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)

    def clear_lines(self):
        """清除所有線條（對應 tkinter on_click_clear_drawings）。"""
        self._lines.clear()          # ★ 只清資料，底圖完全不動
        self.update()

    # ── paintEvent：每次從頭合成，不預存合成結果 ──────────────
    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)

        if self._base_px and not self._base_px.isNull():
            scaled = self._base_px.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            ox = (self.width()  - scaled.width())  // 2
            oy = (self.height() - scaled.height()) // 2
            p.drawPixmap(ox, oy, scaled)

        if self._lines:
            p.setPen(QPen(QColor(255, 220, 0), 3,
                          Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            for x0, y0, x1, y1 in self._lines:
                p.drawLine(x0, y0, x1, y1)

        p.end()

    # ── 滑鼠事件（對應 tkinter _draw_on_press/motion/release）─
    def mousePressEvent(self, event):
        if self._draw_on and event.button() == Qt.LeftButton:
            self._last_pt = event.pos()

    def mouseMoveEvent(self, event):
        if self._draw_on and (event.buttons() & Qt.LeftButton) and self._last_pt:
            cur = event.pos()
            self._lines.append((
                self._last_pt.x(), self._last_pt.y(),
                cur.x(), cur.y()
            ))
            self._last_pt = cur
            self.update()           # ★ 只通知重繪，不操作任何 QPixmap

    def mouseReleaseEvent(self, event):
        self._last_pt = None


# ───────────────────────────────────────────────────────────────────
#  ✏ 畫筆狀態（模組層級）
# ───────────────────────────────────────────────────────────────────
_draw_mode = False


def _install_drawable_area():
    """
    把 panel_original 和 panel_analysis 的 image_area（QLabel）
    都換成 DrawableImageArea。
    """
    from PyQt5.QtWidgets import QVBoxLayout
    for panel in (_win.panel_original, _win.panel_analysis):
        old_area = panel.image_area
        root_layout = panel.layout()
        idx = root_layout.indexOf(old_area)
        if idx < 0:
            continue
        root_layout.removeWidget(old_area)
        old_area.deleteLater()
        new_area = DrawableImageArea(panel)
        root_layout.insertWidget(idx, new_area, stretch=1)
        panel.image_area = new_area


def on_toggle_pencil():
    """切換畫筆模式，同時作用於 Original 與 AI Analysis 兩個區域。"""
    global _draw_mode
    _draw_mode = not _draw_mode
    if _win is None:
        return
    for panel in (_win.panel_original, _win.panel_analysis):
        area = panel.image_area
        if isinstance(area, DrawableImageArea):
            area.set_draw_mode(_draw_mode)
    print(f"[INFO] 畫筆模式：{'啟用' if _draw_mode else '停用'}")


def on_clear_drawings():
    """清除兩個區域的所有畫筆線條。"""
    if _win is None:
        return
    for panel in (_win.panel_original, _win.panel_analysis):
        area = panel.image_area
        if isinstance(area, DrawableImageArea):
            area.clear_lines()
    print("[INFO] 畫筆清除完成")


# ───────────────────────────────────────────────────────────────────
#  💾 Save Notes
# ───────────────────────────────────────────────────────────────────
def on_save_notes():
    if _win is None:
        return
    n = _win.panel_notes
    complaint  = n.txt_complaint.toPlainText().strip()
    history    = n.txt_history.toPlainText().strip()
    treatment  = n.txt_treatment.toPlainText().strip()

    if not any([complaint, history, treatment]):
        QMessageBox.warning(_win, "提醒", "三個文字框都是空的，未進行儲存。")
        return

    ts        = _timestamp()
    folder_p  = Path(_folder_path) if _folder_path else Path(".")

    # 1. 另存時間戳記版本（備份）
    save_dir = folder_p / "notes"
    save_dir.mkdir(parents=True, exist_ok=True)
    out = save_dir / f"notes_{ts}.txt"
    note_text = (
        f"[Chief Complaint]\n{complaint}\n\n"
        f"[Medical History]\n{history}\n\n"
        f"[Treatment Recommendations]\n{treatment}\n"
    )
    out.write_text(note_text, encoding="utf-8")

    # 2. 同步附加到 notes/visit_record.txt（主紀錄）
    record_path = folder_p / "notes" / "visit_record.txt"
    divider = "=" * 48
    entry = (
        f"\n{divider}\n"
        f"看診時間：{ts[:4]}-{ts[4:6]}-{ts[6:8]}  {ts[9:11]}:{ts[11:13]}:{ts[13:15]}\n"
        f"{divider}\n"
        f"{note_text}"
    )
    with open(record_path, "a", encoding="utf-8") as f:
        f.write(entry)

    # 3. 重新載入看診紀錄顯示區（滾到最底顯示最新）
    try:
        full_text = record_path.read_text(encoding="utf-8")
        _win.set_visit_record(full_text, filename="visit_record.txt")
        # 滾到最底顯示最新一筆
        vr = _win.panel_notes.txt_visit_record
        vr.moveCursor(vr.textCursor().End)
    except Exception as e:
        print(f"[WARN] 重新載入看診紀錄失敗：{e}")

    _show_info(f"已儲存備註：\n{out}\n\n並寫入看診紀錄：\n{record_path}")
    print(f"[INFO] 備註已儲存：{out}，看診紀錄已更新：{record_path}")


# ───────────────────────────────────────────────────────────────────
#  📊 Export Data（表格 → CSV）
# ───────────────────────────────────────────────────────────────────
def on_export_data():
    try:
        import pandas as pd
    except ImportError:
        _show_err("需要安裝 pandas：pip install pandas")
        return

    tbl = _win.panel_table.table
    cols = [tbl.horizontalHeaderItem(c).text()
            for c in range(tbl.columnCount())]
    rows = []
    for r in range(tbl.rowCount()):
        row = [tbl.item(r, c).text() if tbl.item(r, c) else ""
               for c in range(tbl.columnCount())]
        rows.append(row)

    save_path, _ = QFileDialog.getSaveFileName(
        _win, "儲存表格", f"implant_data_{_timestamp()}.csv",
        "CSV Files (*.csv)")
    if not save_path:
        return

    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    _show_info(f"已匯出：\n{save_path}")


# ───────────────────────────────────────────────────────────────────
#  📋 回報問題
# ───────────────────────────────────────────────────────────────────
def on_open_report():
    dlg = QDialog(_win)
    dlg.setWindowTitle("回報問題")
    dlg.resize(560, 400)
    root = QVBoxLayout(dlg)
    root.setSpacing(12)
    root.setContentsMargins(20, 20, 20, 20)

    # 單選
    root.addWidget(QLabel("回報類型："))
    grp = QButtonGroup(dlg)
    rb1 = QRadioButton("路徑誤判");        rb1.setChecked(True)
    rb2 = QRadioButton("骨喪失分析錯誤")
    rb3 = QRadioButton("品牌識別錯誤")
    for i, rb in enumerate([rb1, rb2, rb3]):
        grp.addButton(rb, i)
        root.addWidget(rb)

    # 文字
    root.addWidget(QLabel("描述："))
    txt = QTextEdit()
    txt.setPlaceholderText("請描述問題...")
    txt.setFixedHeight(120)
    root.addWidget(txt)

    # 按鈕
    btn_row = QHBoxLayout()
    btn_row.addStretch()
    btn_cancel = QPushButton("取消");  btn_cancel.clicked.connect(dlg.reject)
    btn_submit = QPushButton("送出");  btn_submit.setDefault(True)
    btn_row.addWidget(btn_cancel)
    btn_row.addWidget(btn_submit)
    root.addLayout(btn_row)

    def _submit():
        kind = grp.checkedButton().text()
        desc = txt.toPlainText().strip()
        _save_report(kind, desc)
        dlg.accept()

    btn_submit.clicked.connect(_submit)
    dlg.exec_()


def _save_report(kind: str, desc: str):
    base = Path(_folder_path) / "reports" if _folder_path else Path("reports")
    out_dir = base / _timestamp()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 原始 PA 圖
    if _pa_images:
        import shutil
        try:
            shutil.copy(_pa_images[_pa_index], out_dir / "1_original.png")
        except Exception as e:
            print(f"[WARN] 複製原圖失敗：{e}")

    # 2. 分析結果圖
    cache_key = (_pa_images[_pa_index] if _pa_images else "", _current_mode)
    if cache_key in _result_cache:
        result_path = str(out_dir / "2_result.png")
        cv2.imencode(".png", _result_cache[cache_key])[1].tofile(result_path)

    # 3. 文字回報
    (out_dir / "3_report.txt").write_text(
        f"type: {kind}\n\nnotes:\n{desc}\n", encoding="utf-8")

    _show_info(f"已儲存回報資料：\n{out_dir}")
    print(f"[INFO] 回報資料已儲存：{out_dir}")


# ───────────────────────────────────────────────────────────────────
#  📄 Generate Report（PDF，預留）
# ───────────────────────────────────────────────────────────────────
def on_generate_report():
    """
    TODO：整合病患資訊、PA 圖、分析結果圖、表格、文字備註 → PDF。
    建議使用 reportlab 或 fpdf2。
    """
    QMessageBox.information(
        _win, "提示",
        "Generate Report 功能尚在開發中。\n後續將輸出 PDF 報告。")