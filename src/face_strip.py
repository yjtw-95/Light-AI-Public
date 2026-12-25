"""Narrative Select 式『合照多人脸 100% 特写一字排开巡检条』（Face Close-Up Evaluation Strip）：
利用内置 227KB 离线 YuNet 五官模型检测画面中的全部人物面部，按舞台从左到右顺序自动排列，
直接从最高分辨率图像（优先 5568x3712 真 1:1 全尺寸渲染图，未就绪时先用高清代理图秒出并自动无感升级）裁出面部与眼部特写卡片，
实时标注每张人脸的焦点锐度分与疑似眨眼提示；点击任意人脸卡片主画布即刻 1:1 居中定位至该人物双眼。
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import cv2
import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from smart_cull import _evaluate_eye_openness, _tenengrad_top_sharpness, get_yunet_detector


@dataclass
class FaceCropCardData:
    index: int                 # 从左到右序号 1..N
    u_center: float            # 在当前画面中的归一化中心横坐标 [0..1]
    v_center: float            # 在当前画面中的归一化中心纵坐标 [0..1]
    crop_rgb_u8: np.ndarray    # 正方形人脸特写 RGB 图
    sharpness: float           # 面部焦点清晰度
    blink_suspect: bool        # 是否疑似眨眼/闭眼
    is_true_1to1: bool         # 是否来自全尺寸真 1:1 原片像素


def extract_face_closeups(rgb_u8: np.ndarray, is_true_1to1: bool = False, max_faces: int = 24) -> list[FaceCropCardData]:
    """在 rgb_u8 上检测所有人脸并按从左到右切出正方形特写与锐度/眨眼指标。"""
    if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.size < 400:
        return []

    h_full, w_full = rgb_u8.shape[:2]
    # 检测在长边 <= 1280px 图上进行以兼顾大合照小人脸召回率与 <15ms 速度，裁剪回映射到原高分辨率 rgb_u8！
    det_edge = 1280
    if max(h_full, w_full) > det_edge:
        sc = det_edge / float(max(h_full, w_full))
        dw = max(32, int(round(w_full * sc)))
        dh = max(32, int(round(h_full * sc)))
        det_rgb = cv2.resize(rgb_u8, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        sc = 1.0
        dw, dh = w_full, h_full
        det_rgb = rgb_u8

    try:
        det = get_yunet_detector((dw, dh), score_threshold=0.56, nms_threshold=0.30, top_k=40)
        if det is None:
            return []
        bgr = cv2.cvtColor(det_rgb, cv2.COLOR_RGB2BGR)
        _, faces = det.detect(bgr)
    except Exception:
        return []

    if faces is None or len(faces) == 0:
        return []

    gray_det = cv2.cvtColor(det_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)

    valid_faces = []
    for f in faces:
        conf = float(f[14])
        fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
        if conf < 0.58 or fw < 14 or fh < 14:
            continue
        valid_faces.append(f)

    # 按人物站位从左到右排序，方便与大合照肉眼核对
    valid_faces.sort(key=lambda f: float(f[0]) + 0.5 * float(f[2]))
    valid_faces = valid_faces[:max_faces]

    cards: list[FaceCropCardData] = []
    inv_sc = 1.0 / sc
    for idx, f in enumerate(valid_faces, start=1):
        fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
        re_x, re_y, le_x, le_y = float(f[4]), float(f[5]), float(f[6]), float(f[7])
        nose_x = float(f[8])

        # 眨眼检测（仅正脸且尺寸足够时启用防误报）
        d_eye = math.hypot(le_x - re_x, le_y - re_y)
        tilt_ratio = abs(le_y - re_y) / max(d_eye, 1e-4)
        yaw_asym = abs(nose_x - 0.5 * (re_x + le_x)) / max(d_eye, 1e-4)
        blink = False
        if float(f[14]) >= 0.70 and fh >= 28 and d_eye >= 11.0 and tilt_ratio < 0.32 and yaw_asym < 0.28:
            eoi_r = _evaluate_eye_openness(gray_det, re_x, re_y, d_eye)
            eoi_l = _evaluate_eye_openness(gray_det, le_x, le_y, d_eye)
            if 0.5 * (eoi_r + eoi_l) < 0.35 and min(eoi_r, eoi_l) < 0.32:
                blink = True

        # 映射回原高分图 rgb_u8 抠取带适度额头/衣领余量的正方形特写框
        cx_f = (fx + 0.5 * fw) * inv_sc
        cy_f = (fy + 0.46 * fh) * inv_sc
        side = max(32.0, max(fw, fh) * inv_sc * 1.32)
        half = 0.5 * side

        x0 = max(0, int(round(cx_f - half)))
        y0 = max(0, int(round(cy_f - half)))
        x1 = min(w_full, int(round(cx_f + half)))
        y1 = min(h_full, int(round(cy_f + half)))
        if x1 - x0 < 12 or y1 - y0 < 12:
            continue

        patch = np.ascontiguousarray(rgb_u8[y0:y1, x0:x1])
        gray_p = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
        sharp = _tenengrad_top_sharpness(gray_p)

        u_c = float(np.clip(cx_f / max(1.0, float(w_full)), 0.0, 1.0))
        v_c = float(np.clip(cy_f / max(1.0, float(h_full)), 0.0, 1.0))
        cards.append(FaceCropCardData(
            index=idx,
            u_center=u_c,
            v_center=v_c,
            crop_rgb_u8=patch,
            sharpness=round(sharp, 1),
            blink_suspect=blink,
            is_true_1to1=is_true_1to1,
        ))
    return cards


class _FaceTileButton(QPushButton):
    def __init__(self, card: FaceCropCardData, parent: QWidget | None = None):
        super().__init__(parent)
        self.card = card
        self.setFixedSize(112, 132)
        self.setCursor(Qt.PointingHandCursor)
        status_tip = '疑似眨眼/闭眼，点击在主画布 1:1 核查' if card.blink_suspect else '点击在主画布 1:1 放大定位到此人脸'
        self.setToolTip(f'左起第 {card.index} 人  ·  焦点锐度 {card.sharpness:.1f}\n{status_tip}')

        h, w = card.crop_rgb_u8.shape[:2]
        qim = QImage(card.crop_rgb_u8.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self._pm = QPixmap.fromImage(qim)

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)

        border_col = '#e85858' if self.card.blink_suspect else ('#ffae69' if self.underMouse() else '#343842')
        bg_col = '#2a1f21' if self.card.blink_suspect else '#202228'
        p.setPen(QPen(QColor(border_col), 1.6 if (self.card.blink_suspect or self.underMouse()) else 1.0))
        p.setBrush(QColor(bg_col))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 7, 7)

        # 绘制正方形人脸特写图 (100x100)
        img_rect = self.rect().adjusted(6, 5, -6, -27)
        if not self._pm.isNull():
            sc = min(img_rect.width() / max(1, self._pm.width()), img_rect.height() / max(1, self._pm.height()))
            dw, dh = int(self._pm.width() * sc), int(self._pm.height() * sc)
            tx = img_rect.left() + (img_rect.width() - dw) // 2
            ty = img_rect.top() + (img_rect.height() - dh) // 2
            p.drawPixmap(tx, ty, dw, dh, self._pm)

        # 左上序号角标
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(15, 16, 20, 205))
        p.drawRoundedRect(8, 7, 28, 16, 4, 4)
        f_small = QFont('Microsoft YaHei UI', 8)
        f_small.setBold(True)
        p.setFont(f_small)
        p.setPen(QColor('#ffffff'))
        p.drawText(8, 7, 28, 16, Qt.AlignCenter, f'#{self.card.index}')

        # 底部状态文字（锐度或眨眼预警）
        txt_rect = self.rect().adjusted(4, 107, -4, -3)
        if self.card.blink_suspect:
            p.setPen(QColor('#ff8e8e'))
            p.drawText(txt_rect, Qt.AlignCenter, '⚠ 疑似眨眼')
        else:
            p.setPen(QColor('#b8bdc8'))
            tag = '1:1' if self.card.is_true_1to1 else '预览'
            p.drawText(txt_rect, Qt.AlignCenter, f'{tag} · 锐度 {self.card.sharpness:.0f}')
        p.end()


class FaceCloseUpStrip(QFrame):
    """主画布下方的可开关合照多人脸特写巡检栏（切换连拍照片时原地同步刷新全部人脸）。"""
    faceClicked = Signal(float, float)   # (u_center, v_center)
    closedClicked = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName('substrip')
        self.setFixedHeight(168)
        self.setStyleSheet(
            'QFrame#substrip { background: #16181c; border-top: 1px solid #2d3038; }'
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 4, 12, 5)
        root.setSpacing(3)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        self.title_lbl = QLabel('合照人脸特写巡检（点击任意人脸在主图 1:1 定位，按 ← / → 切图原地比对全员表情）')
        self.title_lbl.setStyleSheet('color:#d5d8e0;font-size:12px;font-weight:600')
        head.addWidget(self.title_lbl)
        self.summary_lbl = QLabel('')
        self.summary_lbl.setStyleSheet('color:#ffbe85;font-size:12px')
        head.addWidget(self.summary_lbl)
        head.addStretch()

        btn_close = QPushButton('收起人脸条 (F)')
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.setStyleSheet(
            'QPushButton { background:transparent; color:#9da1ad; border:none; padding:2px 8px; font-size:12px; }'
            'QPushButton:hover { color:#ffffff; background:#282b33; border-radius:4px; }'
        )
        btn_close.clicked.connect(self.closedClicked.emit)
        head.addWidget(btn_close)
        root.addLayout(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll.setStyleSheet('QScrollArea { background: transparent; border: none; }')

        self.inner = QWidget()
        self.inner.setStyleSheet('background: transparent;')
        self.row_lay = QHBoxLayout(self.inner)
        self.row_lay.setContentsMargins(0, 0, 0, 0)
        self.row_lay.setSpacing(7)
        self.row_lay.addStretch()
        self.scroll.setWidget(self.inner)
        root.addWidget(self.scroll, 1)

    def set_cards(self, cards: list[FaceCropCardData]) -> None:
        while self.row_lay.count():
            it = self.row_lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

        if not cards:
            empty = QLabel('当前画面未检测到清晰正脸（适合在会议发言、颁奖合影与人物特写中使用）')
            empty.setStyleSheet('color:#8b8f9b;font-size:12px;padding:16px')
            self.row_lay.addWidget(empty)
            self.row_lay.addStretch()
            self.summary_lbl.setText('未检出正脸')
            return

        blinks = sum(1 for c in cards if c.blink_suspect)
        res_mode = '真 1:1 原片像素' if cards[0].is_true_1to1 else '正在升级 1:1 原片像素…'
        warn_str = f'  ·  ⚠ {blinks} 人疑似眨眼' if blinks else '  ·  全员睁眼状态良好'
        self.summary_lbl.setText(f'共检出 {len(cards)} 人（{res_mode}）{warn_str}')

        for c in cards:
            tile = _FaceTileButton(c, self.inner)
            tile.clicked.connect(lambda _chk=False, u=c.u_center, v=c.v_center: self.faceClicked.emit(u, v))
            self.row_lay.addWidget(tile)
        self.row_lay.addStretch()
