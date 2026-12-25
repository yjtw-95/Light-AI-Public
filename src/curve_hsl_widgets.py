"""右侧精简调色交互控件：PCHIP 曲线插值、手风琴折叠面板、色调曲线、8色 HSL 混色器、局部蒙版面板与批量同步弹窗。"""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

try:
    from .edit_state import (
        CURVE_PRESETS,
        HSL_CHANNELS,
        HSL_COLORS,
        HSL_NAMES_CN,
        SYNC_GROUPS,
        MaskLayer,
    )
except ImportError:
    from edit_state import (
        CURVE_PRESETS,
        HSL_CHANNELS,
        HSL_COLORS,
        HSL_NAMES_CN,
        SYNC_GROUPS,
        MaskLayer,
    )

ACCENT_ORANGE = '#ffae69'
BG_PANEL = '#1d1f23'
BG_CANVAS = '#141518'
BG_CARD = '#222429'
BORDER_DARK = '#303238'

_IDENTITY_CURVE: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 1.0))


def _normalize_curve_points(points) -> tuple[tuple[float, float], ...]:
    """将输入曲线控制点裁剪至 [0, 1]、按 x 升序排序并去除重复 x。"""
    if not points:
        return _IDENTITY_CURVE
    cleaned: list[tuple[float, float]] = []
    for pt in points:
        x = float(np.clip(float(pt[0]), 0.0, 1.0))
        y = float(np.clip(float(pt[1]), 0.0, 1.0))
        cleaned.append((x, y))
    cleaned.sort(key=lambda p: p[0])

    dedup: list[tuple[float, float]] = []
    for x, y in cleaned:
        if dedup and abs(x - dedup[-1][0]) < 1e-6:
            dedup[-1] = (dedup[-1][0], y)
        else:
            dedup.append((x, y))

    if len(dedup) == 1:
        y0 = dedup[0][1]
        return ((0.0, y0), (1.0, y0))
    return tuple(dedup)


def pchip_lut(points: tuple[tuple[float, float], ...] | list, n: int = 256) -> np.ndarray:
    """纯 NumPy 实现 Fritsch-Carlson 单调三次 Hermite 插值（PCHIP）。

    输入按 x 排序去重的归一化控制点 [(x0, y0), ..., (xk, yk)] (0..1)，
    返回长度为 n 的 float32 数组（值域裁剪至 [0.0, 1.0]），平滑且无过冲振铃。
    """
    if n <= 0:
        return np.empty(0, dtype=np.float32)
    if n == 1:
        pts = _normalize_curve_points(points)
        return np.array([pts[0][1]], dtype=np.float32)

    if not points:
        return np.linspace(0.0, 1.0, n, dtype=np.float32)

    # 精确匹配默认线性点集快捷路径
    if (
        len(points) == 2
        and abs(float(points[0][0]) - 0.0) < 1e-7
        and abs(float(points[0][1]) - 0.0) < 1e-7
        and abs(float(points[1][0]) - 1.0) < 1e-7
        and abs(float(points[1][1]) - 1.0) < 1e-7
    ):
        return np.linspace(0, 1, n, dtype=np.float32)

    pts = _normalize_curve_points(points)
    if (
        len(pts) == 2
        and abs(pts[0][0] - 0.0) < 1e-7
        and abs(pts[0][1] - 0.0) < 1e-7
        and abs(pts[1][0] - 1.0) < 1e-7
        and abs(pts[1][1] - 1.0) < 1e-7
    ):
        return np.linspace(0, 1, n, dtype=np.float32)

    arr = np.asarray(pts, dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, 1]
    xs = np.linspace(0.0, 1.0, n, dtype=np.float64)
    m = len(x)

    if m == 2:
        ys = np.interp(xs, x, y)
        return np.clip(ys, 0.0, 1.0).astype(np.float32)

    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros(m, dtype=np.float64)

    # 内部节点：Brodlie 加权调和平均（Fritsch-Carlson 保单调）
    same_sign = (delta[:-1] * delta[1:]) > 0.0
    if np.any(same_sign):
        idx = np.where(same_sign)[0]
        w1 = 2.0 * h[idx + 1] + h[idx]
        w2 = h[idx + 1] + 2.0 * h[idx]
        d[idx + 1] = (w1 + w2) / (w1 / delta[idx] + w2 / delta[idx + 1])

    # 左端点单边非中心三点估计 + 保单调裁剪
    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d0 * delta[0] <= 0.0:
        d0 = 0.0
    elif (delta[0] * delta[1] <= 0.0) and (abs(d0) > abs(3.0 * delta[0])):
        d0 = 3.0 * delta[0]
    d[0] = d0

    # 右端点单边非中心三点估计 + 保单调裁剪
    dm = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if dm * delta[-1] <= 0.0:
        dm = 0.0
    elif (delta[-1] * delta[-2] <= 0.0) and (abs(dm) > abs(3.0 * delta[-1])):
        dm = 3.0 * delta[-1]
    d[-1] = dm

    # 分段三次 Hermite 求值（端点外侧采用常量夹持，杜绝外推越界）
    seg = np.clip(np.searchsorted(x, xs, side='right') - 1, 0, m - 2)
    hk = h[seg]
    t = np.clip((xs - x[seg]) / hk, 0.0, 1.0)
    one_minus_t = 1.0 - t

    h00 = (1.0 + 2.0 * t) * (one_minus_t * one_minus_t)
    h10 = t * (one_minus_t * one_minus_t)
    h01 = (t * t) * (3.0 - 2.0 * t)
    h11 = (t * t) * (t - 1.0)

    ys = (
        h00 * y[seg]
        + h10 * hk * d[seg]
        + h01 * y[seg + 1]
        + h11 * hk * d[seg + 1]
    )
    ys = np.where(xs <= x[0], y[0], np.where(xs >= x[-1], y[-1], ys))
    return np.clip(ys, 0.0, 1.0).astype(np.float32)


class _NoWheelSlider(QSlider):
    """禁用滚轮误触、支持双击归默认值并精确派发提交信号的滑块。"""

    committed = Signal()

    def __init__(self, minimum: int, maximum: int, default_val: int = 0, parent: QWidget | None = None):
        super().__init__(Qt.Horizontal, parent)
        self.setRange(minimum, maximum)
        self._default_val = int(default_val)
        self.setProperty('default', self._default_val)
        self.setValue(self._default_val)
        self._mouse_down = False
        self._in_dclick = False
        self._released_fired = False
        self._press_val = self._default_val
        self.sliderReleased.connect(self._on_native_slider_released)

    def _on_native_slider_released(self):
        if self._in_dclick:
            return
        self._released_fired = True
        self.committed.emit()

    def wheelEvent(self, e):
        e.ignore()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._mouse_down = True
            self._in_dclick = False
            self._released_fired = False
            self._press_val = self.value()
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        if e.button() == Qt.LeftButton and self._mouse_down:
            self._mouse_down = False
            if not self._in_dclick and not self._released_fired and self.value() != self._press_val:
                self.committed.emit()
            self._in_dclick = False
            self._released_fired = False

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._in_dclick = True
            old = self.value()
            self.setValue(self._default_val)
            if old != self._default_val:
                self.committed.emit()
            else:
                self.committed.emit()
            e.accept()
            return
        super().mouseDoubleClickEvent(e)


class _ColorDot(QWidget):
    """用于 HSL 通道行的抗锯齿彩色圆点标记。"""

    def __init__(self, hex_color: str, diameter: int = 10, parent: QWidget | None = None):
        super().__init__(parent)
        self._color = QColor(hex_color)
        self._diameter = diameter
        self.setFixedSize(diameter + 2, diameter + 2)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(255, 255, 255, 45), 0.8))
        p.setBrush(self._color)
        r = self._diameter / 2.0
        c = QPointF(self.width() / 2.0, self.height() / 2.0)
        p.drawEllipse(c, r, r)
        p.end()


class CollapsibleSection(QWidget):
    """可折叠手风琴面板 + 单模块开闭对比开关。"""

    toggledEnabled = Signal(bool)

    def __init__(
        self,
        title: str,
        expanded: bool = False,
        has_toggle: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._title = title
        self._expanded = bool(expanded)
        self._has_toggle = bool(has_toggle)
        self._module_enabled = True
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.card = QFrame(self)
        self.card.setObjectName('collapsibleCard')
        self.card.setStyleSheet(
            """
            QFrame#collapsibleCard {
                background: #222429;
                border: 1px solid #303238;
                border-radius: 7px;
            }
            """
        )
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        # 顶部标题栏
        self.header_frame = QFrame(self.card)
        self.header_frame.setObjectName('collapsibleHeader')
        header_layout = QHBoxLayout(self.header_frame)
        header_layout.setContentsMargins(6, 4, 6, 4)
        header_layout.setSpacing(6)

        self.header_btn = QPushButton(self.header_frame)
        self.header_btn.setCursor(Qt.PointingHandCursor)
        self.header_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.header_btn.setStyleSheet(
            """
            QPushButton {
                background: transparent;
                border: none;
                color: #ededee;
                font: 600 13px "Microsoft YaHei UI";
                text-align: left;
                padding: 4px 4px;
                min-height: 20px;
            }
            QPushButton:hover {
                color: #ffae69;
            }
            """
        )
        self.header_btn.clicked.connect(self._on_header_clicked)
        header_layout.addWidget(self.header_btn, 1)

        self.badge_label = QLabel('', self.header_frame)
        self.badge_label.setTextFormat(Qt.PlainText)
        self.badge_label.setStyleSheet(
            """
            QLabel {
                background: #382d22;
                color: #ffae69;
                border: 1px solid #59432f;
                border-radius: 8px;
                padding: 1px 7px;
                font: 11px "Microsoft YaHei UI";
            }
            """
        )
        self.badge_label.setVisible(False)
        header_layout.addWidget(self.badge_label, 0)

        self.toggle_btn = QPushButton(self.header_frame)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(True)
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        self.toggle_btn.setVisible(self._has_toggle)
        self.toggle_btn.clicked.connect(self._on_toggle_clicked)
        header_layout.addWidget(self.toggle_btn, 0)

        card_layout.addWidget(self.header_frame)

        # 内容容器
        self.content_widget = QWidget(self.card)
        self.content_widget.setObjectName('collapsibleContent')
        self.content_widget.setStyleSheet(
            'QWidget#collapsibleContent { border-top: 1px solid #2d2f35; background: #1d1f23; '
            'border-bottom-left-radius: 6px; border-bottom-right-radius: 6px; }'
        )
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(8, 8, 8, 8)
        self.content_layout.setSpacing(6)
        card_layout.addWidget(self.content_widget)

        root.addWidget(self.card)

        self._refresh_header_text()
        self._refresh_toggle_style()
        self.content_widget.setVisible(self._expanded)

    def _on_header_clicked(self):
        self.set_expanded(not self._expanded)

    def _on_toggle_clicked(self, checked: bool):
        if self._syncing:
            return
        self._module_enabled = bool(checked)
        self._refresh_toggle_style()
        self._refresh_header_text()
        self.toggledEnabled.emit(self._module_enabled)

    def _refresh_header_text(self):
        arrow = '▼' if self._expanded else '▶'
        self.header_btn.setText(f'{arrow}  {self._title}')
        color = '#ededee' if self._module_enabled else '#8a8d96'
        self.header_btn.setStyleSheet(
            f"""
            QPushButton {{
                background: transparent;
                border: none;
                color: {color};
                font: 600 13px "Microsoft YaHei UI";
                text-align: left;
                padding: 4px 4px;
                min-height: 20px;
            }}
            QPushButton:hover {{
                color: #ffae69;
            }}
            """
        )

    def _refresh_toggle_style(self):
        if self._module_enabled:
            self.toggle_btn.setText('● 启用')
            self.toggle_btn.setStyleSheet(
                """
                QPushButton {
                    background: #2f2822;
                    color: #ffae69;
                    border: 1px solid #5a4533;
                    border-radius: 9px;
                    padding: 2px 8px;
                    min-height: 16px;
                    font: 11px "Microsoft YaHei UI";
                }
                QPushButton:hover {
                    background: #3d3228;
                    border-color: #ffae69;
                }
                """
            )
        else:
            self.toggle_btn.setText('○ 已关')
            self.toggle_btn.setStyleSheet(
                """
                QPushButton {
                    background: #25272c;
                    color: #7e818a;
                    border: 1px solid #383a40;
                    border-radius: 9px;
                    padding: 2px 8px;
                    min-height: 16px;
                    font: 11px "Microsoft YaHei UI";
                }
                QPushButton:hover {
                    background: #303239;
                    color: #b8bbc4;
                }
                """
            )

    def add_widget(self, w: QWidget):
        self.content_layout.addWidget(w)

    def add_layout(self, layout):
        self.content_layout.addLayout(layout)

    def set_expanded(self, expanded: bool):
        self._expanded = bool(expanded)
        self.content_widget.setVisible(self._expanded)
        self._refresh_header_text()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_module_enabled(self, enabled: bool):
        self._syncing = True
        try:
            self._module_enabled = bool(enabled)
            with QSignalBlocker(self.toggle_btn):
                self.toggle_btn.setChecked(self._module_enabled)
            self._refresh_toggle_style()
            self._refresh_header_text()
        finally:
            self._syncing = False

    def is_module_enabled(self) -> bool:
        return self._module_enabled

    def set_badge(self, text: str):
        s = (text or '').strip()
        self.badge_label.setText(s)
        self.badge_label.setVisible(bool(s))


class _CurveCanvas(QWidget):
    """250×195 自适应宽度的 PCHIP 色调曲线交互画布。"""

    MAX_POINTS = 12
    MIN_DX = 0.025
    HIT_RADIUS = 11.0
    PAD = 10.0

    CHANNEL_COLORS = {
        'rgb': '#f0f1f4',
        'r': '#e8524a',
        'g': '#4ec468',
        'b': '#4b7bec',
    }

    def __init__(self, owner: ToneCurveWidget):
        super().__init__(owner)
        self._owner = owner
        self._drag_idx: int | None = None
        self._hover_idx: int | None = None
        self._changed_in_drag = False
        self._suppress_release = False
        self.setMinimumSize(190, 195)
        self.setFixedHeight(195)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)

    def sizeHint(self) -> QSize:
        return QSize(250, 195)

    def plot_rect(self) -> QRectF:
        pad = self.PAD
        return QRectF(
            pad,
            pad,
            max(10.0, self.width() - 2.0 * pad),
            max(10.0, self.height() - 2.0 * pad),
        )

    def norm_to_pixel(self, nx: float, ny: float) -> QPointF:
        r = self.plot_rect()
        px = r.left() + nx * r.width()
        py = r.bottom() - ny * r.height()
        return QPointF(px, py)

    def pixel_to_norm(self, px: float, py: float) -> tuple[float, float]:
        r = self.plot_rect()
        nx = float(np.clip((px - r.left()) / max(1.0, r.width()), 0.0, 1.0))
        ny = float(np.clip((r.bottom() - py) / max(1.0, r.height()), 0.0, 1.0))
        return nx, ny

    def _hit_test(self, pos: QPointF, pts: list[tuple[float, float]]) -> int | None:
        best_idx = None
        best_dist = self.HIT_RADIUS
        for idx, (nx, ny) in enumerate(pts):
            pt_px = self.norm_to_pixel(nx, ny)
            dist = float(np.hypot(pos.x() - pt_px.x(), pos.y() - pt_px.y()))
            if dist <= best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)

        # 深色画布背景与圆角边框
        full = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        p.setPen(QPen(QColor('#2c2e34'), 1.0))
        p.setBrush(QColor(BG_CANVAS))
        p.drawRoundedRect(full, 6.0, 6.0)

        r = self.plot_rect()

        # 4×4 辅助网格
        grid_pen = QPen(QColor('#23262d'), 1.0)
        p.setPen(grid_pen)
        for i in range(1, 4):
            gx = r.left() + r.width() * i / 4.0
            gy = r.top() + r.height() * i / 4.0
            p.drawLine(QPointF(gx, r.top()), QPointF(gx, r.bottom()))
            p.drawLine(QPointF(r.left(), gy), QPointF(r.right(), gy))
        p.setPen(QPen(QColor('#2a2d35'), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)

        # 对角基线
        diag_pen = QPen(QColor('#363a44'), 1.1, Qt.DashLine)
        p.setPen(diag_pen)
        p.drawLine(QPointF(r.left(), r.bottom()), QPointF(r.right(), r.top()))

        active_ch = self._owner.active_channel

        # 非激活通道半透明参考细曲线
        for ch in ('rgb', 'r', 'g', 'b'):
            if ch == active_ch:
                continue
            pts = self._owner.channel_points(ch)
            if pts == _IDENTITY_CURVE:
                continue
            lut = pchip_lut(pts, 128)
            c = QColor(self.CHANNEL_COLORS[ch])
            c.setAlpha(105)
            p.setPen(QPen(c, 1.3))
            path = self._build_lut_path(lut, r)
            p.drawPath(path)

        # 当前激活通道的高亮 PCHIP 曲线
        active_pts = self._owner.channel_points(active_ch)
        lut = pchip_lut(active_pts, 256)
        main_color = QColor(ACCENT_ORANGE if active_ch == 'rgb' else self.CHANNEL_COLORS[active_ch])
        path = self._build_lut_path(lut, r)
        p.setPen(QPen(main_color, 2.1))
        p.drawPath(path)

        # 圆形控制点手柄
        for idx, (nx, ny) in enumerate(active_pts):
            pt = self.norm_to_pixel(nx, ny)
            is_focus = idx == self._drag_idx or idx == self._hover_idx
            radius = 6.2 if is_focus else 4.8
            p.setPen(QPen(main_color, 1.8))
            p.setBrush(QColor(ACCENT_ORANGE) if is_focus else QColor('#1b1d22'))
            p.drawEllipse(pt, radius, radius)

        p.end()

    @staticmethod
    def _build_lut_path(lut: np.ndarray, r: QRectF) -> QPainterPath:
        path = QPainterPath()
        count = len(lut)
        if count == 0:
            return path
        denom = max(1, count - 1)
        for i, val in enumerate(lut):
            px = r.left() + (i / denom) * r.width()
            py = r.bottom() - float(val) * r.height()
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        return path

    def mousePressEvent(self, e):
        pos = e.position()
        pts = list(self._owner.channel_points(self._owner.active_channel))
        hit = self._hit_test(pos, pts)

        # 右键点击中间控制点删除
        if e.button() == Qt.RightButton:
            if hit is not None and 0 < hit < len(pts) - 1:
                del pts[hit]
                self._drag_idx = None
                self._hover_idx = None
                self._owner._update_active_points_from_canvas(tuple(pts), commit=True)
                self.update()
            e.accept()
            return

        if e.button() != Qt.LeftButton:
            super().mousePressEvent(e)
            return

        self._suppress_release = False
        self._changed_in_drag = False

        if hit is not None:
            self._drag_idx = hit
            self.update()
            e.accept()
            return

        # 左键点击空白处新增并立即拖拽控制点
        if len(pts) < self.MAX_POINTS:
            nx, ny = self.pixel_to_norm(pos.x(), pos.y())
            if all(abs(nx - p[0]) >= self.MIN_DX for p in pts):
                new_pt = (round(nx, 4), round(ny, 4))
                pts.append(new_pt)
                pts.sort(key=lambda p: p[0])
                self._drag_idx = pts.index(new_pt)
                self._changed_in_drag = True
                self._owner._update_active_points_from_canvas(tuple(pts), commit=False)
                self.update()
        e.accept()

    def mouseMoveEvent(self, e):
        pos = e.position()
        pts = list(self._owner.channel_points(self._owner.active_channel))

        if self._drag_idx is None:
            new_hover = self._hit_test(pos, pts)
            if new_hover != self._hover_idx:
                self._hover_idx = new_hover
                self.setCursor(Qt.PointingHandCursor if new_hover is not None else Qt.CrossCursor)
                self.update()
            return

        idx = self._drag_idx
        if idx < 0 or idx >= len(pts):
            self._drag_idx = None
            return

        nx, ny = self.pixel_to_norm(pos.x(), pos.y())
        ny = round(float(np.clip(ny, 0.0, 1.0)), 4)

        if idx == 0:
            nx = 0.0
        elif idx == len(pts) - 1:
            nx = 1.0
        else:
            lo = pts[idx - 1][0] + self.MIN_DX
            hi = pts[idx + 1][0] - self.MIN_DX
            if lo > hi:
                nx = round((pts[idx - 1][0] + pts[idx + 1][0]) * 0.5, 4)
            else:
                nx = round(float(np.clip(nx, lo, hi)), 4)

        updated = (nx, ny)
        if updated != pts[idx]:
            pts[idx] = updated
            self._changed_in_drag = True
            self._owner._update_active_points_from_canvas(tuple(pts), commit=False)
            self.update()
        e.accept()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            if self._suppress_release:
                self._suppress_release = False
                self._drag_idx = None
                self._changed_in_drag = False
                e.accept()
                return
            was_dragging = self._drag_idx is not None
            changed = self._changed_in_drag
            self._drag_idx = None
            self._changed_in_drag = False
            if was_dragging and changed:
                self._owner._emit_commit()
            self.update()
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            pts = list(self._owner.channel_points(self._owner.active_channel))
            hit = self._hit_test(e.position(), pts)
            if hit is not None and 0 < hit < len(pts) - 1:
                del pts[hit]
                self._drag_idx = None
                self._hover_idx = None
                self._changed_in_drag = False
                self._suppress_release = True
                self._owner._update_active_points_from_canvas(tuple(pts), commit=True)
                self.update()
                e.accept()
                return
        super().mouseDoubleClickEvent(e)


class ToneCurveWidget(QWidget):
    """可视化可拖拽色调曲线控件（支持 RGB / 单通道及四套内置预设）。"""

    liveChanged = Signal(str, object, object, object, object)
    commitChanged = Signal(str, object, object, object, object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._preset_key = 'linear'
        self._curves: dict[str, tuple[tuple[float, float], ...]] = {
            'rgb': _IDENTITY_CURVE,
            'r': _IDENTITY_CURVE,
            'g': _IDENTITY_CURVE,
            'b': _IDENTITY_CURVE,
        }
        self._active_channel = 'rgb'
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # 顶部一行：预设下拉框 + 重置按钮
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.preset_combo = QComboBox(self)
        self.preset_combo.setMinimumWidth(110)
        self.preset_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        for key in ('linear', 'soft_contrast', 'film', 'bright_clear'):
            self.preset_combo.addItem(CURVE_PRESETS[key]['name'], key)
        self.preset_combo.addItem('自定义', 'custom')
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        top_row.addWidget(self.preset_combo, 1)

        self.reset_btn = QPushButton('重置', self)
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.setStyleSheet('padding: 4px 10px; min-height: 18px; font-size: 12px;')
        self.reset_btn.clicked.connect(self.reset_curves)
        top_row.addWidget(self.reset_btn, 0)
        layout.addLayout(top_row)

        # 通道切换胶囊按钮组：RGB / 红 / 绿 / 蓝
        ch_row = QHBoxLayout()
        ch_row.setContentsMargins(0, 0, 0, 0)
        ch_row.setSpacing(4)
        self.channel_group = QButtonGroup(self)
        self.channel_group.setExclusive(True)
        self.channel_buttons: dict[str, QPushButton] = {}

        ch_specs = [
            ('rgb', 'RGB', '#ffae69'),
            ('r', '红', '#e8524a'),
            ('g', '绿', '#4ec468'),
            ('b', '蓝', '#4b7bec'),
        ]
        for key, text, accent in ch_specs:
            btn = QPushButton(text, self)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setStyleSheet(
                f"""
                QPushButton {{
                    background: #26282e;
                    color: #b5b8c2;
                    border: 1px solid #353840;
                    border-radius: 10px;
                    padding: 3px 6px;
                    min-height: 18px;
                    font: 600 12px "Microsoft YaHei UI";
                }}
                QPushButton:hover {{
                    background: #30333b;
                    color: #ffffff;
                }}
                QPushButton:checked {{
                    background: #2f2a27;
                    color: {accent};
                    border: 1px solid {accent};
                }}
                """
            )
            btn.clicked.connect(lambda checked=False, k=key: self.set_active_channel(k))
            self.channel_group.addButton(btn)
            self.channel_buttons[key] = btn
            ch_row.addWidget(btn, 1)

        self.channel_buttons['rgb'].setChecked(True)
        layout.addLayout(ch_row)

        # 曲线画布
        self.canvas = _CurveCanvas(self)
        layout.addWidget(self.canvas)

    @property
    def active_channel(self) -> str:
        return self._active_channel

    def set_active_channel(self, channel: str):
        if channel not in self._curves:
            return
        self._active_channel = channel
        btn = self.channel_buttons[channel]
        if not btn.isChecked():
            btn.setChecked(True)
        self.canvas.update()

    def channel_points(self, channel: str) -> tuple[tuple[float, float], ...]:
        return self._curves[channel]

    def current_state(self) -> tuple[str, tuple, tuple, tuple, tuple]:
        return (
            self._preset_key,
            self._curves['rgb'],
            self._curves['r'],
            self._curves['g'],
            self._curves['b'],
        )

    def _sync_preset_combo(self):
        idx = self.preset_combo.findData(self._preset_key)
        if idx < 0:
            idx = self.preset_combo.findData('custom')
        with QSignalBlocker(self.preset_combo):
            self.preset_combo.setCurrentIndex(idx)

    def _on_preset_changed(self, index: int):
        if self._syncing or index < 0:
            return
        key = self.preset_combo.itemData(index)
        if key == 'custom' or key not in CURVE_PRESETS:
            self._preset_key = 'custom'
            return
        self._preset_key = key
        self._curves['rgb'] = _normalize_curve_points(CURVE_PRESETS[key]['rgb'])
        if key == 'linear':
            self._curves['r'] = _IDENTITY_CURVE
            self._curves['g'] = _IDENTITY_CURVE
            self._curves['b'] = _IDENTITY_CURVE
        self.canvas.update()
        self._emit_live()
        self._emit_commit()

    def reset_curves(self):
        self._preset_key = 'linear'
        for ch in ('rgb', 'r', 'g', 'b'):
            self._curves[ch] = _IDENTITY_CURVE
        self._sync_preset_combo()
        self.canvas.update()
        self._emit_live()
        self._emit_commit()

    def _update_active_points_from_canvas(self, pts: tuple[tuple[float, float], ...], commit: bool):
        self._curves[self._active_channel] = _normalize_curve_points(pts)
        self._preset_key = 'custom'
        self._sync_preset_combo()
        self._emit_live()
        if commit:
            self._emit_commit()

    def _emit_live(self):
        if self._syncing:
            return
        self.liveChanged.emit(*self.current_state())

    def _emit_commit(self):
        if self._syncing:
            return
        self.commitChanged.emit(*self.current_state())

    def set_curves(self, preset_key: str, rgb_pts, r_pts, g_pts, b_pts):
        """静默刷新 UI，不向外发射 liveChanged / commitChanged。"""
        self._syncing = True
        try:
            self._curves['rgb'] = _normalize_curve_points(rgb_pts)
            self._curves['r'] = _normalize_curve_points(r_pts)
            self._curves['g'] = _normalize_curve_points(g_pts)
            self._curves['b'] = _normalize_curve_points(b_pts)
            if preset_key in CURVE_PRESETS:
                expected_rgb = _normalize_curve_points(CURVE_PRESETS[preset_key]['rgb'])
                other_ident = all(
                    self._curves[c] == _IDENTITY_CURVE for c in ('r', 'g', 'b')
                )
                if self._curves['rgb'] == expected_rgb and (preset_key != 'linear' or other_ident):
                    self._preset_key = preset_key
                else:
                    self._preset_key = 'custom'
            else:
                self._preset_key = 'custom'
            self._sync_preset_combo()
            self.canvas.update()
        finally:
            self._syncing = False


class HSLMixerWidget(QWidget):
    """8 通道 HSL 混色器（色相 / 饱和度 / 明亮度）。"""

    liveChanged = Signal(object, object, object)
    commitChanged = Signal(object, object, object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._data: dict[str, list[float]] = {
            'hue': [0.0] * 8,
            'sat': [0.0] * 8,
            'lum': [0.0] * 8,
        }
        self._mode = 'hue'
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # 顶部切换栏：色相 / 饱和度 / 明亮度 + 重置
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(4)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons: dict[str, QPushButton] = {}

        for key, title in (('hue', '色相'), ('sat', '饱和度'), ('lum', '明亮度')):
            btn = QPushButton(title, self)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.setStyleSheet(
                """
                QPushButton {
                    background: #26282e;
                    color: #b5b8c2;
                    border: 1px solid #353840;
                    border-radius: 5px;
                    padding: 3px 6px;
                    min-height: 18px;
                    font: 12px "Microsoft YaHei UI";
                }
                QPushButton:hover {
                    background: #31343d;
                    color: #ffffff;
                }
                QPushButton:checked {
                    background: #3a3027;
                    color: #ffae69;
                    border: 1px solid #ffae69;
                    font-weight: 600;
                }
                """
            )
            btn.clicked.connect(lambda checked=False, m=key: self.set_mode(m))
            self.mode_group.addButton(btn)
            self.mode_buttons[key] = btn
            top_row.addWidget(btn, 1)

        self.mode_buttons['hue'].setChecked(True)

        self.reset_btn = QPushButton('重置', self)
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.setToolTip('重置当前维度；若当前维度已归零则重置全部 HSL')
        self.reset_btn.setStyleSheet('padding: 3px 9px; min-height: 18px; font-size: 12px;')
        self.reset_btn.clicked.connect(self._on_reset_clicked)
        top_row.addWidget(self.reset_btn, 0)
        layout.addLayout(top_row)

        # 8 行紧凑滑块
        self.sliders: list[_NoWheelSlider] = []
        self.value_labels: list[QLabel] = []
        mono_font = QFont('Consolas', 9)
        mono_font.setStyleHint(QFont.Monospace)

        rows_layout = QVBoxLayout()
        rows_layout.setContentsMargins(0, 2, 0, 0)
        rows_layout.setSpacing(4)

        for i in range(len(HSL_CHANNELS)):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)

            dot = _ColorDot(HSL_COLORS[i], diameter=9, parent=self)
            row.addWidget(dot, 0)

            name_lbl = QLabel(HSL_NAMES_CN[i], self)
            name_lbl.setFixedWidth(30)
            name_lbl.setStyleSheet('color: #cfd1d8; font-size: 12px;')
            row.addWidget(name_lbl, 0)

            slider = _NoWheelSlider(-100, 100, default_val=0, parent=self)
            slider.valueChanged.connect(lambda val, idx=i: self._on_slider_changed(idx, val))
            slider.committed.connect(self._on_slider_committed)
            row.addWidget(slider, 1)
            self.sliders.append(slider)

            val_lbl = QLabel('+0', self)
            val_lbl.setFont(mono_font)
            val_lbl.setFixedWidth(36)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(val_lbl, 0)
            self.value_labels.append(val_lbl)

            rows_layout.addLayout(row)

        layout.addLayout(rows_layout)
        self._refresh_sliders_from_mode()

    @property
    def current_mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str):
        if mode not in self._data:
            return
        self._mode = mode
        btn = self.mode_buttons[mode]
        if not btn.isChecked():
            btn.setChecked(True)
        self._refresh_sliders_from_mode()

    def current_tuples(self) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        return (
            tuple(float(v) for v in self._data['hue']),
            tuple(float(v) for v in self._data['sat']),
            tuple(float(v) for v in self._data['lum']),
        )

    def _format_value_label(self, idx: int, val: int):
        lbl = self.value_labels[idx]
        lbl.setText('%+d' % int(val))
        if val != 0:
            lbl.setStyleSheet('color: #ffae69; font-family: Consolas, "Microsoft YaHei UI"; font-size: 12px;')
        else:
            lbl.setStyleSheet('color: #848790; font-family: Consolas, "Microsoft YaHei UI"; font-size: 12px;')

    def _refresh_sliders_from_mode(self):
        self._syncing = True
        try:
            vals = self._data[self._mode]
            for i, slider in enumerate(self.sliders):
                ival = int(round(vals[i]))
                with QSignalBlocker(slider):
                    slider.setValue(ival)
                self._format_value_label(i, ival)
        finally:
            self._syncing = False

    def _on_slider_changed(self, idx: int, val: int):
        self._format_value_label(idx, val)
        if self._syncing:
            return
        self._data[self._mode][idx] = float(val)
        self.liveChanged.emit(*self.current_tuples())

    def _on_slider_committed(self):
        if self._syncing:
            return
        self.commitChanged.emit(*self.current_tuples())

    def reset_current_mode(self):
        self._data[self._mode] = [0.0] * 8
        self._refresh_sliders_from_mode()
        self.liveChanged.emit(*self.current_tuples())
        self.commitChanged.emit(*self.current_tuples())

    def reset_all(self):
        for k in ('hue', 'sat', 'lum'):
            self._data[k] = [0.0] * 8
        self._refresh_sliders_from_mode()
        self.liveChanged.emit(*self.current_tuples())
        self.commitChanged.emit(*self.current_tuples())

    def _on_reset_clicked(self):
        if any(abs(v) > 1e-4 for v in self._data[self._mode]):
            self.reset_current_mode()
        else:
            self.reset_all()

    def set_hsl(self, hue_tuple, sat_tuple, lum_tuple):
        """静默同步 HSL 三组 8 通道数值。"""
        self._syncing = True
        try:
            for key, src in (('hue', hue_tuple), ('sat', sat_tuple), ('lum', lum_tuple)):
                vals = [float(np.clip(float(x), -100.0, 100.0)) for x in (src or ())]
                self._data[key] = (vals + [0.0] * 8)[:8]
            self._refresh_sliders_from_mode()
        finally:
            self._syncing = False


class _MaskLayerRow(QFrame):
    """蒙版列表中的单行条目：启用勾选 + 点击选中 + 右侧删除按钮。"""

    enableToggled = Signal(str, bool)
    rowSelected = Signal(str)
    deleteClicked = Signal(str)

    def __init__(self, layer: MaskLayer, selected: bool, parent: QWidget | None = None):
        super().__init__(parent)
        self.layer_id = layer.id
        self.setObjectName('maskLayerRow')

        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(6)

        self.enable_cb = QCheckBox(self)
        self.enable_cb.setChecked(layer.enabled)
        self.enable_cb.setToolTip('启用/禁用此蒙版层')
        self.enable_cb.toggled.connect(lambda checked: self.enableToggled.emit(self.layer_id, checked))
        layout.addWidget(self.enable_cb, 0)

        dot_prefix = '● ' if layer.has_adjustments() else ''
        self.select_btn = QPushButton(f'{dot_prefix}{layer.name}', self)
        self.select_btn.setCursor(Qt.PointingHandCursor)
        self.select_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.select_btn.setStyleSheet(
            """
            QPushButton {
                background: transparent;
                border: none;
                text-align: left;
                padding: 2px 4px;
                min-height: 18px;
                color: #ededee;
                font: 12px "Microsoft YaHei UI";
            }
            QPushButton:hover {
                color: #ffae69;
            }
            """
        )
        self.select_btn.clicked.connect(lambda: self.rowSelected.emit(self.layer_id))
        layout.addWidget(self.select_btn, 1)

        self.delete_btn = QPushButton('删除', self)
        self.delete_btn.setCursor(Qt.PointingHandCursor)
        self.delete_btn.setStyleSheet(
            """
            QPushButton {
                background: #2a2c32;
                color: #b5b8c2;
                border: 1px solid #3a3d45;
                border-radius: 4px;
                padding: 2px 7px;
                min-height: 16px;
                font: 11px "Microsoft YaHei UI";
            }
            QPushButton:hover {
                background: #4a2a2a;
                color: #ffd6d6;
                border-color: #824646;
            }
            """
        )
        self.delete_btn.clicked.connect(lambda: self.deleteClicked.emit(self.layer_id))
        layout.addWidget(self.delete_btn, 0)

        self.set_selected_style(selected)

    def set_selected_style(self, selected: bool):
        if selected:
            self.setStyleSheet(
                """
                QFrame#maskLayerRow {
                    background: #382e25;
                    border: 1px solid #ffae69;
                    border-radius: 5px;
                }
                """
            )
        else:
            self.setStyleSheet(
                """
                QFrame#maskLayerRow {
                    background: #23252b;
                    border: 1px solid #30333b;
                    border-radius: 5px;
                }
                """
            )

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.rowSelected.emit(self.layer_id)
        super().mousePressEvent(e)


class MaskPanelWidget(QWidget):
    """轻量智能蒙版与渐变蒙版面板。"""

    masksLiveChanged = Signal(object)
    masksCommitChanged = Signal(object)
    overlayToggled = Signal(bool, str)
    selectedMaskChanged = Signal(str)

    _MASK_SPECS = {
        'subject': ('主体/人物', True, 25.0, (0.5, 0.15, 0.5, 0.75)),
        'sky': ('天空', False, 25.0, (0.5, 0.0, 0.5, 0.55)),
        'background': ('背景', False, 25.0, (0.5, 0.15, 0.5, 0.75)),
        'linear': ('线性渐变', False, 30.0, (0.5, 0.15, 0.5, 0.75)),
        'radial': ('径向渐变', False, 30.0, (0.5, 0.5, 0.32, 0.32)),
    }

    _PARAM_DEFS = (
        ('exposure', '局部曝光', -200, 200, 0, True),
        ('highlights', '局部高光', -100, 100, 0, False),
        ('shadows', '局部阴影', -100, 100, 0, False),
        ('temp', '局部色温', -100, 100, 0, False),
        ('saturation', '局部饱和度', -100, 100, 0, False),
        ('clarity', '局部清晰度', -100, 100, 0, False),
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._masks: list[MaskLayer] = []
        self._selected_id: str = ''
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)

        # 1. 顶部快捷新建按钮流（两行紧凑排布）
        self.add_buttons: dict[str, QPushButton] = {}
        btn_style = (
            'QPushButton { background: #282a30; border: 1px solid #393c44; border-radius: 5px; '
            'padding: 4px 6px; min-height: 18px; font: 12px "Microsoft YaHei UI"; color: #e8e9ed; }'
            'QPushButton:hover { background: #37312c; border-color: #ffae69; color: #ffae69; }'
        )
        row1 = QHBoxLayout()
        row1.setSpacing(4)
        for kind, label_text in (
            ('subject', '＋ 主体/人物'),
            ('sky', '＋ 天空'),
            ('background', '＋ 背景'),
        ):
            b = QPushButton(label_text, self)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(btn_style)
            b.clicked.connect(lambda checked=False, k=kind: self.add_mask(k))
            self.add_buttons[kind] = b
            row1.addWidget(b, 1)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(4)
        for kind, label_text in (
            ('linear', '＋ 线性渐变'),
            ('radial', '＋ 径向渐变'),
        ):
            b = QPushButton(label_text, self)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(btn_style)
            b.clicked.connect(lambda checked=False, k=kind: self.add_mask(k))
            self.add_buttons[kind] = b
            row2.addWidget(b, 1)
        layout.addLayout(row2)

        # 2. 当前照片蒙版图层列表
        self.list_scroll = QScrollArea(self)
        self.list_scroll.setWidgetResizable(True)
        self.list_scroll.setFixedHeight(104)
        self.list_scroll.setStyleSheet(
            'QScrollArea { background: #16181c; border: 1px solid #2c2f36; border-radius: 6px; }'
        )
        self.list_container = QWidget()
        self.list_container.setStyleSheet('background: transparent;')
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(5, 5, 5, 5)
        self.list_layout.setSpacing(4)
        self.list_scroll.setWidget(self.list_container)
        self.layer_rows: list[_MaskLayerRow] = []
        layout.addWidget(self.list_scroll)

        # 3. 选中蒙版的选项行
        opts_box = QVBoxLayout()
        opts_box.setContentsMargins(0, 0, 0, 0)
        opts_box.setSpacing(5)

        self.overlay_cb = QCheckBox('显示红色蒙版预览', self)
        self.overlay_cb.toggled.connect(self._on_overlay_toggled)
        opts_box.addWidget(self.overlay_cb)

        sub_opts_row = QHBoxLayout()
        sub_opts_row.setContentsMargins(0, 0, 0, 0)
        sub_opts_row.setSpacing(12)
        self.invert_cb = QCheckBox('反选', self)
        self.invert_cb.toggled.connect(self._on_invert_toggled)
        sub_opts_row.addWidget(self.invert_cb)

        self.skin_cb = QCheckBox('肤色辅助', self)
        self.skin_cb.toggled.connect(self._on_skin_toggled)
        sub_opts_row.addWidget(self.skin_cb)
        sub_opts_row.addStretch(1)
        opts_box.addLayout(sub_opts_row)

        mono_font = QFont('Consolas', 9)
        mono_font.setStyleHint(QFont.Monospace)

        feather_row = QHBoxLayout()
        feather_row.setContentsMargins(0, 0, 0, 0)
        feather_row.setSpacing(6)
        feather_lbl = QLabel('羽化', self)
        feather_lbl.setFixedWidth(58)
        feather_lbl.setStyleSheet('color: #cfd1d8; font-size: 12px;')
        feather_row.addWidget(feather_lbl, 0)

        self.feather_slider = _NoWheelSlider(0, 100, default_val=25, parent=self)
        self.feather_slider.valueChanged.connect(self._on_feather_changed)
        self.feather_slider.committed.connect(self._on_param_committed)
        feather_row.addWidget(self.feather_slider, 1)

        self.feather_val_lbl = QLabel('25', self)
        self.feather_val_lbl.setFont(mono_font)
        self.feather_val_lbl.setFixedWidth(48)
        self.feather_val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.feather_val_lbl.setStyleSheet('color: #9da0a8; font-size: 12px;')
        feather_row.addWidget(self.feather_val_lbl, 0)
        opts_box.addLayout(feather_row)
        layout.addLayout(opts_box)

        # 4. 选中蒙版的 6 个局部调色滑块 + 重置本层参数按钮
        self.param_sliders: dict[str, _NoWheelSlider] = {}
        self.param_labels: dict[str, QLabel] = {}

        params_box = QVBoxLayout()
        params_box.setContentsMargins(0, 2, 0, 0)
        params_box.setSpacing(4)

        for field_name, cn_label, vmin, vmax, vdef, is_ev in self._PARAM_DEFS:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)

            lbl = QLabel(cn_label, self)
            lbl.setFixedWidth(58)
            lbl.setStyleSheet('color: #cfd1d8; font-size: 12px;')
            row.addWidget(lbl, 0)

            slider = _NoWheelSlider(vmin, vmax, default_val=vdef, parent=self)
            slider.valueChanged.connect(
                lambda val, fn=field_name, ev=is_ev: self._on_param_slider_changed(fn, val, ev)
            )
            slider.committed.connect(self._on_param_committed)
            row.addWidget(slider, 1)
            self.param_sliders[field_name] = slider

            val_lbl = QLabel('+0.00' if is_ev else '+0', self)
            val_lbl.setFont(mono_font)
            val_lbl.setFixedWidth(48)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(val_lbl, 0)
            self.param_labels[field_name] = val_lbl
            self._update_param_label_text(field_name, 0, is_ev)

            params_box.addLayout(row)

        layout.addLayout(params_box)

        self.reset_layer_btn = QPushButton('重置本层参数', self)
        self.reset_layer_btn.setCursor(Qt.PointingHandCursor)
        self.reset_layer_btn.setStyleSheet('padding: 4px 10px; min-height: 19px; font-size: 12px;')
        self.reset_layer_btn.clicked.connect(self.reset_selected_layer_params)
        layout.addWidget(self.reset_layer_btn)

        self._rebuild_layer_list()
        self._sync_detail_controls()

    def _selected_index(self) -> int:
        for i, m in enumerate(self._masks):
            if m.id == self._selected_id:
                return i
        return -1

    def selected_layer(self) -> MaskLayer | None:
        idx = self._selected_index()
        return self._masks[idx] if idx >= 0 else None

    def is_overlay_enabled(self) -> bool:
        return self.overlay_cb.isChecked()

    def current_masks(self) -> tuple[MaskLayer, ...]:
        return tuple(self._masks)

    def add_mask(self, kind: str) -> MaskLayer:
        if kind not in self._MASK_SPECS:
            kind = 'subject'
        base_name, skin_default, feather_default, geom_default = self._MASK_SPECS[kind]
        same_count = sum(1 for m in self._masks if m.kind == kind)
        name = base_name if same_count == 0 else f'{base_name} {same_count + 1}'
        layer = MaskLayer(
            kind=kind,
            name=name,
            enabled=True,
            invert=False,
            feather=feather_default,
            skin_boost=skin_default,
            geom=geom_default,
        )
        self._masks.append(layer)
        self._selected_id = layer.id
        self._rebuild_layer_list()
        self._sync_detail_controls()

        self.selectedMaskChanged.emit(self._selected_id)
        if self.is_overlay_enabled():
            self.overlayToggled.emit(True, self._selected_id)
        self._emit_masks(commit=True)
        return layer

    def select_mask(self, layer_id: str):
        if layer_id == self._selected_id:
            return
        if not any(m.id == layer_id for m in self._masks):
            return
        self._selected_id = layer_id
        for row in self.layer_rows:
            row.set_selected_style(row.layer_id == self._selected_id)
        self._sync_detail_controls()
        self.selectedMaskChanged.emit(self._selected_id)
        if self.is_overlay_enabled():
            self.overlayToggled.emit(True, self._selected_id)

    def delete_mask(self, layer_id: str):
        idx = next((i for i, m in enumerate(self._masks) if m.id == layer_id), -1)
        if idx < 0:
            return
        was_selected = self._selected_id == layer_id
        del self._masks[idx]
        if was_selected:
            if self._masks:
                new_idx = min(idx, len(self._masks) - 1)
                self._selected_id = self._masks[new_idx].id
            else:
                self._selected_id = ''
        self._rebuild_layer_list()
        self._sync_detail_controls()
        if was_selected:
            self.selectedMaskChanged.emit(self._selected_id)
            if self.is_overlay_enabled():
                self.overlayToggled.emit(True, self._selected_id)
        self._emit_masks(commit=True)

    def _on_row_enable_toggled(self, layer_id: str, enabled: bool):
        if self._syncing:
            return
        idx = next((i for i, m in enumerate(self._masks) if m.id == layer_id), -1)
        if idx < 0:
            return
        self._masks[idx] = replace(self._masks[idx], enabled=bool(enabled))
        self._emit_masks(commit=True)

    def _on_overlay_toggled(self, checked: bool):
        if self._syncing:
            return
        self.overlayToggled.emit(bool(checked), self._selected_id)

    def _on_invert_toggled(self, checked: bool):
        if self._syncing:
            return
        idx = self._selected_index()
        if idx < 0:
            return
        self._masks[idx] = replace(self._masks[idx], invert=bool(checked))
        self._emit_masks(commit=True)

    def _on_skin_toggled(self, checked: bool):
        if self._syncing:
            return
        idx = self._selected_index()
        if idx < 0:
            return
        self._masks[idx] = replace(self._masks[idx], skin_boost=bool(checked))
        self._emit_masks(commit=True)

    def _on_feather_changed(self, val: int):
        self.feather_val_lbl.setText(str(int(val)))
        if self._syncing:
            return
        idx = self._selected_index()
        if idx < 0:
            return
        self._masks[idx] = replace(self._masks[idx], feather=float(val))
        self._emit_masks(commit=False)

    def _update_param_label_text(self, field_name: str, slider_val: int, is_ev: bool):
        lbl = self.param_labels[field_name]
        if is_ev:
            ev = slider_val / 100.0
            lbl.setText(f'{ev:+.2f}')
        else:
            lbl.setText('%+d' % int(slider_val))
        color = '#ffae69' if slider_val != 0 else '#848790'
        lbl.setStyleSheet(f'color: {color}; font-family: Consolas, "Microsoft YaHei UI"; font-size: 12px;')

    def _on_param_slider_changed(self, field_name: str, val: int, is_ev: bool):
        self._update_param_label_text(field_name, val, is_ev)
        if self._syncing:
            return
        idx = self._selected_index()
        if idx < 0:
            return
        real_val = round(val / 100.0, 3) if is_ev else float(val)
        self._masks[idx] = replace(self._masks[idx], **{field_name: real_val})
        self._refresh_selected_row_title()
        self._emit_masks(commit=False)

    def _on_param_committed(self):
        if self._syncing:
            return
        if self._selected_index() < 0:
            return
        self._emit_masks(commit=True)

    def reset_selected_layer_params(self):
        idx = self._selected_index()
        if idx < 0:
            return
        self._masks[idx] = replace(
            self._masks[idx],
            exposure=0.0,
            highlights=0.0,
            shadows=0.0,
            temp=0.0,
            saturation=0.0,
            clarity=0.0,
        )
        self._sync_detail_controls()
        self._refresh_selected_row_title()
        self._emit_masks(commit=True)

    def _refresh_selected_row_title(self):
        layer = self.selected_layer()
        if layer is None:
            return
        for row in self.layer_rows:
            if row.layer_id == layer.id:
                prefix = '● ' if layer.has_adjustments() else ''
                row.select_btn.setText(f'{prefix}{layer.name}')
                break

    def _rebuild_layer_list(self):
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.layer_rows.clear()

        if not self._masks:
            empty = QLabel('暂无局部蒙版，点击上方快捷按钮新建', self.list_container)
            empty.setAlignment(Qt.AlignCenter)
            empty.setStyleSheet('color: #72757e; font-size: 12px; padding: 16px 4px;')
            self.list_layout.addWidget(empty)
            return

        for layer in self._masks:
            row = _MaskLayerRow(layer, selected=(layer.id == self._selected_id), parent=self.list_container)
            row.enableToggled.connect(self._on_row_enable_toggled)
            row.rowSelected.connect(self.select_mask)
            row.deleteClicked.connect(self.delete_mask)
            self.layer_rows.append(row)
            self.list_layout.addWidget(row)
        self.list_layout.addStretch(1)

    def _sync_detail_controls(self):
        self._syncing = True
        try:
            layer = self.selected_layer()
            has_sel = layer is not None

            self.invert_cb.setEnabled(has_sel)
            self.skin_cb.setEnabled(bool(has_sel and layer.kind == 'subject'))
            self.feather_slider.setEnabled(has_sel)
            self.reset_layer_btn.setEnabled(has_sel)
            for slider in self.param_sliders.values():
                slider.setEnabled(has_sel)

            if not has_sel:
                with QSignalBlocker(self.invert_cb):
                    self.invert_cb.setChecked(False)
                with QSignalBlocker(self.skin_cb):
                    self.skin_cb.setChecked(False)
                with QSignalBlocker(self.feather_slider):
                    self.feather_slider.setValue(25)
                self.feather_val_lbl.setText('25')
                for field_name, _, _, _, _, is_ev in self._PARAM_DEFS:
                    s = self.param_sliders[field_name]
                    with QSignalBlocker(s):
                        s.setValue(0)
                    self._update_param_label_text(field_name, 0, is_ev)
                return

            with QSignalBlocker(self.invert_cb):
                self.invert_cb.setChecked(layer.invert)
            with QSignalBlocker(self.skin_cb):
                self.skin_cb.setChecked(layer.skin_boost)

            f_val = int(round(np.clip(layer.feather, 0.0, 100.0)))
            with QSignalBlocker(self.feather_slider):
                self.feather_slider.setValue(f_val)
            self.feather_val_lbl.setText(str(f_val))

            for field_name, _, vmin, vmax, _, is_ev in self._PARAM_DEFS:
                raw = getattr(layer, field_name)
                sval = int(round(raw * 100.0)) if is_ev else int(round(raw))
                sval = int(np.clip(sval, vmin, vmax))
                s = self.param_sliders[field_name]
                with QSignalBlocker(s):
                    s.setValue(sval)
                self._update_param_label_text(field_name, sval, is_ev)
        finally:
            self._syncing = False

    def _emit_masks(self, commit: bool):
        if self._syncing:
            return
        snap = tuple(self._masks)
        self.masksLiveChanged.emit(snap)
        if commit:
            self.masksCommitChanged.emit(snap)

    def set_masks(self, masks: tuple[MaskLayer, ...]):
        """静默同步蒙版图层集合，不向外发射修改信号。"""
        self._syncing = True
        try:
            self._masks = list(masks or ())
            if not self._masks:
                self._selected_id = ''
            elif not any(m.id == self._selected_id for m in self._masks):
                self._selected_id = self._masks[0].id
            self._rebuild_layer_list()
            self._sync_detail_controls()
        finally:
            self._syncing = False


class SyncModulesDialog(QDialog):
    """批量同步参数弹窗（Copy / Paste / Sync）。"""

    _DEFAULT_CHECKED = frozenset({'wb', 'basic', 'hsl', 'curve', 'geo'})

    def __init__(
        self,
        parent: QWidget | None = None,
        total_active_count: int = 0,
        starred_or_picked_count: int = 0,
    ):
        super().__init__(parent)
        self.setWindowTitle('批量同步调色参数')
        self.setMinimumWidth(380)
        self._total_active = int(total_active_count)
        self._flagged_count = int(starred_or_picked_count)

        self.setStyleSheet(
            """
            QDialog {
                background: #1d1f23;
                color: #ededee;
                font: 13px "Microsoft YaHei UI";
            }
            QFrame#syncCard {
                background: #23252b;
                border: 1px solid #32353d;
                border-radius: 7px;
            }
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # 模块勾选头栏 + 全选/清空按钮
        head_row = QHBoxLayout()
        head_lbl = QLabel('选择要同步的调色模块：', self)
        head_lbl.setStyleSheet('font-weight: 600; color: #f1f2f5;')
        head_row.addWidget(head_lbl, 1)

        self.select_all_btn = QPushButton('全选', self)
        self.select_all_btn.setCursor(Qt.PointingHandCursor)
        self.select_all_btn.setStyleSheet('padding: 3px 10px; min-height: 18px; font-size: 12px;')
        self.select_all_btn.clicked.connect(self.select_all_groups)
        head_row.addWidget(self.select_all_btn, 0)

        self.clear_all_btn = QPushButton('清空', self)
        self.clear_all_btn.setCursor(Qt.PointingHandCursor)
        self.clear_all_btn.setStyleSheet('padding: 3px 10px; min-height: 18px; font-size: 12px;')
        self.clear_all_btn.clicked.connect(self.clear_all_groups)
        head_row.addWidget(self.clear_all_btn, 0)
        root.addLayout(head_row)

        # 7 个 SYNC_GROUPS 模块复选框
        groups_card = QFrame(self)
        groups_card.setObjectName('syncCard')
        groups_layout = QVBoxLayout(groups_card)
        groups_layout.setContentsMargins(12, 10, 12, 10)
        groups_layout.setSpacing(7)

        self.group_checks: dict[str, QCheckBox] = {}
        for key, label_text in SYNC_GROUPS:
            cb = QCheckBox(label_text, groups_card)
            cb.setChecked(key in self._DEFAULT_CHECKED)
            self.group_checks[key] = cb
            groups_layout.addWidget(cb)

        hint_lbl = QLabel('提示：构图裁切与局部蒙版默认不勾选，以防覆盖单张画面构图。', groups_card)
        hint_lbl.setStyleSheet('color: #8b8e97; font-size: 11px; padding-top: 2px;')
        hint_lbl.setWordWrap(True)
        groups_layout.addWidget(hint_lbl)
        root.addWidget(groups_card)

        # 同步目标单选
        target_title = QLabel('同步目标范围：', self)
        target_title.setStyleSheet('font-weight: 600; color: #f1f2f5;')
        root.addWidget(target_title)

        target_card = QFrame(self)
        target_card.setObjectName('syncCard')
        target_layout = QVBoxLayout(target_card)
        target_layout.setContentsMargins(12, 10, 12, 10)
        target_layout.setSpacing(8)

        self.radio_active = QRadioButton(f'全部未剔除照片（{self._total_active} 张）', target_card)
        self.radio_flagged = QRadioButton(f'仅已标记保留/星标照片（{self._flagged_count} 张）', target_card)
        self.radio_active.setChecked(True)
        if self._flagged_count <= 0:
            self.radio_flagged.setEnabled(False)

        target_layout.addWidget(self.radio_active)
        target_layout.addWidget(self.radio_flagged)
        root.addWidget(target_card)

        # 底部确认/取消按钮
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.cancel_btn = QPushButton('取消', self)
        self.cancel_btn.setCursor(Qt.PointingHandCursor)
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)

        self.ok_btn = QPushButton('同步参数', self)
        self.ok_btn.setObjectName('hot')
        self.ok_btn.setCursor(Qt.PointingHandCursor)
        self.ok_btn.setStyleSheet(
            'QPushButton#hot { background: #ffae69; color: #22190f; font-weight: 600; '
            'border: 1px solid #ffae69; border-radius: 6px; padding: 6px 16px; }'
            'QPushButton#hot:hover { background: #ffc18c; }'
        )
        self.ok_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.ok_btn)
        root.addLayout(btn_row)

    def select_all_groups(self):
        for cb in self.group_checks.values():
            cb.setChecked(True)

    def clear_all_groups(self):
        for cb in self.group_checks.values():
            cb.setChecked(False)

    def selected_result(self) -> tuple[set[str], str]:
        groups = {key for key, cb in self.group_checks.items() if cb.isChecked()}
        target = (
            'flagged'
            if (self.radio_flagged.isEnabled() and self.radio_flagged.isChecked())
            else 'active'
        )
        return groups, target


__all__ = [
    'pchip_lut',
    'CollapsibleSection',
    'ToneCurveWidget',
    'HSLMixerWidget',
    'MaskPanelWidget',
    'SyncModulesDialog',
]
