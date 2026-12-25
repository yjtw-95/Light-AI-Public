"""主画布（原图/分屏/快捷键瞬时对比、100%放大、高光暗部溢出警告、白平衡吸管、渐变蒙版交互手柄）、
带溢出警告开关的 RGB 直方图、初筛缩略图徽标绘制与全局暗色工作台样式。
"""
from __future__ import annotations
from PySide6.QtCore import Qt, QPointF, QRectF, QSize, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QIcon, QPixmap, QPolygonF, QImage, QFont
from PySide6.QtWidgets import QWidget, QPushButton, QLabel, QHBoxLayout, QVBoxLayout, QFrame, QSlider
import numpy as np
from PIL import Image

ORANGE = '#ffad63'


def pix(im) -> QPixmap:
    if isinstance(im, np.ndarray):
        arr = np.ascontiguousarray(im, dtype=np.uint8)
        h, w = arr.shape[:2]
        return QPixmap.fromImage(QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy())
    b = im.tobytes()
    return QPixmap.fromImage(QImage(b, im.width, im.height, im.width * 3, QImage.Format.Format_RGB888).copy())


def make_thumb_icon(im, flag: int = 0, rating: int = 0, w: int = 104, h: int = 68) -> QIcon:
    """生成带初筛标记（保留 / 剔除 / 星标）的底部胶片条缩略图图标。"""
    canvas = QPixmap(w, h)
    canvas.fill(QColor('#16171a'))
    p = QPainter(canvas)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    p.setRenderHint(QPainter.Antialiasing)

    if im is not None:
        pm = im if isinstance(im, QPixmap) else pix(im)
        sc = min(w / max(1, pm.width()), h / max(1, pm.height()))
        dw, dh = pm.width() * sc, pm.height() * sc
        target = QRectF((w - dw) / 2, (h - dh) / 2, dw, dh)
        if flag == -1:
            p.setOpacity(0.38)
        p.drawPixmap(target, pm, QRectF(pm.rect()))
        p.setOpacity(1.0)

    font = QFont('Microsoft YaHei UI', 8)
    font.setBold(True)
    p.setFont(font)

    if flag == 1:
        badge = QRectF(4, 4, 38, 16)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(34, 158, 92, 220))
        p.drawRoundedRect(badge, 4, 4)
        p.setPen(QColor('#ffffff'))
        p.drawText(badge, Qt.AlignCenter, '保留')
    elif flag == -1:
        badge = QRectF(4, 4, 38, 16)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(210, 56, 56, 225))
        p.drawRoundedRect(badge, 4, 4)
        p.setPen(QColor('#ffffff'))
        p.drawText(badge, Qt.AlignCenter, '剔除')

    if rating > 0:
        stars = '★' * min(5, int(rating))
        srect = QRectF(4, h - 18, min(w - 8, 12 * rating + 8), 15)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(15, 16, 18, 185))
        p.drawRoundedRect(srect, 3, 3)
        p.setPen(QColor('#ffc45c'))
        p.drawText(srect, Qt.AlignCenter, stars)

    p.end()
    return QIcon(canvas)


def logo(n: int = 64) -> QPixmap:
    out = QPixmap(n, n)
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(n / 64, n / 64)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor('#272221'))
    p.drawRoundedRect(QRectF(0, 0, 64, 64), 14, 14)
    p.translate(32, 32)
    for c in ['#ffd9a6', '#ffb570', '#ff9552', '#ef7048', '#ff9252', '#ffba71']:
        p.setBrush(QColor(c))
        p.drawPolygon(QPolygonF([QPointF(-12, -22), QPointF(11, -22), QPointF(3, -10), QPointF(-18, -10)]))
        p.rotate(60)
    p.end()
    return out


def box(parent=None, vertical=False, pad=0, gap=8):
    layout = (QVBoxLayout if vertical else QHBoxLayout)(parent)
    layout.setContentsMargins(*((pad,) * 4 if isinstance(pad, int) else pad))
    layout.setSpacing(gap)
    return layout


def label(s, style=''):
    a = QLabel(s)
    a.setStyleSheet(style)
    a.setTextFormat(Qt.PlainText)
    return a


def button(s, func, style=''):
    b = QPushButton(s)
    b.setObjectName(style)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(lambda checked=False: func())
    return b


def frame(name='panel'):
    f = QFrame()
    f.setObjectName(name)
    return f


class Slider(QSlider):
    commitValue = Signal(int)

    def mouseDoubleClickEvent(self, e):
        d = self.property('default')
        if d is not None:
            self.setValue(int(d))
            self.commitValue.emit(self.value())

    def mouseReleaseEvent(self, e):
        super().mouseReleaseEvent(e)
        self.commitValue.emit(self.value())

    def wheelEvent(self, e):
        e.ignore()


class Canvas(QWidget):
    wbSampled = Signal(float, float)       # 归一化原图坐标 (u, v) in [0..1]
    zoomChanged = Signal(float, bool)      # (zoom_factor, is_100_pct)
    maskGeomLive = Signal(object)          # 更新后的 geom tuple
    maskGeomCommit = Signal(object)
    cropBoxLive = Signal(object)           # (u0, v0, u1, v1)
    cropBoxCommit = Signal(object)         # (u0, v0, u1, v1)
    spotAdded = Signal(float, float, float)# (u, v, r_norm)
    spotRemoved = Signal(int)              # index in spot_heals

    def __init__(self):
        super().__init__()
        self.mode = 1                      # 0: 原图, 1: 调色后, 2: 划动对比
        self.peek_before = False           # 按住 \ 或 Space 瞬时查看原图
        self.before: QPixmap | None = None
        self.after: QPixmap | None = None
        self.full_after: QPixmap | None = None  # 按需异步加载的 5568x3712 真 1:1 全尺寸像素图
        self._after_arr: np.ndarray | None = None
        self._clip_overlay: QPixmap | None = None
        self.show_shadow_clip = False
        self.show_highlight_clip = False
        self.full_wh: tuple[int, int] | None = None

        self.wb_picker_active = False
        self.mask_handle_kind: str = ''    # '' | 'linear' | 'radial'
        self.mask_handle_geom: tuple[float, ...] | None = None
        self._drag_handle_idx: int = -1

        # 交互式九宫格自由拖拽构图裁切状态
        self.crop_mode: bool = False
        self.crop_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self.crop_ratio_uv: float | None = None  # 归一化空间锁定宽高比 (du / dv)，None 代表自由比例
        self._crop_hit: str = ''
        self._crop_press_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        self._crop_press_uv: tuple[float, float] = (0.5, 0.5)

        # 纪实合规小污点/CMOS灰点轻擦画笔状态
        self.spot_mode: bool = False
        self.spot_radius_norm: float = 0.012
        self.spot_points: tuple[tuple[float, float, float], ...] = ()
        self._hover_pos: QPointF | None = None

        # 双图并排同步缩放比选模式 (Compare View)
        self.compare_mode: bool = False
        self.compare_pm: QPixmap | None = None
        self.compare_label: str = ''
        self.current_label: str = ''

        self.split = 0.5
        self.zoom = 1.0
        self.pan = QPointF()
        self.drag = None
        self.error = False
        self.area = QRectF()
        self.vis = QRectF()
        self.setMinimumSize(300, 200)
        self.setMouseTracking(True)

    def _fit_aspect(self) -> float:
        a = self.after or self.before
        if not a or a.width() <= 0 or a.height() <= 0:
            return 1.0
        return min(max(1.0, self.width() - 36) / a.width(), max(1.0, self.height() - 28) / a.height())

    def _zoom_for_100_pct(self) -> float:
        """计算在屏幕上达到 1:1 真实像素清晰度所需的 zoom 倍率。"""
        a = self.after or self.before
        if not a:
            return 2.0
        asp = max(1e-4, self._fit_aspect())
        # 若有全尺寸宽度（如 5568），100% 对应全尺寸 1:1 视野；否则对应代理图 1:1
        full_ratio = (self.full_wh[0] / max(1, a.width())) if self.full_wh else 1.0
        return float(np.clip(full_ratio / asp, 1.25, 10.0))

    def is_100_percent(self) -> bool:
        target = self._zoom_for_100_pct()
        return abs(self.zoom - target) < 0.08 * target

    def fit(self):
        self.zoom = 1.0
        self.pan = QPointF()
        self.zoomChanged.emit(self.zoom, False)
        self.update()

    def toggle_100(self, anchor: QPointF | None = None):
        if self.is_100_percent() or self.zoom > 1.15:
            self.fit()
            return
        target = self._zoom_for_100_pct()
        old = self.zoom
        self.zoom = target
        if anchor is not None:
            delta = anchor - QPointF(self.rect().center())
            self.pan = delta + (self.pan - delta) * (self.zoom / max(old, 1e-4))
        self.zoomChanged.emit(self.zoom, True)
        self.update()

    def zoom_to_uv(self, u: float, v: float):
        """将画布直接放大至 1:1 真实像素并将归一化坐标 (u, v) 居中（供点击人脸特写卡联动定位）。"""
        a = self.after or self.before
        if not a:
            return
        self.zoom = self._zoom_for_100_pct()
        aspect = self._fit_aspect()
        sw = a.width() * aspect * self.zoom
        sh = a.height() * aspect * self.zoom
        self.pan = QPointF((0.5 - float(u)) * sw, (0.5 - float(v)) * sh)
        self.zoomChanged.emit(self.zoom, True)
        self.update()

    def set_full_res_after(self, im_or_arr):
        """注入后台按需渲染完成的 5568x3712 全尺寸真 1:1 像素图。"""
        if im_or_arr is None:
            self.full_after = None
        elif isinstance(im_or_arr, QPixmap):
            self.full_after = im_or_arr
        else:
            self.full_after = pix(im_or_arr)
        self.update()

    def set_crop_state(self, active: bool, crop_box: tuple[float, float, float, float], target_wh_aspect: float | None):
        self.crop_mode = bool(active)
        if active:
            self.wb_picker_active = False
            self.spot_mode = False
            self.fit()
        self.crop_box = tuple(float(x) for x in crop_box)
        a = self.after or self.before
        if target_wh_aspect is not None and target_wh_aspect > 0 and a and a.width() > 0 and a.height() > 0:
            img_asp = float(a.width()) / float(a.height())
            self.crop_ratio_uv = float(target_wh_aspect) / max(img_asp, 1e-4)
        else:
            self.crop_ratio_uv = None
        self.update()

    def set_spot_mode(self, active: bool, points: tuple[tuple[float, float, float], ...] = ()):
        self.spot_mode = bool(active)
        self.spot_points = tuple(points)
        if active:
            self.wb_picker_active = False
            self.crop_mode = False
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self.update()

    def set_compare_state(self, active: bool, ref_pm: QPixmap | None = None, ref_label: str = '', cur_label: str = ''):
        self.compare_mode = bool(active and ref_pm is not None)
        self.compare_pm = ref_pm if active else None
        self.compare_label = ref_label
        self.current_label = cur_label
        self.update()

    def set_wb_picker(self, active: bool):
        self.wb_picker_active = bool(active)
        if active:
            self.crop_mode = False
            self.spot_mode = False
        self.setCursor(Qt.CrossCursor if self.wb_picker_active else Qt.ArrowCursor)
        self.update()

    def set_clipping_warning(self, show_shadows: bool, show_highlights: bool):
        self.show_shadow_clip = bool(show_shadows)
        self.show_highlight_clip = bool(show_highlights)
        self._rebuild_clip_overlay()
        self.update()

    def set_after_image(self, im_or_arr):
        """设置调色后图像（支持 PIL.Image 或 uint8 ndarray），按需刷新溢出警告遮罩。"""
        self.full_after = None
        if im_or_arr is None:
            self.after = None
            self._after_arr = None
            self._clip_overlay = None
        elif isinstance(im_or_arr, np.ndarray):
            self._after_arr = np.ascontiguousarray(im_or_arr, dtype=np.uint8)
            self.after = pix(self._after_arr)
            self._rebuild_clip_overlay()
        else:
            self._after_arr = np.asarray(im_or_arr, dtype=np.uint8)
            self.after = pix(self._after_arr)
            self._rebuild_clip_overlay()
        self.update()

    def set_active_mask_handle(self, kind: str = '', geom: tuple[float, ...] | None = None):
        if kind in ('linear', 'radial') and geom and len(geom) >= 4:
            self.mask_handle_kind = kind
            self.mask_handle_geom = tuple(float(x) for x in geom[:4])
        else:
            self.mask_handle_kind = ''
            self.mask_handle_geom = None
        self.update()

    def _rebuild_clip_overlay(self):
        self._clip_overlay = None
        if not (self.show_shadow_clip or self.show_highlight_clip) or self._after_arr is None:
            return
        arr = self._after_arr
        h, w = arr.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        if self.show_highlight_clip:
            hi = np.max(arr, axis=2) >= 253
            rgba[hi] = (255, 42, 42, 215)
        if self.show_shadow_clip:
            lo = np.max(arr, axis=2) <= 3
            rgba[lo] = (45, 128, 255, 215)
        qim = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self._clip_overlay = QPixmap.fromImage(qim)

    def _img_to_screen(self, u: float, v: float) -> QPointF:
        return QPointF(self.area.left() + u * self.area.width(), self.area.top() + v * self.area.height())

    def _screen_to_img(self, pt: QPointF) -> tuple[float, float]:
        if self.area.width() <= 1 or self.area.height() <= 1:
            return 0.5, 0.5
        u = float(np.clip((pt.x() - self.area.left()) / self.area.width(), 0.0, 1.0))
        v = float(np.clip((pt.y() - self.area.top()) / self.area.height(), 0.0, 1.0))
        return u, v

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#101113'))
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.Antialiasing)

        if self.before is None and self.after is None:
            p.setPen(QColor('#9a9da3'))
            msg = '照片无法读取，请检查文件。' if getattr(self, 'error', False) else '正在读取照片…'
            p.drawText(self.rect(), Qt.AlignCenter, msg)
            p.end()
            return

        show_orig = (self.mode == 0) or self.peek_before
        base_b = self.after or self.before
        base_a = self.before or self.after
        active_pm = base_a if show_orig else base_b

        # 双图并排同步缩放比选模式（左：锁定基准图，右：当前候选图）
        if self.compare_mode and self.compare_pm is not None and not self.crop_mode:
            self._paint_compare_side_by_side(p, self.compare_pm, active_pm)
            p.end()
            return

        w, h = self.width(), self.height()
        aspect = min(max(1.0, w - 36) / active_pm.width(), max(1.0, h - 28) / active_pm.height())
        scale = aspect * self.zoom
        sw, sh = active_pm.width() * scale, active_pm.height() * scale
        self.pan = QPointF(
            float(np.clip(self.pan.x(), -max(0.0, (sw - w) / 2), max(0.0, (sw - w) / 2))),
            float(np.clip(self.pan.y(), -max(0.0, (sh - h) / 2), max(0.0, (sh - h) / 2))),
        )
        r = QRectF((w - sw) / 2, (h - sh) / 2, sw, sh).translated(self.pan)
        self.area = r

        # 当放大至 >1.28x 且后台已解出 5568x3712 真 1:1 全尺寸图时，直接绘制真 1:1 像素图！
        using_true_1to1 = (
            not show_orig and not self.crop_mode and self.zoom >= 1.28 and self.full_after is not None
        )
        draw_pm = self.full_after if using_true_1to1 else active_pm
        p.drawPixmap(r, draw_pm, QRectF(draw_pm.rect()))

        # 溢出警告叠加（仅在查看调色后画面时显示）
        if not show_orig and self._clip_overlay is not None and self.mode != 0:
            p.drawPixmap(r, self._clip_overlay, QRectF(self._clip_overlay.rect()))

        # 分屏划动对比（当透视/裁切改变了长宽比时，自动按目标框等比对齐对比）
        if self.mode == 2 and not self.peek_before and base_a is not None:
            visible = r.intersected(QRectF(self.rect()))
            self.vis = visible
            x = visible.left() + visible.width() * self.split
            p.save()
            p.setClipRect(QRectF(visible.left(), 0, x - visible.left(), h))
            p.drawPixmap(r, base_a, QRectF(base_a.rect()))
            p.restore()
            p.setPen(QPen(QColor('#ffffff'), 1.6))
            p.drawLine(QPointF(x, visible.top()), QPointF(x, visible.bottom()))
            p.setBrush(QColor('#222326'))
            p.drawEllipse(QPointF(x, h / 2), 15, 15)
            p.drawText(QRectF(x - 15, h / 2 - 16, 30, 30), Qt.AlignCenter, '‹  ›')
            for left_side, s in [(True, '原图'), (False, '调色后')]:
                t = QRectF(visible.left() + 10 if left_side else visible.right() - 76, visible.top() + 10, 66, 26)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(10, 10, 10, 190))
                p.drawRoundedRect(t, 5, 5)
                p.setPen(Qt.white)
                p.drawText(t, Qt.AlignCenter, s)

        # 绘制线性/径向渐变蒙版交互控制手柄
        if not show_orig and not self.crop_mode and self.mask_handle_kind and self.mask_handle_geom:
            self._paint_mask_handles(p)

        # 绘制九宫格自由拖拽构图裁切框
        if self.crop_mode:
            self._paint_crop_overlay(p)

        # 绘制小污点/灰点擦除圆环与画笔准星
        if self.spot_mode:
            self._paint_spot_overlay(p)

        # 右下角真 1:1 原片像素状态角标
        if using_true_1to1:
            badge_r = QRectF(w - 134, h - 36, 120, 24)
            p.setPen(QPen(QColor('#4d8864'), 1.0))
            p.setBrush(QColor(20, 32, 25, 215))
            p.drawRoundedRect(badge_r, 5, 5)
            p.setPen(QColor('#98eeb8'))
            p.drawText(badge_r, Qt.AlignCenter, '● 1:1 真原片像素')

        # 顶部轻提示浮层
        if self.peek_before:
            self._paint_banner(p, '原图瞬时对比（松开按键恢复调色画面）', '#252830')
        elif self.crop_mode:
            self._paint_banner(p, '构图裁切模式：拖动框内平移构图，拖四角/四边缩放（再点“完成构图”或按 R 应用）', '#4b3722')
        elif self.spot_mode:
            self._paint_banner(p, '去灰点/小杂斑：左键点击擦除污点，右键点击圆圈撤销，滚轮调画笔大小', '#263f36')
        elif self.wb_picker_active:
            self._paint_banner(p, '白平衡吸管：点击画面中性灰 / 白墙 / 白衬衫区域采样（右键取消）', '#5e4229')

        p.end()

    def _paint_compare_side_by_side(self, p: QPainter, left_pm: QPixmap, right_pm: QPixmap):
        w, h = self.width(), self.height()
        half_w = max(100.0, (w - 6.0) * 0.5)
        for idx, (pm, title, x_off) in enumerate([
            (left_pm, f'基准锁定：{self.compare_label}', 0.0),
            (right_pm, f'当前照片：{self.current_label}（按 ←/→ 切图同步对比）', half_w + 6.0),
        ]):
            pane = QRectF(x_off, 0.0, half_w, float(h))
            p.save()
            p.setClipRect(pane)
            asp = min(max(1.0, half_w - 20.0) / max(1, pm.width()), max(1.0, h - 24.0) / max(1, pm.height()))
            sc = asp * self.zoom
            sw, sh = pm.width() * sc, pm.height() * sc
            px = float(np.clip(self.pan.x(), -max(0.0, (sw - half_w) * 0.5), max(0.0, (sw - half_w) * 0.5)))
            py = float(np.clip(self.pan.y(), -max(0.0, (sh - h) * 0.5), max(0.0, (sh - h) * 0.5)))
            target_r = QRectF(x_off + (half_w - sw) * 0.5 + px, (h - sh) * 0.5 + py, sw, sh)
            if idx == 1:
                self.area = target_r
                use_1to1 = (self.zoom >= 1.28 and self.full_after is not None and self.mode != 0 and not self.peek_before)
                p.drawPixmap(target_r, self.full_after if use_1to1 else pm, QRectF((self.full_after if use_1to1 else pm).rect()))
            else:
                p.drawPixmap(target_r, pm, QRectF(pm.rect()))
            tag_w = min(half_w - 20.0, float(p.fontMetrics().horizontalAdvance(title) + 22))
            tag_r = QRectF(x_off + 10.0, 10.0, tag_w, 26.0)
            p.setPen(QPen(QColor('#ffae69' if idx == 0 else '#5b606e'), 1.0))
            p.setBrush(QColor(18, 19, 23, 210))
            p.drawRoundedRect(tag_r, 5, 5)
            p.setPen(QColor('#ffc690' if idx == 0 else '#eaecef'))
            p.drawText(tag_r, Qt.AlignCenter, title)
            p.restore()
        p.setPen(QPen(QColor('#353842'), 2.0))
        p.drawLine(QPointF(half_w + 3.0, 0.0), QPointF(half_w + 3.0, float(h)))

    def _crop_screen_rect(self) -> QRectF:
        u0, v0, u1, v1 = self.crop_box
        tl = self._img_to_screen(u0, v0)
        br = self._img_to_screen(u1, v1)
        return QRectF(tl, br).normalized()

    def _paint_crop_overlay(self, p: QPainter):
        if self.area.isEmpty():
            return
        cr = self._crop_screen_rect()
        ar = self.area
        # 四周半透明遮罩
        shade = QColor(0, 0, 0, 158)
        p.fillRect(QRectF(ar.left(), ar.top(), ar.width(), max(0.0, cr.top() - ar.top())), shade)
        p.fillRect(QRectF(ar.left(), cr.bottom(), ar.width(), max(0.0, ar.bottom() - cr.bottom())), shade)
        p.fillRect(QRectF(ar.left(), cr.top(), max(0.0, cr.left() - ar.left()), cr.height()), shade)
        p.fillRect(QRectF(cr.right(), cr.top(), max(0.0, ar.right() - cr.right()), cr.height()), shade)

        # 九宫格三分参考线
        p.setPen(QPen(QColor(255, 255, 255, 115), 1.0, Qt.DashLine))
        for k in (1, 2):
            gx = cr.left() + cr.width() * (k / 3.0)
            gy = cr.top() + cr.height() * (k / 3.0)
            p.drawLine(QPointF(gx, cr.top()), QPointF(gx, cr.bottom()))
            p.drawLine(QPointF(cr.left(), gy), QPointF(cr.right(), gy))

        # 外框与四角加粗手柄
        p.setPen(QPen(QColor('#ffae69'), 2.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(cr)

        hl = min(18.0, cr.width() * 0.15, cr.height() * 0.15)
        p.setPen(QPen(QColor('#ffffff'), 3.2))
        corners = [
            (cr.left(), cr.top(), 1, 1),
            (cr.right(), cr.top(), -1, 1),
            (cr.left(), cr.bottom(), 1, -1),
            (cr.right(), cr.bottom(), -1, -1),
        ]
        for cx, cy, sx, sy in corners:
            p.drawLine(QPointF(cx, cy), QPointF(cx + sx * hl, cy))
            p.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * hl))

    def _paint_spot_overlay(self, p: QPainter):
        if self.area.isEmpty():
            return
        short_scr = min(self.area.width(), self.area.height())
        p.setBrush(Qt.NoBrush)
        for u, v, rn in self.spot_points:
            pt = self._img_to_screen(u, v)
            rad = max(4.0, rn * short_scr)
            p.setPen(QPen(QColor(255, 190, 120, 185), 1.3, Qt.DashLine))
            p.drawEllipse(pt, rad, rad)
        if self._hover_pos is not None and self.area.contains(self._hover_pos):
            rad_cur = max(4.0, self.spot_radius_norm * short_scr)
            p.setPen(QPen(QColor('#7ce0a3'), 1.6))
            p.drawEllipse(self._hover_pos, rad_cur, rad_cur)

    def _paint_banner(self, p: QPainter, text: str, bg: str):
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(text) + 28
        rect = QRectF((self.width() - tw) / 2, 14, tw, 30)
        p.setPen(QPen(QColor('#ffae69'), 1.0))
        p.setBrush(QColor(bg))
        p.drawRoundedRect(rect, 6, 6)
        p.setPen(QColor('#ffffff'))
        p.drawText(rect, Qt.AlignCenter, text)

    def _paint_mask_handles(self, p: QPainter):
        g = self.mask_handle_geom
        if not g:
            return
        pen_main = QPen(QColor('#ffae69'), 1.8)
        pen_dash = QPen(QColor(255, 255, 255, 170), 1.2, Qt.DashLine)
        if self.mask_handle_kind == 'linear':
            p0 = self._img_to_screen(g[0], g[1])
            p1 = self._img_to_screen(g[2], g[3])
            mid = (p0 + p1) * 0.5
            dx, dy = p1.x() - p0.x(), p1.y() - p0.y()
            nx, ny = -dy, dx
            norm = max(1.0, float(np.hypot(nx, ny)))
            ux, uy = (nx / norm) * 90.0, (ny / norm) * 90.0
            p.setPen(pen_dash)
            p.drawLine(QPointF(p0.x() - ux, p0.y() - uy), QPointF(p0.x() + ux, p0.y() + uy))
            p.drawLine(QPointF(p1.x() - ux, p1.y() - uy), QPointF(p1.x() + ux, p1.y() + uy))
            p.setPen(pen_main)
            p.drawLine(p0, p1)
            for pt, col in [(p0, '#ffae69'), (mid, '#ffffff'), (p1, '#eaecef')]:
                p.setPen(QPen(QColor('#151619'), 1.5))
                p.setBrush(QColor(col))
                p.drawEllipse(pt, 6.5, 6.5)
        elif self.mask_handle_kind == 'radial':
            center = self._img_to_screen(g[0], g[1])
            rx = max(8.0, abs(g[2]) * self.area.width())
            ry = max(8.0, abs(g[3]) * self.area.height())
            p.setPen(pen_main)
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(center, rx, ry)
            for pt, col in [
                (center, '#ffae69'),
                (QPointF(center.x() + rx, center.y()), '#ffffff'),
                (QPointF(center.x(), center.y() + ry), '#ffffff'),
            ]:
                p.setPen(QPen(QColor('#151619'), 1.5))
                p.setBrush(QColor(col))
                p.drawEllipse(pt, 6.0, 6.0)

    def wheelEvent(self, e):
        if not (self.before or self.after):
            return
        if self.spot_mode:
            step = 1.15 if e.angleDelta().y() > 0 else (1.0 / 1.15)
            self.spot_radius_norm = float(np.clip(self.spot_radius_norm * step, 0.004, 0.042))
            self.update()
            return
        if self.crop_mode:
            return
        old = self.zoom
        self.zoom = float(np.clip(old * (1.2 ** (e.angleDelta().y() / 120)), 1.0, 10.0))
        delta = e.position() - QPointF(self.rect().center())
        self.pan = delta + (self.pan - delta) * (self.zoom / max(old, 1e-4))
        self.zoomChanged.emit(self.zoom, self.is_100_percent())
        self.update()

    def mouseDoubleClickEvent(self, e):
        if self.wb_picker_active or self.crop_mode or self.spot_mode:
            return
        self.toggle_100(e.position())

    def _hit_test_crop(self, pos: QPointF) -> str:
        if not self.crop_mode or self.area.isEmpty():
            return ''
        cr = self._crop_screen_rect()
        tol = 14.0
        near_l = abs(pos.x() - cr.left()) <= tol
        near_r = abs(pos.x() - cr.right()) <= tol
        near_t = abs(pos.y() - cr.top()) <= tol
        near_b = abs(pos.y() - cr.bottom()) <= tol
        in_x = (cr.left() - tol) <= pos.x() <= (cr.right() + tol)
        in_y = (cr.top() - tol) <= pos.y() <= (cr.bottom() + tol)
        if near_l and near_t:
            return 'tl'
        if near_r and near_t:
            return 'tr'
        if near_l and near_b:
            return 'bl'
        if near_r and near_b:
            return 'br'
        if near_l and in_y:
            return 'l'
        if near_r and in_y:
            return 'r'
        if near_t and in_x:
            return 't'
        if near_b and in_x:
            return 'b'
        if cr.contains(pos):
            return 'move'
        return ''

    def _update_crop_drag(self, pos: QPointF):
        u, v = self._screen_to_img(pos)
        u0, v0, u1, v1 = self._crop_press_box
        pu, pv = self._crop_press_uv
        du, dv = u - pu, v - pv
        min_s = 0.12
        hit = self._crop_hit

        if hit == 'move':
            bw, bh = u1 - u0, v1 - v0
            nu0 = float(np.clip(u0 + du, 0.0, max(0.0, 1.0 - bw)))
            nv0 = float(np.clip(v0 + dv, 0.0, max(0.0, 1.0 - bh)))
            self.crop_box = (round(nu0, 4), round(nv0, 4), round(nu0 + bw, 4), round(nv0 + bh, 4))
            return

        nu0, nv0, nu1, nv1 = u0, v0, u1, v1
        if 'l' in hit:
            nu0 = float(np.clip(u, 0.0, u1 - min_s))
        if 'r' in hit:
            nu1 = float(np.clip(u, u0 + min_s, 1.0))
        if 't' in hit:
            nv0 = float(np.clip(v, 0.0, v1 - min_s))
        if 'b' in hit:
            nv1 = float(np.clip(v, v0 + min_s, 1.0))

        ratio = self.crop_ratio_uv
        if ratio is not None and ratio > 1e-4:
            bw = nu1 - nu0
            bh = nv1 - nv0
            if hit in ('l', 'r'):
                bh = bw / ratio
                cy = 0.5 * (v0 + v1)
                if cy - 0.5 * bh < 0.0:
                    nv0, nv1 = 0.0, min(1.0, bh)
                elif cy + 0.5 * bh > 1.0:
                    nv1, nv0 = 1.0, max(0.0, 1.0 - bh)
                else:
                    nv0, nv1 = cy - 0.5 * bh, cy + 0.5 * bh
                bw = (nv1 - nv0) * ratio
                if hit == 'l':
                    nu0 = max(0.0, nu1 - bw)
                else:
                    nu1 = min(1.0, nu0 + bw)
            elif hit in ('t', 'b'):
                bw = bh * ratio
                cx = 0.5 * (u0 + u1)
                if cx - 0.5 * bw < 0.0:
                    nu0, nu1 = 0.0, min(1.0, bw)
                elif cx + 0.5 * bw > 1.0:
                    nu1, nu0 = 1.0, max(0.0, 1.0 - bw)
                else:
                    nu0, nu1 = cx - 0.5 * bw, cx + 0.5 * bw
                bh = (nu1 - nu0) / ratio
                if hit == 't':
                    nv0 = max(0.0, nv1 - bh)
                else:
                    nv1 = min(1.0, nv0 + bh)
            else:
                # 四角等比缩放：受限于固定锚点到画面边界的最大可行尺度
                anc_u = u1 if 'l' in hit else u0
                anc_v = v1 if 't' in hit else v0
                max_bw = anc_u if 'l' in hit else (1.0 - anc_u)
                max_bh = anc_v if 't' in hit else (1.0 - anc_v)
                want_bw = max(min_s, min(bw, max_bw, max_bh * ratio))
                want_bh = want_bw / ratio
                if want_bh < min_s * 0.8:
                    want_bh = min(max_bh, min_s)
                    want_bw = want_bh * ratio
                nu0 = anc_u - want_bw if 'l' in hit else anc_u
                nu1 = anc_u if 'l' in hit else anc_u + want_bw
                nv0 = anc_v - want_bh if 't' in hit else anc_v
                nv1 = anc_v if 't' in hit else anc_v + want_bh

        self.crop_box = (
            round(float(np.clip(nu0, 0.0, 0.96)), 4),
            round(float(np.clip(nv0, 0.0, 0.96)), 4),
            round(float(np.clip(nu1, 0.04, 1.0)), 4),
            round(float(np.clip(nv1, 0.04, 1.0)), 4),
        )

    def _hit_test_mask_handle(self, pos: QPointF) -> int:
        if not self.mask_handle_kind or not self.mask_handle_geom:
            return -1
        g = self.mask_handle_geom
        if self.mask_handle_kind == 'linear':
            p0 = self._img_to_screen(g[0], g[1])
            p1 = self._img_to_screen(g[2], g[3])
            mid = (p0 + p1) * 0.5
            for idx, pt in enumerate((p0, p1, mid)):
                if np.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= 14.0:
                    return idx
        elif self.mask_handle_kind == 'radial':
            c = self._img_to_screen(g[0], g[1])
            rx = max(8.0, abs(g[2]) * self.area.width())
            ry = max(8.0, abs(g[3]) * self.area.height())
            pts = (c, QPointF(c.x() + rx, c.y()), QPointF(c.x(), c.y() + ry))
            for idx, pt in enumerate(pts):
                if np.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= 14.0:
                    return idx
        return -1

    def mousePressEvent(self, e):
        if self.spot_mode and self.area.contains(e.position()):
            u, v = self._screen_to_img(e.position())
            if e.button() == Qt.RightButton:
                # 右键点击已有污点圆圈删除该点；若附近无点则退出画笔模式
                best_i, best_d = -1, 1e9
                for idx, (su, sv, sr) in enumerate(self.spot_points):
                    d = float(np.hypot(u - su, v - sv))
                    if d <= max(sr * 1.5, 0.022) and d < best_d:
                        best_i, best_d = idx, d
                if best_i >= 0:
                    self.spotRemoved.emit(best_i)
                else:
                    self.set_spot_mode(False)
                return
            if e.button() == Qt.LeftButton:
                self.spotAdded.emit(round(u, 4), round(v, 4), round(self.spot_radius_norm, 4))
                return

        if self.crop_mode and e.button() == Qt.LeftButton:
            hit_c = self._hit_test_crop(e.position())
            if hit_c:
                self.drag = 'crop_box'
                self._crop_hit = hit_c
                self._crop_press_box = self.crop_box
                self._crop_press_uv = self._screen_to_img(e.position())
                return

        if self.wb_picker_active:
            if e.button() == Qt.RightButton:
                self.set_wb_picker(False)
                return
            if e.button() == Qt.LeftButton and self.area.contains(e.position()):
                u, v = self._screen_to_img(e.position())
                self.set_wb_picker(False)
                self.wbSampled.emit(u, v)
                return

        hit = self._hit_test_mask_handle(e.position())
        if e.button() == Qt.LeftButton and hit >= 0:
            self.drag = 'mask_handle'
            self._drag_handle_idx = hit
            self.last = e.position()
            return

        if (
            self.mode == 2
            and not self.vis.isEmpty()
            and (self.zoom == 1.0 or abs(e.position().x() - self.vis.left() - self.vis.width() * self.split) < 20)
        ):
            self.drag = 'split'
        else:
            self.drag = 'pan'
        self.last = e.position()
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        self._hover_pos = e.position()
        if self.spot_mode:
            self.setCursor(Qt.CrossCursor)
            self.update()
            return

        if self.drag == 'crop_box' and self.crop_mode:
            self._update_crop_drag(e.position())
            self.cropBoxLive.emit(self.crop_box)
            self.update()
            return

        if self.crop_mode:
            hc = self._hit_test_crop(e.position())
            cur_map = {
                'tl': Qt.SizeFDiagCursor, 'br': Qt.SizeFDiagCursor,
                'tr': Qt.SizeBDiagCursor, 'bl': Qt.SizeBDiagCursor,
                'l': Qt.SizeHorCursor, 'r': Qt.SizeHorCursor,
                't': Qt.SizeVerCursor, 'b': Qt.SizeVerCursor,
                'move': Qt.SizeAllCursor,
            }
            self.setCursor(cur_map.get(hc, Qt.ArrowCursor))
            return

        if self.wb_picker_active:
            self.setCursor(Qt.CrossCursor)
            return

        if self.drag == 'mask_handle' and self.mask_handle_geom:
            u, v = self._screen_to_img(e.position())
            g = list(self.mask_handle_geom)
            if self.mask_handle_kind == 'linear':
                if self._drag_handle_idx == 0:
                    g[0], g[1] = round(u, 4), round(v, 4)
                elif self._drag_handle_idx == 1:
                    g[2], g[3] = round(u, 4), round(v, 4)
                else:
                    du = (e.position().x() - self.last.x()) / max(1.0, self.area.width())
                    dv = (e.position().y() - self.last.y()) / max(1.0, self.area.height())
                    g[0] = round(float(np.clip(g[0] + du, 0.0, 1.0)), 4)
                    g[1] = round(float(np.clip(g[1] + dv, 0.0, 1.0)), 4)
                    g[2] = round(float(np.clip(g[2] + du, 0.0, 1.0)), 4)
                    g[3] = round(float(np.clip(g[3] + dv, 0.0, 1.0)), 4)
            elif self.mask_handle_kind == 'radial':
                if self._drag_handle_idx == 0:
                    g[0], g[1] = round(u, 4), round(v, 4)
                elif self._drag_handle_idx == 1:
                    g[2] = round(float(np.clip(abs(u - g[0]), 0.04, 0.95)), 4)
                elif self._drag_handle_idx == 2:
                    g[3] = round(float(np.clip(abs(v - g[1]), 0.04, 0.95)), 4)
            self.last = e.position()
            self.mask_handle_geom = tuple(g)
            self.maskGeomLive.emit(self.mask_handle_geom)
            self.update()
            return

        if self.drag == 'split' and not self.vis.isEmpty():
            self.split = float(np.clip((e.position().x() - self.vis.left()) / max(1.0, self.vis.width()), 0.02, 0.98))
            self.update()
        elif self.drag == 'pan':
            self.pan += e.position() - self.last
            self.last = e.position()
            self.update()

        if self._hit_test_mask_handle(e.position()) >= 0:
            self.setCursor(Qt.PointingHandCursor)
        elif self.mode == 2 and self.zoom == 1.0:
            self.setCursor(Qt.SplitHCursor)
        elif self.zoom > 1.0:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def mouseReleaseEvent(self, e):
        if self.drag == 'crop_box' and self.crop_mode:
            self.cropBoxCommit.emit(self.crop_box)
        elif self.drag == 'mask_handle' and self.mask_handle_geom:
            self.maskGeomCommit.emit(self.mask_handle_geom)
        self.drag = None
        self._drag_handle_idx = -1
        self._crop_hit = ''


class Hist(QWidget):
    clippingChanged = Signal(bool, bool)   # (show_shadow_clip, show_highlight_clip)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(78)
        self.data = None
        self.shadow_clip = False
        self.highlight_clip = False
        self.shadow_pct = 0.0
        self.highlight_pct = 0.0
        self.setMouseTracking(True)
        self.setToolTip('点击左上角 ▲ 开启暗部死黑警告，点击右上角 ▲ 开启高光溢出警告（快捷键 J）')

    def set_image(self, im):
        self.data = None
        self.shadow_pct = 0.0
        self.highlight_pct = 0.0
        if im is not None:
            if isinstance(im, np.ndarray):
                pil_im = Image.fromarray(im)
            else:
                pil_im = im
            small = pil_im.resize((320, 210))
            arr = np.asarray(small, dtype=np.uint8)
            mx = np.max(arr, axis=2)
            self.shadow_pct = round(float(np.mean(mx <= 3)) * 100.0, 1)
            self.highlight_pct = round(float(np.mean(mx >= 253)) * 100.0, 1)
            h = np.array(small.histogram()).reshape(3, 128, 2).sum(2) ** 0.53
            self.data = np.minimum(h / max(1.0, float(np.percentile(h, 99))), 1.0)
        self.update()

    def toggle_both_clipping(self):
        nxt = not (self.shadow_clip or self.highlight_clip)
        self.shadow_clip = nxt
        self.highlight_clip = nxt
        self.clippingChanged.emit(self.shadow_clip, self.highlight_clip)
        self.update()

    def _left_btn_rect(self) -> QRectF:
        return QRectF(5, 5, 22, 18)

    def _right_btn_rect(self) -> QRectF:
        return QRectF(self.width() - 27, 5, 22, 18)

    def mousePressEvent(self, e):
        if self._left_btn_rect().contains(e.position()):
            self.shadow_clip = not self.shadow_clip
            self.clippingChanged.emit(self.shadow_clip, self.highlight_clip)
            self.update()
        elif self._right_btn_rect().contains(e.position()):
            self.highlight_clip = not self.highlight_clip
            self.clippingChanged.emit(self.shadow_clip, self.highlight_clip)
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#141518'))
        p.setPen(QColor('#26282d'))
        for i in range(1, 4):
            p.drawLine(self.width() * i // 4, 0, self.width() * i // 4, self.height())
        if self.data is not None:
            p.setRenderHint(QPainter.Antialiasing)
            p.setCompositionMode(QPainter.CompositionMode_Plus)
            h_px = self.height()
            for color, a in zip(['#ea4848', '#35d69b', '#476cfc'], self.data):
                c = QColor(color)
                p.setPen(c)
                c.setAlpha(99)
                p.setBrush(c)
                pts = [QPointF(0, h_px)] + [
                    QPointF(i * self.width() / 127, (h_px - 1) - v * (h_px - 7)) for i, v in enumerate(a)
                ] + [QPointF(self.width(), h_px)]
                p.drawPolygon(QPolygonF(pts))
            p.setCompositionMode(QPainter.CompositionMode_SourceOver)

        # 绘制左上（暗部溢出警告）与右上（高光溢出警告）三角指示器
        for rect, active, warn_col, has_clip in [
            (self._left_btn_rect(), self.shadow_clip, '#388bff', self.shadow_pct >= 0.2),
            (self._right_btn_rect(), self.highlight_clip, '#ff3b3b', self.highlight_pct >= 0.1),
        ]:
            p.setPen(QPen(QColor(warn_col if active else '#454852'), 1.2))
            p.setBrush(QColor(warn_col) if active else QColor(28, 30, 35, 200))
            p.drawRoundedRect(rect, 4, 4)
            cx, cy = rect.center().x(), rect.center().y()
            tri = QPolygonF([QPointF(cx, cy - 4.5), QPointF(cx - 5, cy + 4), QPointF(cx + 5, cy + 4)])
            p.setPen(Qt.NoPen)
            if active:
                p.setBrush(QColor('#ffffff'))
            elif has_clip:
                p.setBrush(QColor(warn_col))
            else:
                p.setBrush(QColor('#858994'))
            p.drawPolygon(tri)

        p.end()


STYLE = """
QWidget {color:#ededee;font: 13px "Microsoft YaHei UI";outline:0;}
QMainWindow,QDialog,QFrame#panel,QScrollArea,QScrollArea>QWidget>QWidget {background:#1d1f23}
QFrame#strip{background:#191a1d;border-top:1px solid #303236}
QFrame#substrip{background:#17181b;border-bottom:1px solid #2b2d31}
QFrame#top{background:#202125;border-bottom:1px solid #303236}
QFrame#stage{background:#101113}
QFrame#card{background:#23252b;border:1px solid #31343d;border-radius:9px}
QFrame#stepcard{background:#1b1d22;border:1px solid #2e3139;border-radius:10px}
QLabel#ai_pill{background:#2c251f;color:#ffc58e;border:1px solid #523e2c;border-radius:10px;padding:2px 10px;font-size:12px}
QPushButton,QComboBox,QLineEdit,QSpinBox{background:#2c2e33;border:1px solid #3b3d43;border-radius:6px;padding:5px 11px;min-height:19px}
QLineEdit,QSpinBox{padding:4px 8px;color:#eee;background:#23252a}
QPushButton:hover,QComboBox:hover,QLineEdit:focus,QSpinBox:focus{background:#383b41;border-color:#555860}
QPushButton:pressed{background:#484a50} QPushButton:disabled{color:#71747c}
QPushButton#hot{background:#ffae69;color:#22190f;font-weight:600;border:1px solid #ffae69}
QPushButton#hot:hover{background:#ffc18c}
QPushButton#hot:disabled{background:#624a39;border-color:#624a39;color:#aca199}
QPushButton#navback{background:#292c33;color:#f2f3f5;border:1px solid #454954;border-radius:7px;padding:5px 12px;font-weight:600}
QPushButton#navback:hover{background:#38332e;color:#ffc692;border-color:#ffae69}
QPushButton#venue{background:#282b32;color:#d6d9e0;border:1px solid #3a3e48;border-radius:8px;padding:7px 8px;min-height:24px;font-weight:600;font-size:13px}
QPushButton#venue:hover{background:#323640;border-color:#585d6b;color:#ffffff}
QPushButton#venue:checked{background:#3d3024;color:#ffc48c;border:1.5px solid #ffae69}
QPushButton#pro_toggle{background:#212329;color:#bfc3ce;border:1px dashed #3e424d;border-radius:8px;padding:7px 10px;font-weight:600}
QPushButton#pro_toggle:hover{background:#2a2d35;color:#ffbe85;border-color:#ffae69}
QPushButton#pro_toggle:checked{background:#292522;color:#ffc48c;border:1px solid #6b523b}
QPushButton#cull_keep{background:#232c27;color:#9be2b5;border:1px solid #355442;border-radius:6px;padding:3px 10px}
QPushButton#cull_keep:hover{background:#2c3d33;color:#ffffff;border-color:#53966e}
QPushButton#cull_drop{background:#2e2426;color:#f2a2a2;border:1px solid #57383c;border-radius:6px;padding:3px 10px}
QPushButton#cull_drop:hover{background:#3f2c2f;color:#ffffff;border-color:#9e535b}
QPushButton#ai_cull{background:#312920;color:#ffc68a;border:1px solid #6e5236;border-radius:6px;padding:3px 11px;font-weight:600}
QPushButton#ai_cull:hover{background:#433526;color:#ffffff;border-color:#ffae69}
QPushButton#ai_cull:disabled{background:#252321;color:#78746e;border-color:#3a3632}
QPushButton#flat,QPushButton#view{background:transparent;color:#b3b6bf;border-color:transparent;padding:4px 8px;}
QPushButton#view:checked,QPushButton#tool:checked{background:#3c332b;color:#ffbe85;border:1px solid #ffae69}
QPushButton#tool{background:#26282e;color:#c9ccd4;border:1px solid #3a3d45;padding:4px 9px}
QPushButton#flat:hover,QPushButton#view:hover,QPushButton#tool:hover{background:#303137;color:white}
QComboBox QAbstractItemView,QMenu{background:#27282d;border:1px solid #484a50;selection-background-color:#4d4036;padding:5px}
QSlider::groove:horizontal{height:4px;border-radius:2px;background:#44464d}
QSlider::handle:horizontal{background:#e7e8ea;width:12px;margin:-4px 0;border-radius:6px}
QSlider::sub-page:horizontal{background:#838791;border-radius:2px}
QSlider#amount::sub-page:horizontal,QSlider#amount::handle:horizontal{background:#ffae69}
QSlider::handle:horizontal:hover{background:#ffae69}
QListWidget{background:#191a1d;border:none;padding:0}
QListWidget::item{background:#24262b;border:2px solid transparent;border-radius:5px;padding:3px;color:#bfc1c8}
QListWidget::item:selected{border-color:#ffae69;background:#3c3229;color:white}
QScrollArea{border:0}
QScrollBar:horizontal,QScrollBar:vertical{background:transparent;height:9px;width:9px}
QScrollBar::handle{background:#54565d;border-radius:4px;min-width:28px;min-height:28px}
QScrollBar::add-line,QScrollBar::sub-line{width:0;height:0}
QToolTip{background:#303136;color:#eee;padding:5px;border:1px solid #46484e}
QProgressBar{border:0;background:#3b3e44;height:5px;border-radius:2px}
QProgressBar::chunk{background:#ffae69}
QCheckBox,QRadioButton{spacing:7px}
"""
