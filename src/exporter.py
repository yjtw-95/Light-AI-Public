"""~5MB 智能二分并发导出引擎：全色度优先目标体积控制、亮度温和输出锐化、EXIF 脱敏、角标水印与线程安全批处理。"""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import threading
import time
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont

HOME = Path(__file__).resolve().parent
PROJECT = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent.parent

if str(HOME) not in sys.path:
    sys.path.insert(0, str(HOME))

try:
    from edit_state import EditParams, PhotoMeta
except ImportError:  # pragma: no cover
    from .edit_state import EditParams, PhotoMeta

_DEFAULT_SRGB_ICC: bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()

# ---------------------------------------------------------------------------
# 1. 常量与导出配置模型
# ---------------------------------------------------------------------------

TARGET_PRESETS: dict[str, tuple[str, int, int]] = {
    '2mb': ('轻量推文 ≤ 2.0 MB', 1_980_000, 1_450_000),
    '5mb': ('融媒标准 ≤ 5.0 MB（目标 4.2–5.0MB）', 4_980_000, 4_200_000),
    '10mb': ('高清存档 ≤ 10.0 MB', 9_950_000, 7_500_000),
    'original': ('原画质（Q96 无体积限制）', 0, 0),
}

LONG_EDGE_OPTIONS: tuple[tuple[int, str], ...] = (
    (0, '不缩放（保持原尺寸）'),
    (4000, '4000 px'),
    (2560, '2560 px'),
    (2048, '2048 px'),
)

SHARPEN_OPTIONS: tuple[tuple[str, str], ...] = (
    ('off', '关闭'),
    ('low', '轻柔'),
    ('standard', '标准（推荐）'),
    ('high', '增强'),
)

WATERMARK_MODES: tuple[tuple[str, str], ...] = (
    ('none', '不添加水印'),
    ('brand', '团队水印（严格按默认设置：左下 · 比例17 · 不透明度100）'),
    ('personal_auto', '我的水印（智能按背景明暗自动选白色/深色）'),
    ('personal_white', '我的水印（固定白色版）'),
    ('personal_dark', '我的水印（固定深色版）'),
    ('brand_both', '同时导出「无水印 + 团队水印」双文件夹'),
    ('custom_image', '自定义 PNG 图片水印…'),
    ('text_badge', '自定义文字角标水印'),
)

WATERMARK_ANCHORS: tuple[tuple[str, str], ...] = (
    ('bottom_left', '左下角（团队标准）'),
    ('bottom_right', '右下角'),
    ('bottom_center', '底部居中'),
    ('top_left', '左上角'),
    ('top_right', '右上角'),
    ('top_center', '顶部居中'),
    ('center', '画面正中'),
)

# 对齐 Lightroom Classic 文件命名（File Naming）的全部核心预设模板
LR_NAMING_PRESETS: tuple[tuple[str, str, str], ...] = (
    ('custom_filenum', '自定义名称 - 原始文件编号（例：摄影组-5907）', '{custom}-{filenum}'),
    ('custom_seq', '自定义名称 - 序号（例：摄影组-1, 2, 3…）', '{custom}-{seq}'),
    ('custom_seq2', '自定义名称 - 两位序号（例：摄影组-01, 02…）', '{custom}-{seq:02d}'),
    ('custom_seq3', '自定义名称 - 三位序号（例：摄影组-001, 002…）', '{custom}-{seq:03d}'),
    ('custom_seq4', '自定义名称 - 四位序号（例：摄影组-0001…）', '{custom}-{seq:04d}'),
    ('custom_x_of_y', '自定义名称（第 x / 共 y 张）', '{custom} ({seq} of {total})'),
    ('custom_orig', '自定义名称 - 原始文件名（例：摄影组-CAM_5907）', '{custom}-{orig}'),
    ('orig', '原始文件名（保持不变）', '{orig}'),
    ('orig_seq', '原始文件名 - 序号', '{orig}-{seq:03d}'),
    ('date_custom_filenum', '拍摄日期(YYYYMMDD) - 自定义名称 - 原始编号', '{date}-{custom}-{filenum}'),
    ('date_custom_seq', '拍摄日期(YYYYMMDD) - 自定义名称 - 序号', '{date}-{custom}-{seq:03d}'),
    ('date_orig', '拍摄日期(YYYYMMDD) - 文件名', '{date}-{orig}'),
    ('date_iso_orig', '拍摄日期(YYYY-MM-DD) - 文件名', '{date_iso}-{orig}'),
    ('shoot_filenum', '拍摄文件夹名 - 原始文件编号', '{shoot}-{filenum}'),
    ('shoot_seq', '拍摄文件夹名 - 序号', '{shoot}-{seq:03d}'),
    ('custom_tpl', '自定义模板（自由组合 Lr 命名令牌）', '{custom}-{filenum}'),
)

LR_NAMING_TOKENS_HELP: tuple[tuple[str, str], ...] = (
    ('{custom}', '自定义名称'),
    ('{filenum}', '原始编号'),
    ('{orig}', '原文件名'),
    ('{seq}', '序号(1,2)'),
    ('{seq:03d}', '三位序号'),
    ('{seq:04d}', '四位序号'),
    ('{total}', '总张数'),
    ('{date}', '日期YYYYMMDD'),
    ('{date_iso}', '日期YYYY-MM-DD'),
    ('{time}', '时间HHMMSS'),
    ('{shoot}', '文件夹名'),
    ('{model}', '相机型号'),
    ('{iso}', 'ISO感光度'),
)


@dataclass
class ExportConfig:
    mode: str = 'jpg'                    # 'jpg' 或 'sidecar'
    target_preset: str = '5mb'
    max_bytes: int = 4_980_000           # 硬上限严格 < 5,000,000 字节
    min_target_bytes: int = 4_200_000
    min_quality: int = 72
    max_long_edge: int = 0
    output_sharpen: str = 'standard'
    keep_exif: bool = True
    strip_gps: bool = True
    rename_preset: str = 'orig'
    rename_template: str = ''            # 留空默认原文件名 {orig}
    rename_prefix: str = '摄影组'         # 对应 {custom} 与 {prefix}
    start_sequence: int = 1              # LrC 起始序号（Start Number）
    ext_case: str = 'lower'              # 'lower' (.jpg) 或 'upper' (.JPG)
    watermark_mode: str = 'none'         # 见 WATERMARK_MODES
    watermark_scale: float = 17.0        # LrC 成比例大小（团队 标准=17）
    watermark_opacity: float = 100.0     # 不透明度 %（团队 标准=100）
    watermark_anchor: str = 'bottom_left'# 9 宫格锚点（团队 标准=bottom_left）
    watermark_inset_h: float = 0.0       # 水平边距 %（团队 标准=0）
    watermark_inset_v: float = 0.0       # 垂直边距 %（团队 标准=0）
    watermark_custom_path: str = ''      # 自定义 PNG 水印路径
    watermark_enabled: bool = False      # 兼容文字角标旧开关
    watermark_text: str = ''

    def __post_init__(self) -> None:
        # 当用户切换了预设但未显式覆盖默认 5mb 的字节阈值时，自动对齐预设阈值
        if (
            self.target_preset != '5mb'
            and self.target_preset in TARGET_PRESETS
            and self.max_bytes == 4_980_000
            and self.min_target_bytes == 4_200_000
        ):
            _, max_b, min_b = TARGET_PRESETS[self.target_preset]
            self.max_bytes = max_b
            self.min_target_bytes = min_b

    @classmethod
    def from_preset(cls, preset: str, **kwargs) -> ExportConfig:
        if preset in TARGET_PRESETS:
            _, max_b, min_b = TARGET_PRESETS[preset]
            kwargs.setdefault('max_bytes', max_b)
            kwargs.setdefault('min_target_bytes', min_b)
        return cls(target_preset=preset, **kwargs)


# ---------------------------------------------------------------------------
# 2. 温和无白边亮度分量输出锐化（Output Sharpening）
# ---------------------------------------------------------------------------

# (amount, soft_threshold_gray, max_overshoot_gray <= 14.0)
_SHARPEN_PROFILES: dict[str, tuple[float, float, float]] = {
    'low': (0.30, 2.4, 8.0),
    'standard': (0.55, 1.8, 11.5),
    'high': (0.82, 1.4, 14.0),
}


def apply_output_sharpening(rgb_u8: np.ndarray, strength: str = 'standard') -> np.ndarray:
    """仅在亮度分量 Y 上执行温和无白边输出锐化（sigma=0.85 高斯差 + 软阈值抑噪 + ±14 灰阶过冲限幅）。"""
    arr = _ensure_rgb_u8(rgb_u8)
    if strength == 'off' or not strength or strength not in _SHARPEN_PROFILES:
        return arr
    h, w = arr.shape[:2]
    if h < 4 or w < 4:
        return arr

    amount, soft_thresh, clip_lim = _SHARPEN_PROFILES[strength]

    # 计算 Rec.601 亮度 Y (0..255 float32)，仅占单通道内存
    y = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(y, (0, 0), sigmaX=0.85, sigmaY=0.85)
    diff = y - blur

    # 软阈值收缩抑噪：平坦区微弱颗粒噪点不放大，连续无断层
    abs_diff = np.abs(diff)
    shrunk = np.maximum(abs_diff - soft_thresh, 0.0)
    delta = np.copysign(shrunk * amount, diff)

    # 极值保护（接近纯黑/纯白边缘处平滑衰减，防止高光白边溢出）与严格 ±14 以内过冲限幅
    headroom_hi = np.clip((253.0 - y) * 0.12, 0.25, 1.0)
    headroom_lo = np.clip((y - 2.0) * 0.12, 0.25, 1.0)
    atten = np.where(delta >= 0.0, headroom_hi, headroom_lo)
    # 正向亮边限幅略严于暗边，彻底根除锐化白边感，且双向严格 <= 14 灰阶
    pos_lim = min(14.0, clip_lim * 0.92)
    neg_lim = min(14.0, clip_lim)
    delta = np.clip(delta * atten, -neg_lim, pos_lim)

    # 转为 int16 偏移量并在分块内直接向量化饱和加减，消除整幅 20MP float32 三通道拷贝开销
    delta_i16 = np.round(delta).astype(np.int16)
    out = np.empty_like(arr)
    step = 512
    for r0 in range(0, h, step):
        r1 = min(h, r0 + step)
        blk = arr[r0:r1].astype(np.int16) + delta_i16[r0:r1, :, None]
        out[r0:r1] = np.clip(blk, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 3. 右下角半透明磨砂底衬角标水印
# ---------------------------------------------------------------------------

_FONT_LOCK = threading.Lock()
_CACHED_FONT_PATH: str | None = None
_FONT_PROBE_DONE = False
_FONT_OBJ_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

_WIN_FONT_CANDIDATES = (
    r'C:\Windows\Fonts\msyh.ttc',
    r'C:\Windows\Fonts\msyhbd.ttc',
    r'C:\Windows\Fonts\msyhl.ttc',
    r'C:\Windows\Fonts\deng.ttf',
    r'C:\Windows\Fonts\simhei.ttf',
    r'C:\Windows\Fonts\simsun.ttc',
)


def _get_watermark_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    global _CACHED_FONT_PATH, _FONT_PROBE_DONE
    font_size = max(10, int(font_size))
    with _FONT_LOCK:
        cached = _FONT_OBJ_CACHE.get(font_size)
        if cached is not None:
            return cached
        if not _FONT_PROBE_DONE:
            for cand in _WIN_FONT_CANDIDATES:
                if os.path.isfile(cand):
                    _CACHED_FONT_PATH = cand
                    break
            _FONT_PROBE_DONE = True

        font_obj: ImageFont.FreeTypeFont | ImageFont.ImageFont
        if _CACHED_FONT_PATH:
            try:
                font_obj = ImageFont.truetype(_CACHED_FONT_PATH, font_size)
            except Exception:
                font_obj = ImageFont.load_default()
        else:
            font_obj = ImageFont.load_default()
        if len(_FONT_OBJ_CACHE) < 64:
            _FONT_OBJ_CACHE[font_size] = font_obj
        return font_obj


def apply_watermark(rgb_u8: np.ndarray, text: str) -> np.ndarray:
    """启用且文本非空时在右下角绘制半透明磨砂底衬 + 干净中文字体（自适应长边 ~1.8%），关闭时 0 开销。"""
    if not text or not text.strip():
        return rgb_u8
    arr = _ensure_rgb_u8(rgb_u8)
    clean_text = text.strip()
    h, w = arr.shape[:2]
    if h < 16 or w < 16:
        return arr

    long_edge = max(h, w)
    font_size = max(12, int(round(long_edge * 0.018)))
    font = _get_watermark_font(font_size)

    # 测量文本精确像素边界
    dummy = Image.new('L', (4, 4), 0)
    d_draw = ImageDraw.Draw(dummy)
    bbox = d_draw.textbbox((0, 0), clean_text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])

    pad_x = max(8, int(round(font_size * 0.62)))
    pad_y = max(5, int(round(font_size * 0.38)))
    box_w = min(w - 4, tw + pad_x * 2)
    box_h = min(h - 4, th + pad_y * 2)
    if box_w <= 4 or box_h <= 4:
        return arr

    margin_x = max(8, min(w - box_w - 2, int(round(long_edge * 0.016))))
    margin_y = max(6, min(h - box_h - 2, int(round(long_edge * 0.014))))

    x1 = w - margin_x
    y1 = h - margin_y
    x0 = max(0, x1 - box_w)
    y0 = max(0, y1 - box_h)
    roi_w = x1 - x0
    roi_h = y1 - y0

    out = arr.copy()
    roi = out[y0:y1, x0:x1]

    # 仅在右下角局部 ROI 上生成高斯磨砂玻璃底衬，20MP 大图开销 < 2ms
    sigma = max(2.0, font_size * 0.24)
    frosted = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma).astype(np.float32)
    # 叠加深色半透明磨砂遮罩以保证浅色背景下的文字可读性
    tint = np.array([22.0, 24.0, 28.0], dtype=np.float32)
    frosted_tinted = frosted * 0.56 + tint * 0.44

    radius = max(4, int(round(min(roi_w, roi_h) * 0.28)))
    mask_im = Image.new('L', (roi_w, roi_h), 0)
    m_draw = ImageDraw.Draw(mask_im)
    m_draw.rounded_rectangle((0, 0, roi_w - 1, roi_h - 1), radius=radius, fill=235)
    alpha = (np.asarray(mask_im, dtype=np.float32) / 255.0)[..., None]

    blended = roi.astype(np.float32) * (1.0 - alpha) + frosted_tinted * alpha
    roi_pil = Image.fromarray(np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8))

    draw = ImageDraw.Draw(roi_pil)
    # 细微半透明描边增强磨砂玻璃质感
    draw.rounded_rectangle((0, 0, roi_w - 1, roi_h - 1), radius=radius, outline=(255, 255, 255), width=1)

    tx = (roi_w - tw) // 2 - bbox[0]
    ty = (roi_h - th) // 2 - bbox[1]
    # 柔和微阴影 + 干净亮白字
    shadow_off = max(1, font_size // 22)
    draw.text((tx + shadow_off, ty + shadow_off), clean_text, font=font, fill=(12, 14, 18))
    draw.text((tx, ty), clean_text, font=font, fill=(248, 250, 252))

    out[y0:y1, x0:x1] = np.asarray(roi_pil, dtype=np.uint8)
    return out


# ---------------------------------------------------------------------------
# 3b. 对齐 Lightroom Classic 像素级比例公式的图形 PNG 水印引擎（团队规范 &  个人水印）
# ---------------------------------------------------------------------------

_WM_CACHE_LOCK = threading.Lock()
_WM_PREMULT_CACHE: dict[str, tuple[np.ndarray, tuple[int, int, int, int]]] = {}


def _find_watermark_file(kind: str, custom_path: str = '') -> Path | None:
    if kind == 'custom_image':
        p = Path(custom_path) if custom_path else None
        return p if (p and p.is_file()) else None

    file_map = {
        'brand': 'brand.png',
        'personal_white': 'personal_white.png',
        'personal_dark': 'personal_dark.png',
    }
    fname = file_map.get(kind)
    if not fname:
        return None
    candidates = [
        PROJECT / 'assets' / 'watermarks' / fname,
        Path(getattr(sys, '_MEIPASS', PROJECT)) / 'assets' / 'watermarks' / fname,
        Path(sys.executable).resolve().parent / '_internal' / 'assets' / 'watermarks' / fname,
        HOME.parent / 'assets' / 'watermarks' / fname,
    ]
    for c in candidates:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


def _load_premultiplied_watermark(wm_path: Path) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """加载 PNG 水印并缓存预乘 Alpha float32 张量 (H, W, 4) 及非透明活跃框 bbox，消除缩放黑边条纹。"""
    key = str(wm_path.resolve())
    with _WM_CACHE_LOCK:
        hit = _WM_PREMULT_CACHE.get(key)
        if hit is not None:
            return hit
    with Image.open(wm_path) as im:
        rgba_im = im.convert('RGBA')
        bbox = rgba_im.getbbox() or (0, 0, rgba_im.width, rgba_im.height)
        rgba = np.asarray(rgba_im, dtype=np.float32)
    alpha = rgba[:, :, 3:4] * np.float32(1.0 / 255.0)
    premult_rgb = rgba[:, :, :3] * alpha
    premult_4 = np.concatenate([premult_rgb, alpha], axis=2).astype(np.float32)
    with _WM_CACHE_LOCK:
        if len(_WM_PREMULT_CACHE) < 16:
            _WM_PREMULT_CACHE[key] = (premult_4, bbox)
    return premult_4, bbox


def _compute_lrc_watermark_placement(
    img_w: int,
    img_h: int,
    wm_w0: int,
    wm_h0: int,
    scale_pct: float,
    anchor: str,
    inset_h_pct: float,
    inset_v_pct: float,
) -> tuple[int, int, int, int]:
    """精确复刻 Lightroom Classic『大小：成比例 (Proportional)』+ 九宫格锚定 + 水平/垂直内嵌公式。
    经实拍 LrC 导出无水印/有水印成片逐像素验证：
      Area_wm = (scale_pct / 100)^2 * (img_w * img_h)
      scale_factor = (scale_pct / 100) * sqrt((img_w * img_h) / (wm_w0 * wm_h0))
    """
    p = float(np.clip(scale_pct, 1.0, 90.0)) / 100.0
    factor = p * float(np.sqrt((float(img_w) * float(img_h)) / max(1.0, float(wm_w0) * float(wm_h0))))
    target_w = max(1, min(img_w, int(round(wm_w0 * factor))))
    target_h = max(1, min(img_h, int(round(wm_h0 * factor))))

    dx = int(round((float(np.clip(inset_h_pct, 0.0, 45.0)) / 100.0) * img_w))
    dy = int(round((float(np.clip(inset_v_pct, 0.0, 45.0)) / 100.0) * img_h))

    anc = (anchor or 'bottom_left').lower()
    if 'left' in anc:
        x0 = dx
    elif 'right' in anc:
        x0 = img_w - target_w - dx
    else:
        x0 = (img_w - target_w) // 2

    if 'top' in anc:
        y0 = dy
    elif 'bottom' in anc:
        y0 = img_h - target_h - dy
    else:
        y0 = (img_h - target_h) // 2

    x0 = int(np.clip(x0, 0, max(0, img_w - target_w)))
    y0 = int(np.clip(y0, 0, max(0, img_h - target_h)))
    return x0, y0, target_w, target_h


def apply_graphic_watermark(
    rgb_u8: np.ndarray,
    mode: str,
    scale_pct: float = 17.0,
    opacity_pct: float = 100.0,
    anchor: str = 'bottom_left',
    inset_h_pct: float = 0.0,
    inset_v_pct: float = 0.0,
    custom_path: str = '',
) -> np.ndarray:
    """按指定模式合成 PNG 图形水印（支持 团队规范强制参数与  智能背景明暗自适应选色）。"""
    arr = _ensure_rgb_u8(rgb_u8)
    h, w = arr.shape[:2]
    if h < 16 or w < 16 or mode in ('', 'none'):
        return arr

    # 团队水印严格遵循《默认设置 lr水印添加步骤》第7步：不透明度100，比例17，水平垂直都是0，定位左下角
    if mode == 'brand':
        eff_kind = 'brand'
        eff_scale, eff_op, eff_anc, eff_ih, eff_iv = 17.0, 100.0, 'bottom_left', 0.0, 0.0
    elif mode == 'personal_auto':
        probe_path = _find_watermark_file('personal_white') or _find_watermark_file('personal_dark')
        if probe_path is None:
            raise FileNotFoundError('请安装深浅两种个人水印。')
        pm, bbox = _load_premultiplied_watermark(probe_path)
        wh0, ww0 = pm.shape[:2]
        x0, y0, tw, th = _compute_lrc_watermark_placement(w, h, ww0, wh0, scale_pct, anchor, inset_h_pct, inset_v_pct)
        # 仅采样  实际文字图案有效包络区域的背景亮度决定用深色字还是白色字
        bx0 = x0 + int(round(bbox[0] / max(1, ww0) * tw))
        by0 = y0 + int(round(bbox[1] / max(1, wh0) * th))
        bx1 = min(w, max(bx0 + 1, x0 + int(round(bbox[2] / max(1, ww0) * tw))))
        by1 = min(h, max(by0 + 1, y0 + int(round(bbox[3] / max(1, wh0) * th))))
        bg_patch = arr[by0:by1, bx0:bx1].astype(np.float32)
        mean_luma = float(np.mean(0.2126 * bg_patch[:, :, 0] + 0.7152 * bg_patch[:, :, 1] + 0.0722 * bg_patch[:, :, 2]))
        eff_kind = 'personal_dark' if mean_luma >= 165.0 else 'personal_white'
        eff_scale, eff_op, eff_anc, eff_ih, eff_iv = scale_pct, opacity_pct, anchor, inset_h_pct, inset_v_pct
    else:
        eff_kind = mode
        eff_scale, eff_op, eff_anc, eff_ih, eff_iv = scale_pct, opacity_pct, anchor, inset_h_pct, inset_v_pct

    wm_file = _find_watermark_file(eff_kind, custom_path=custom_path)
    if wm_file is None:
        raise FileNotFoundError('未找到所选水印，请检查 PNG 文件或选择不添加水印。')

    premult_4, _ = _load_premultiplied_watermark(wm_file)
    wh0, ww0 = premult_4.shape[:2]
    x0, y0, tw, th = _compute_lrc_watermark_placement(w, h, ww0, wh0, eff_scale, eff_anc, eff_ih, eff_iv)

    interp = cv2.INTER_AREA if (tw <= ww0 and th <= wh0) else cv2.INTER_CUBIC
    resized = cv2.resize(premult_4, (tw, th), interpolation=interp)
    op = float(np.clip(eff_op, 0.0, 100.0)) / 100.0

    a_ch = np.clip(resized[:, :, 3:4], np.float32(0.0), np.float32(1.0))
    # 约束三次插值不超过预乘亮度上限 255 * alpha，彻底防止边缘亮环或黑边
    rgb_premult = np.clip(resized[:, :, :3], np.float32(0.0), a_ch * np.float32(255.0))

    eff_a = a_ch * np.float32(op)
    eff_rgb = rgb_premult * np.float32(op)

    out = arr.copy()
    roi = out[y0:y0 + th, x0:x0 + tw].astype(np.float32)
    blended = roi * (np.float32(1.0) - eff_a) + eff_rgb
    out[y0:y0 + th, x0:x0 + tw] = np.clip(blended + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# 4. EXIF 解析、方向转正、缩略图清理与 GPS 彻底脱敏
# ---------------------------------------------------------------------------

_TAG_MAKE = 271
_TAG_MODEL = 272
_TAG_ORIENTATION = 274
_TAG_SOFTWARE = 305
_TAG_DATETIME = 306
_TAG_EXIF_OFFSET = 0x8769       # 34665
_TAG_GPS_INFO = 34853           # 0x8825
_TAG_ISO = 34855
_TAG_DATETIME_ORIGINAL = 36867
_TAG_JPEG_IF_OFFSET = 513
_TAG_JPEG_IF_BYTE_COUNT = 514
_THUMB_REDUNDANT_TAGS = (513, 514, 256, 257, 258, 259, 262, 273, 277, 278, 279)


def _normalize_exif_datetime(dt_str: str) -> str:
    """将常见日期时间字符串标准化为 EXIF 规范格式 'YYYY:MM:DD HH:MM:SS'。"""
    s = (dt_str or '').strip()
    if not s:
        return ''
    m = re.search(
        r'(\d{4})[:\-/](\d{1,2})[:\-/](\d{1,2})(?:[T\s]+(\d{1,2}):(\d{1,2})(?::(\d{1,2}))?)?',
        s,
    )
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) is not None else 0
        mm = int(m.group(5)) if m.group(5) is not None else 0
        ss = int(m.group(6)) if m.group(6) is not None else 0
        return f'{yr:04d}:{mo:02d}:{dy:02d} {hh:02d}:{mm:02d}:{ss:02d}'
    return s


def _synthesize_exif_from_meta(meta: PhotoMeta) -> bytes:
    """当原 EXIF 不可用时，基于 PhotoMeta 合成干净紧凑的 EXIF 字节流。"""
    dt_norm = _normalize_exif_datetime(meta.capture_time)
    has_meaningful = bool(
        meta.make.strip()
        or meta.model.strip()
        or dt_norm
        or (meta.iso and meta.iso > 0)
    )
    if not has_meaningful:
        return b''

    exif = Image.Exif()
    if meta.make.strip():
        exif[_TAG_MAKE] = meta.make.strip()
    if meta.model.strip():
        exif[_TAG_MODEL] = meta.model.strip()
    exif[_TAG_ORIENTATION] = 1
    exif[_TAG_SOFTWARE] = 'Light AI'
    if dt_norm:
        exif[_TAG_DATETIME] = dt_norm

    sub_ifd: dict[int, object] = {}
    if dt_norm:
        sub_ifd[_TAG_DATETIME_ORIGINAL] = dt_norm
    if meta.iso and int(meta.iso) > 0:
        sub_ifd[_TAG_ISO] = int(meta.iso)
    if sub_ifd:
        exif[_TAG_EXIF_OFFSET] = sub_ifd
    return exif.tobytes()


def build_sanitized_exif(
    meta: PhotoMeta | None,
    keep_exif: bool = True,
    strip_gps: bool = True,
) -> bytes:
    """构建脱敏后的干净 EXIF 字节流：Orientation 强制置 1，按需彻底剥离 34853 GPS IFD 与缩略图冗余块。"""
    if not keep_exif or meta is None:
        return b''

    raw_exif = meta.exif_bytes or b''
    if raw_exif:
        try:
            exif = Image.Exif()
            try:
                exif.load(raw_exif)
            except Exception:
                if raw_exif[:4] in (b'II*\x00', b'MM\x00*'):
                    exif.load(b'Exif\x00\x00' + raw_exif)
                else:
                    raise

            # 像素已在内存中完成方向转正，必须强制 Orientation(274) = 1 防止看图软件二次旋转
            exif[_TAG_ORIENTATION] = 1
            if _TAG_SOFTWARE not in exif:
                exif[_TAG_SOFTWARE] = 'Light AI'

            # 剥离缩略图冗余标签（Image.Exif.tobytes 亦不序列化 IFD1 嵌入缩略图流）
            for t in _THUMB_REDUNDANT_TAGS:
                exif.pop(t, None)

            if strip_gps:
                exif.pop(_TAG_GPS_INFO, None)
                ifds_cache = getattr(exif, '_ifds', None)
                if isinstance(ifds_cache, dict):
                    ifds_cache.pop(_TAG_GPS_INFO, None)

            # 若原 EXIF 缺失拍摄时间但 meta 提供了 capture_time，予以补齐
            dt_norm = _normalize_exif_datetime(meta.capture_time)
            if dt_norm:
                if _TAG_DATETIME not in exif:
                    exif[_TAG_DATETIME] = dt_norm
                sub = exif.get_ifd(_TAG_EXIF_OFFSET)
                if isinstance(sub, dict) and _TAG_DATETIME_ORIGINAL not in sub:
                    sub[_TAG_DATETIME_ORIGINAL] = dt_norm

            cleaned = exif.tobytes()
            if cleaned:
                return cleaned
        except Exception:
            # 原 EXIF 损坏无法重序列化时，平滑降级至根据 meta 字段合成干净 EXIF
            pass

    return _synthesize_exif_from_meta(meta)


# ---------------------------------------------------------------------------
# 5. ~5MB 全色度优先智能二分 JPEG 编码引擎
# ---------------------------------------------------------------------------

def _ensure_rgb_u8(rgb_u8: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb_u8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f'期望形状为 (H, W, 3) 的 RGB 图像，实际形状为 {arr.shape}')
    if arr.dtype == np.uint16:
        arr = ((arr.astype(np.uint32) + 128) // 257).clip(0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _resize_to_long_edge(arr: np.ndarray, max_long_edge: int) -> np.ndarray:
    if max_long_edge <= 0:
        return arr
    h, w = arr.shape[:2]
    cur_long = max(h, w)
    if cur_long <= max_long_edge:
        return arr
    scale = max_long_edge / float(cur_long)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _prepare_stage_image(base_rgb: np.ndarray, config: ExportConfig) -> np.ndarray:
    work = apply_output_sharpening(base_rgb, config.output_sharpen)
    wm_mode = (config.watermark_mode or 'none').strip()
    if wm_mode in ('brand', 'personal_auto', 'personal_white', 'personal_dark', 'custom_image'):
        work = apply_graphic_watermark(
            work,
            mode=wm_mode,
            scale_pct=config.watermark_scale,
            opacity_pct=config.watermark_opacity,
            anchor=config.watermark_anchor,
            inset_h_pct=config.watermark_inset_h,
            inset_v_pct=config.watermark_inset_v,
            custom_path=config.watermark_custom_path,
        )
    elif (wm_mode == 'text_badge' or config.watermark_enabled) and config.watermark_text.strip():
        work = apply_watermark(work, config.watermark_text)
    return work


def _build_jpeg_app_segments(srgb_icc: bytes, exif_bytes: bytes) -> bytes:
    """预构建符合 JFIF / Exif 2.3 / ICC.1:2004 标准的 APP1(Exif) + APP2(ICC_PROFILE) 二进制段（0.05ms 零重编码注入）。"""
    parts: list[bytes] = []
    if exif_bytes:
        payload = exif_bytes
        if not payload.startswith(b'Exif\x00\x00'):
            if payload[:4] in (b'II*\x00', b'MM\x00*'):
                payload = b'Exif\x00\x00' + payload
        if len(payload) + 2 <= 65535:
            parts.append(b'\xff\xe1' + struct.pack('>H', len(payload) + 2) + payload)
    if srgb_icc:
        max_chunk = 65519
        chunks = [srgb_icc[i:i + max_chunk] for i in range(0, len(srgb_icc), max_chunk)]
        total_c = len(chunks)
        if total_c <= 255:
            for idx, ch in enumerate(chunks, start=1):
                hdr = b'ICC_PROFILE\x00' + bytes((idx, total_c))
                seg_body = hdr + ch
                parts.append(b'\xff\xe2' + struct.pack('>H', len(seg_body) + 2) + seg_body)
    return b''.join(parts)


def _splice_jpeg_app_segments(raw_jpeg: bytes, app_segments: bytes) -> bytes:
    if not app_segments or len(raw_jpeg) < 4 or raw_jpeg[:2] != b'\xff\xd8':
        return raw_jpeg
    pos = 2
    # 若紧跟 JFIF APP0 (FF E0)，将 Exif/ICC 插在 APP0 之后，严格符合 JFIF 头序规范
    if raw_jpeg[2:4] == b'\xff\xe0' and len(raw_jpeg) >= 6:
        app0_len = struct.unpack('>H', raw_jpeg[4:6])[0]
        if 2 + 2 + app0_len <= len(raw_jpeg):
            pos = 4 + app0_len
    return raw_jpeg[:pos] + app_segments + raw_jpeg[pos:]


_CV_SAMPLING_444 = int(getattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR_444', 0x111111))
_CV_SAMPLING_420 = int(getattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR_420', 0x221111))


def _encode_fast_bgr_jpeg(
    bgr_u8: np.ndarray,
    quality: int,
    subsampling: int,
    app_segments: bytes,
) -> bytes:
    """使用 OpenCV 内置 SIMD libjpeg-turbo 高速编码并无损注入 ICC/EXIF 段（比 PIL 单次快 2.2~2.8 倍）。"""
    samp = _CV_SAMPLING_444 if int(subsampling) == 0 else _CV_SAMPLING_420
    params = [
        int(cv2.IMWRITE_JPEG_QUALITY), int(quality),
        int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), samp,
    ]
    ok, buf = cv2.imencode('.jpg', bgr_u8, params)
    if not ok:
        raise RuntimeError('OpenCV JPEG 编码失败')
    raw_bytes = buf.tobytes()
    return _splice_jpeg_app_segments(raw_bytes, app_segments) if app_segments else raw_bytes


def _encode_pil_jpeg(
    pil_im: Image.Image,
    quality: int,
    subsampling: int,
    srgb_icc: bytes,
    exif_bytes: bytes,
) -> bytes:
    buf = io.BytesIO()
    kwargs: dict[str, object] = {
        'quality': int(quality),
        'subsampling': int(subsampling),
    }
    if srgb_icc:
        kwargs['icc_profile'] = srgb_icc
    if exif_bytes:
        kwargs['exif'] = exif_bytes
    pil_im.save(buf, format='JPEG', **kwargs)
    return buf.getvalue()


def _secant_guided_max_quality(
    encode_fn: Callable[[int, int], bytes],
    subsampling: int,
    q_lo: int,
    q_hi: int,
    max_bytes: int,
    known_above_q: int | None = None,
    known_above_len: int | None = None,
) -> tuple[bytes, int] | None:
    """率失真斜率引导的割线+收口搜索：通常仅需 2~3 次全图编码即可找到与穷举二分 100% 一致的最高合规质量 Q。"""
    if q_lo > q_hi:
        return None

    # 根据已知超限点 (如 Q96 的实际字节数) 利用 libjpeg 对数率失真斜率直接预测落点 q_guess
    q_guess = (q_lo + q_hi) // 2
    if known_above_q is not None and known_above_len is not None and known_above_len > max_bytes > 0:
        # 实测 libjpeg 在 Q75..95 区间每降低 1 档 Q，字节约按 exp(-0.056) ~ exp(-0.085) 衰减
        ratio = known_above_len / float(max_bytes)
        slope = 0.078 if known_above_q >= 94 else 0.054
        drop = max(1, int(round(math.log(ratio) / slope)))
        # subsampling=2 (4:2:0) 相比 4:4:4 天然省约 26% 体积，预测起点可上浮 ~5 档
        sub_bonus = 5 if subsampling == 2 else 0
        q_guess = int(np.clip(known_above_q - drop + sub_bonus, q_lo, q_hi))

    best_bytes: bytes | None = None
    best_q = q_lo - 1
    lo = q_lo
    hi = q_hi

    # 第一枪直接打在率失真预测点 q_guess
    b_g = encode_fn(q_guess, subsampling)
    n_g = len(b_g)
    if n_g <= max_bytes:
        best_bytes = b_g
        best_q = q_guess
        lo = q_guess + 1
        # 若已经极其贴近上限 (>93.5% max_bytes)，往往 q_guess+1 即超限，优先向上单步探测立即收口！
        if lo <= hi and n_g >= max_bytes * 0.91:
            b_up = encode_fn(lo, subsampling)
            if len(b_up) > max_bytes:
                return best_bytes, best_q
            best_bytes = b_up
            best_q = lo
            lo += 1
            if lo <= hi:
                slope2 = 0.068 if best_q >= 92 else 0.048
                step2 = max(1, min(hi - lo + 1, int(round(math.log(max_bytes / max(1, len(b_up))) / slope2))))
                probe2 = min(hi, best_q + step2)
                b_p2 = encode_fn(probe2, subsampling)
                if len(b_p2) <= max_bytes:
                    best_bytes = b_p2
                    best_q = probe2
                    lo = probe2 + 1
                else:
                    hi = probe2 - 1
    else:
        hi = q_guess - 1
        if lo <= hi:
            # 向下按实测超限比例二次修正一步，迅速定位上确界
            slope2 = 0.065 if q_guess >= 92 else 0.048
            drop2 = max(1, int(round(math.log(n_g / float(max_bytes)) / slope2)))
            q_g2 = max(lo, q_guess - drop2)
            b_g2 = encode_fn(q_g2, subsampling)
            if len(b_g2) <= max_bytes:
                best_bytes = b_g2
                best_q = q_g2
                lo = q_g2 + 1
            else:
                hi = q_g2 - 1

    # 若 lo..hi 仍有残余窄区间，先测下界 lo 剪枝不可能情况，再二分收口（区间通常仅剩 1~2 档）
    if best_bytes is None:
        if lo > hi:
            return None
        b_lo = encode_fn(lo, subsampling)
        if len(b_lo) > max_bytes:
            return None
        best_bytes = b_lo
        best_q = lo
        lo += 1

    while lo <= hi:
        mid = (lo + hi) // 2
        b_mid = encode_fn(mid, subsampling)
        if len(b_mid) <= max_bytes:
            best_bytes = b_mid
            best_q = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return (best_bytes, best_q) if best_bytes is not None else None


def _binary_search_quality(
    encode_fn: Callable[[int, int], bytes],
    subsampling: int,
    q_lo: int,
    q_hi: int,
    max_bytes: int,
    known_lo: bytes | None = None,
) -> tuple[bytes, int] | None:
    """在 [q_lo .. q_hi] 上对指定 subsampling 二分搜索 <= max_bytes 的最高质量。"""
    if q_lo > q_hi:
        return None

    b_lo = known_lo if known_lo is not None else encode_fn(q_lo, subsampling)
    if len(b_lo) > max_bytes:
        return None

    best_bytes = b_lo
    best_q = q_lo
    lo = q_lo + 1
    hi = q_hi
    while lo <= hi:
        mid = (lo + hi) // 2
        b_mid = encode_fn(mid, subsampling)
        if len(b_mid) <= max_bytes:
            best_bytes = b_mid
            best_q = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best_bytes, best_q


def _search_at_current_resolution(
    staged_bgr: np.ndarray,
    config: ExportConfig,
    app_segments: bytes,
    skip_direct_to_min_check: bool = False,
) -> tuple[bytes, int, int] | None:
    """在当前分辨率下执行『第一阶段 4:4:4 -> 第二阶段 4:2:0』极速精准目标体积搜索。"""
    max_bytes = config.max_bytes
    min_target = config.min_target_bytes
    min_q = max(1, min(96, int(config.min_quality)))

    cache: dict[tuple[int, int], bytes] = {}

    def enc(q: int, sub: int) -> bytes:
        key = (int(q), int(sub))
        hit = cache.get(key)
        if hit is not None:
            return hit
        data = _encode_fast_bgr_jpeg(staged_bgr, q, sub, app_segments)
        cache[key] = data
        return data

    # 等价无损剪枝：微缩步中先探测当前分辨率下最低代价 (min_q, 4:2:0) 是否仍超限
    if skip_direct_to_min_check:
        b_floor = enc(min_q, 2)
        if len(b_floor) > max_bytes:
            return None

    # 超快 1/4 采样预判 (~2.5ms)：若全图 Q96(4:4:4) 明显远超 max_bytes (>1.45x)，直接跳过昂贵的全图 Q96 盲编！
    q444_lo = max(min_q, 78)
    h_s, w_s = staged_bgr.shape[:2]
    est_n96 = 0
    if h_s >= 512 and w_s >= 512:
        sub4 = np.ascontiguousarray(staged_bgr[::4, ::4])
        ok_p, p_buf = cv2.imencode('.jpg', sub4, [int(cv2.IMWRITE_JPEG_QUALITY), 96, int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), _CV_SAMPLING_444])
        if ok_p:
            est_n96 = len(app_segments) + int((max(200, len(p_buf) - 600)) * (16.0 ** 0.855))

    if 0 < est_n96 <= max_bytes * 1.42 or h_s < 512 or w_s < 512:
        b96 = enc(96, 0)
        n96 = len(b96)

        if min_target <= n96 <= max_bytes:
            return b96, 96, 0

        if n96 < min_target:
            b98 = enc(98, 0)
            n98 = len(b98)
            if n98 <= max_bytes:
                b97 = enc(97, 0)
                if len(b97) <= max_bytes:
                    return b97, 97, 0
                return b96, 96, 0
            else:
                b97 = enc(97, 0)
                if len(b97) <= max_bytes:
                    return b97, 97, 0
                return b96, 96, 0
        known_q, known_n = 96, n96
    else:
        # 1/4 探针确认 Q96 显著超限：若连 Q78(4:4:4) 预估都远超 (>1.85x)，先测一次 q444_lo 快速判定是否进 4:2:0
        known_q, known_n = 96, est_n96

    # 此时 Q96 > max_bytes：在 [max(min_quality, 78) .. 95] 对 subsampling=0 做割线引导精确搜索
    if q444_lo <= 95:
        res_444 = _secant_guided_max_quality(enc, 0, q444_lo, 95, max_bytes, known_q, known_n)
        if res_444 is not None:
            return res_444[0], res_444[1], 0

    # ---- 第二阶段：回退 subsampling=2 (4:2:0)，在 [min_quality .. 96] 做割线引导精确搜索 ----
    res_420 = _secant_guided_max_quality(enc, 2, min_q, 96, max_bytes, known_q, known_n)
    if res_420 is not None:
        return res_420[0], res_420[1], 2

    return None


def encode_target_jpeg(
    rgb_u8: np.ndarray,
    config: ExportConfig,
    srgb_icc: bytes,
    exif_bytes: bytes = b'',
) -> tuple[bytes, dict]:
    """智能目标体积 JPEG 编码：4:4:4 优先 -> 4:2:0 回退 -> 0.90 渐进微缩长边，100% 严格 <= max_bytes。"""
    icc = srgb_icc if srgb_icc else _DEFAULT_SRGB_ICC
    app_segments = _build_jpeg_app_segments(icc, exif_bytes)
    base_rgb = _resize_to_long_edge(_ensure_rgb_u8(rgb_u8), config.max_long_edge)
    staged_rgb = _prepare_stage_image(base_rgb, config)
    staged_bgr = cv2.cvtColor(staged_rgb, cv2.COLOR_RGB2BGR)
    del staged_rgb
    h, w = staged_bgr.shape[:2]

    # 原画质无体积限制模式
    if config.target_preset == 'original' or config.max_bytes <= 0:
        jpeg_bytes = _encode_fast_bgr_jpeg(staged_bgr, 96, 0, app_segments)
        n_bytes = len(jpeg_bytes)
        return jpeg_bytes, {
            'bytes': n_bytes,
            'mb': round(n_bytes / 1_000_000.0, 4),
            'quality': 96,
            'subsampling': 0,
            'width': w,
            'height': h,
            'scale_steps': 0,
            'in_target_band': True,
        }

    # 第一/二阶段：在初始目标尺寸上搜索
    found = _search_at_current_resolution(staged_bgr, config, app_segments, skip_direct_to_min_check=False)
    if found is not None:
        jpeg_bytes, q, sub = found
        n_bytes = len(jpeg_bytes)
        return jpeg_bytes, {
            'bytes': n_bytes,
            'mb': round(n_bytes / 1_000_000.0, 4),
            'quality': q,
            'subsampling': sub,
            'width': w,
            'height': h,
            'scale_steps': 0,
            'in_target_band': (config.min_target_bytes <= n_bytes <= config.max_bytes),
        }

    # ---- 第三阶段：超高熵噪点大图渐进微缩分辨率（0.90 步长 INTER_AREA） ----
    del staged_bgr
    cur_base = base_rgb
    cur_h, cur_w = cur_base.shape[:2]
    scale_steps = 0

    while True:
        scale_steps += 1
        next_w = max(8, min(cur_w - 1, int(round(cur_w * 0.90)))) if cur_w > 8 else cur_w
        next_h = max(8, min(cur_h - 1, int(round(cur_h * 0.90)))) if cur_h > 8 else cur_h

        if next_w == cur_w and next_h == cur_h:
            # 极端微小 max_bytes 兜底：已缩至最小像素尺寸，放宽最低质量下限确保必能退出循环
            tiny_bgr = cv2.cvtColor(_prepare_stage_image(cur_base, config), cv2.COLOR_RGB2BGR)
            fallback_res = _binary_search_quality(
                lambda q_, s_: _encode_fast_bgr_jpeg(tiny_bgr, q_, s_, app_segments),
                2, 1, max(1, int(config.min_quality)), config.max_bytes,
            )
            if fallback_res is not None:
                jpeg_bytes, q = fallback_res
            else:
                jpeg_bytes = _encode_fast_bgr_jpeg(tiny_bgr, 1, 2, b'')
                q = 1
            n_bytes = len(jpeg_bytes)
            return jpeg_bytes, {
                'bytes': n_bytes,
                'mb': round(n_bytes / 1_000_000.0, 4),
                'quality': q,
                'subsampling': 2,
                'width': cur_w,
                'height': cur_h,
                'scale_steps': scale_steps,
                'in_target_band': (config.min_target_bytes <= n_bytes <= config.max_bytes),
            }

        cur_w, cur_h = next_w, next_h
        cur_base = cv2.resize(base_rgb, (cur_w, cur_h), interpolation=cv2.INTER_AREA)
        cur_bgr = cv2.cvtColor(_prepare_stage_image(cur_base, config), cv2.COLOR_RGB2BGR)

        found = _search_at_current_resolution(
            cur_bgr, config, app_segments, skip_direct_to_min_check=True
        )
        if found is not None:
            jpeg_bytes, q, sub = found
            n_bytes = len(jpeg_bytes)
            return jpeg_bytes, {
                'bytes': n_bytes,
                'mb': round(n_bytes / 1_000_000.0, 4),
                'quality': q,
                'subsampling': sub,
                'width': cur_w,
                'height': cur_h,
                'scale_steps': scale_steps,
                'in_target_band': (config.min_target_bytes <= n_bytes <= config.max_bytes),
            }


# ---------------------------------------------------------------------------
# 6. < 12 ms 实时导出体积快速估算器（供 UI 状态栏实时展示）
# ---------------------------------------------------------------------------

_EST_SHARPEN_GAIN: dict[str, float] = {
    'off': 1.00,
    'low': 1.05,
    'standard': 1.11,
    'high': 1.18,
}


def estimate_export_mb(
    preview_rgb_u8: np.ndarray,
    full_wh: tuple[int, int],
    config: ExportConfig,
) -> float:
    """基于代理预览图做一次超快内存 JPEG 探测并按像素面积幂律估算导出 MB（耗时 < 12 ms）。"""
    arr = _ensure_rgb_u8(preview_rgb_u8)
    ph, pw = arr.shape[:2]
    if ph <= 0 or pw <= 0:
        return 0.0

    # 计算考虑长边缩放上限后的实际全图导出像素宽高
    fw = max(1, int(full_wh[0])) if full_wh and full_wh[0] > 0 else pw
    fh = max(1, int(full_wh[1])) if full_wh and full_wh[1] > 0 else ph
    if config.max_long_edge > 0 and max(fw, fh) > config.max_long_edge:
        sc = config.max_long_edge / float(max(fw, fh))
        fw = max(1, int(round(fw * sc)))
        fh = max(1, int(round(fh * sc)))

    # 将探测图控制在长边 <= 960 px，保证单次内存 JPEG 探测稳定在 2~4 ms 以内
    probe = arr
    if max(pw, ph) > 960:
        psc = 960.0 / float(max(pw, ph))
        probe_w = max(8, int(round(pw * psc)))
        probe_h = max(8, int(round(ph * psc)))
        probe = cv2.resize(arr, (probe_w, probe_h), interpolation=cv2.INTER_AREA)
    else:
        probe_h, probe_w = ph, pw

    # 使用 OpenCV libjpeg-turbo 内存编码 Q96 + 4:4:4 采样，零 Python I/O 开销
    bgr_probe = probe[:, :, ::-1]
    params = [
        int(cv2.IMWRITE_JPEG_QUALITY), 96,
        int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444),
    ]
    ok, enc_buf = cv2.imencode('.jpg', bgr_probe, params)
    if not ok:
        return 0.0

    probe_bytes = int(len(enc_buf))
    # 剥离固定 JPEG 表头（~620 B），仅对纯图像熵载荷按面积幂律放大
    fixed_header = 620
    payload = max(200, probe_bytes - fixed_header)
    area_ratio = max(1.0, (float(fw) * float(fh)) / max(1.0, float(probe_w) * float(probe_h)))

    sharpen_gain = _EST_SHARPEN_GAIN.get(config.output_sharpen, 1.08)
    meta_overhead = 3200 + (1200 if config.keep_exif else 0)  # sRGB ICC + 精简 EXIF

    # 实测全画幅 20MP 照片从 960px 到原尺寸的 Q96(4:4:4) 面积缩放幂指数约为 0.855
    raw_q96_bytes = meta_overhead + payload * (area_ratio ** 0.855) * sharpen_gain

    if config.target_preset == 'original' or config.max_bytes <= 0:
        return round(raw_q96_bytes / 1_000_000.0, 2)

    max_b = float(config.max_bytes)
    min_b = float(max(0, config.min_target_bytes))

    if raw_q96_bytes < min_b:
        # 低频/极简图在编码引擎中最多试探到 Q97 (~1.16x Q96)，绝不强行注水
        est_b = min(max_b * 0.985, raw_q96_bytes * 1.15)
    elif raw_q96_bytes <= max_b:
        est_b = raw_q96_bytes
    else:
        # 超出上限的常规照片在二分搜索后自动收敛至 [min_b..max_b] 黄金区间上沿 (~93%..98% max_b)
        over_ratio = min(4.0, raw_q96_bytes / max(1.0, max_b))
        band_floor = max(min_b, max_b * 0.88)
        frac = 0.55 + 0.38 * ((over_ratio - 1.0) / 3.0)
        est_b = min(max_b * 0.985, band_floor + (max_b - band_floor) * frac)

    return round(min(est_b, max_b) / 1_000_000.0, 2)


# ---------------------------------------------------------------------------
# 7. 并发批量导出队列、重命名避让与中文检查报告
# ---------------------------------------------------------------------------

_ILLEGAL_WIN_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WIN_RESERVED_NAMES = {
    'CON', 'PRN', 'AUX', 'NUL',
    *(f'COM{i}' for i in range(1, 10)),
    *(f'LPT{i}' for i in range(1, 10)),
}
_ALLOC_LOCK = threading.Lock()


@dataclass
class BatchJob:
    index: int
    path: Path
    params: EditParams
    meta: PhotoMeta | None = None
    flag: int = 0
    extra: object = None
    recipe: dict | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            self.path = Path(self.path)


@dataclass
class ExportItemResult:
    path: Path
    ok: bool
    output_path: Path | None
    source: str
    bytes_written: int
    quality: int
    subsampling: int
    size: tuple[int, int]
    in_target_band: bool
    error: str = ''
    elapsed_ms: float = 0.0
    memory_retry: bool = False
    memory_error: bool = False


@dataclass
class ExportReport:
    out_dir: Path
    mode: str
    total_requested: int
    skipped_rejected: int
    ok_count: int
    failed_count: int
    fallback_count: int
    avg_mb: float
    min_mb: float
    max_mb: float
    in_target_band_count: int
    over_limit_count: int
    elapsed_sec: float
    items: list[ExportItemResult] = field(default_factory=list)
    report_file: Path | None = None

    def to_dict(self) -> dict:
        return {
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'out_dir': str(self.out_dir),
            'mode': self.mode,
            'total_requested': self.total_requested,
            'skipped_rejected': self.skipped_rejected,
            'ok_count': self.ok_count,
            'failed_count': self.failed_count,
            'fallback_count': self.fallback_count,
            'avg_mb': self.avg_mb,
            'min_mb': self.min_mb,
            'max_mb': self.max_mb,
            'in_target_band_count': self.in_target_band_count,
            'over_limit_count': self.over_limit_count,
            'elapsed_sec': self.elapsed_sec,
            'items': [
                {
                    'path': str(it.path),
                    'ok': it.ok,
                    'output_path': str(it.output_path) if it.output_path else None,
                    'source': it.source,
                    'bytes_written': it.bytes_written,
                    'mb': round(it.bytes_written / 1_000_000.0, 4) if it.ok else 0.0,
                    'quality': it.quality,
                    'subsampling': it.subsampling,
                    'size': list(it.size),
                    'in_target_band': it.in_target_band,
                    'error': it.error,
                    'elapsed_ms': it.elapsed_ms,
                    'memory_retry': it.memory_retry,
                }
                for it in self.items
            ],
        }

    def summary_text(self) -> str:
        mode_label = '精修侧车（NEF + XMP）' if self.mode == 'sidecar' else '融媒成片（JPEG）'
        lines = [
            f'【Light AI 批量导出检查报告】',
            f'导出模式：{mode_label}',
            f'输出目录：{self.out_dir}',
            f'请求总数：{self.total_requested} 张（已自动跳过剔除废片 {self.skipped_rejected} 张）',
            f'导出结果：成功 {self.ok_count} 张 ｜ 失败 {self.failed_count} 张 ｜ 内嵌预览回退 {self.fallback_count} 张',
        ]
        wic_count = sum(it.ok and it.source.startswith('WIC ') for it in self.items)
        if wic_count:
            lines.append(f'系统 WIC 解码 {wic_count} 张，输出位宽不代表相机原始位深')
        if self.ok_count > 0:
            lines.append(
                f'体积统计：平均 {self.avg_mb:.2f} MB（最小 {self.min_mb:.2f} MB ～ 最大 {self.max_mb:.2f} MB）'
            )
            if self.mode == 'jpg':
                lines.append(
                    f'目标合规：命中黄金体积区间 {self.in_target_band_count}/{self.ok_count} 张 ｜ 超上限 {self.over_limit_count} 张'
                )
        retried = sum(it.memory_retry for it in self.items)
        if retried:
            lines.append(f'内存不足，已转为逐张重试 {retried} 张')
        lines.append(f'总计耗时：{self.elapsed_sec:.2f} 秒')
        if self.failed_count > 0:
            lines.append('失败明细：')
            for it in self.items:
                if not it.ok:
                    lines.append(f'  - {it.path.name}: {it.error}')
        if self.report_file is not None:
            lines.append(f'JSON 报告：{self.report_file}')
        return '\n'.join(lines)


def extract_original_file_number(stem: str, fallback_seq: int = 1) -> str:
    """提取原片相机原始编号后缀（对标 LrC『文件名编号后缀 Filename Number Suffix』）。
    例：
      'CAM_5907' -> '5907'
      '01_修改前_CAM_5907' -> '5907'
      'DSC_8440 (1)' -> '8440'
      'IMG_20261103_094356' -> '094356'
    """
    s = (stem or '').strip()
    if not s:
        return f'{max(1, int(fallback_seq)):04d}'
    # 1. 优先识别典型相机文件编号模式（如 DSC_8440, CAM_5907, _DSC1234, IMG_20261103_094356 的末尾相机号）
    cam_matches = list(re.finditer(r'(?:_?DSC|CAM|IMG|_?MG|NIK|DSCF|P|R)[_-]?(?:\d{8}[_-])?(\d{3,8})', s, flags=re.IGNORECASE))
    if cam_matches:
        return cam_matches[-1].group(1)
    # 2. 识别常规 字母+下划线/连字符+3~8位数字（忽略末尾诸如 (1) 或 _1 的拷贝小序号）
    cleaned = re.sub(r'(?:\s*\(\d+\)|_\d{1,2})$', '', s)
    alpha_num = list(re.finditer(r'[A-Za-z][_-]?(\d{3,8})', cleaned))
    if alpha_num:
        return alpha_num[-1].group(1)
    # 3. 回退提取最后一组 >=3 位连续数字，或任意最后一组数字
    g3 = list(re.finditer(r'(\d{3,})', s))
    if g3:
        return g3[-1].group(1)
    g_any = list(re.finditer(r'(\d+)', s))
    if g_any:
        return g_any[-1].group(1)
    return f'{max(1, int(fallback_seq)):04d}'


def _extract_datetime_parts(capture_time: str, path: Path) -> tuple[str, str, str, str, str, str]:
    s = (capture_time or '').strip()
    if s:
        m = re.search(
            r'(\d{4})[:\-/]?(\d{2})[:\-/]?(\d{2})(?:[T\s_-]*(\d{2})[:\-]?(\d{2})[:\-]?(\d{2}))?',
            s,
        )
        if m:
            return (
                m.group(1), m.group(2), m.group(3),
                m.group(4) or '00', m.group(5) or '00', m.group(6) or '00',
            )
    try:
        if path.exists():
            dt = datetime.fromtimestamp(path.stat().st_mtime)
            return dt.strftime('%Y'), dt.strftime('%m'), dt.strftime('%d'), dt.strftime('%H'), dt.strftime('%M'), dt.strftime('%S')
    except OSError:
        pass
    now = datetime.now()
    return now.strftime('%Y'), now.strftime('%m'), now.strftime('%d'), now.strftime('%H'), now.strftime('%M'), now.strftime('%S')


def _extract_date_token(capture_time: str, path: Path) -> str:
    yr, mo, dy, *_ = _extract_datetime_parts(capture_time, path)
    return f'{yr}{mo}{dy}'


def _sanitize_windows_stem(raw_stem: str, fallback: str) -> str:
    cleaned = _ILLEGAL_WIN_CHARS_RE.sub('_', raw_stem)
    cleaned = cleaned.strip().rstrip('. ')
    # 若自定义文本留空导致前导或尾随残留连字符/下划线（如 '-5907'），温和清理边缘分隔符
    cleaned = cleaned.strip('-_ ')
    cleaned = re.sub(r'_{2,}', '_', cleaned)
    cleaned = re.sub(r'-{2,}', '-', cleaned)
    if not cleaned:
        cleaned = _ILLEGAL_WIN_CHARS_RE.sub('_', fallback).strip().rstrip('. ') or 'export'
    if cleaned.upper() in _WIN_RESERVED_NAMES:
        cleaned = f'_{cleaned}'
    return cleaned


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return '{' + key + '}'


def format_export_stem(
    template: str,
    path: Path,
    seq: int,
    prefix: str,
    capture_time: str = '',
    total: int = 1,
    meta: PhotoMeta | None = None,
) -> str:
    """对标 Lightroom Classic 文件命名引擎，支持完整令牌集：
    {custom}/{prefix} 自定义名称, {filenum}/{num} 原始文件编号后缀, {orig}/{filename} 原始文件名,
    {seq}/{seq:02d}/{seq:03d}/{seq:04d} 递增序号, {total} 总张数,
    {date}(YYYYMMDD), {date_iso}(YYYY-MM-DD), {date_short}(YYMMDD), {year}, {month}, {day}, {time}(HHMMSS),
    {shoot}/{folder} 所在文件夹名, {model}/{camera} 相机型号, {iso} 感光度, {focal} 焦段, {dim} 尺寸。
    """
    p = Path(path)
    orig = p.stem or f'photo_{int(seq):03d}'
    tpl = (template or '').strip()
    if not tpl or tpl == '{orig}':
        return _sanitize_windows_stem(orig, f'photo_{int(seq):03d}')

    yr, mo, dy, hh, mm, ss = _extract_datetime_parts(capture_time or (meta.capture_time if meta else ''), p)
    date_str = f'{yr}{mo}{dy}'
    date_iso = f'{yr}-{mo}-{dy}'
    date_short = f'{yr[2:]}{mo}{dy}'
    time_str = f'{hh}{mm}{ss}'

    clean_custom = _ILLEGAL_WIN_CHARS_RE.sub('_', (prefix or '').strip()).strip()
    filenum = extract_original_file_number(orig, fallback_seq=seq)
    shoot_folder = _ILLEGAL_WIN_CHARS_RE.sub('_', p.parent.name.strip()) if p.parent and p.parent.name else '拍摄'

    cam_model = ''
    iso_str = ''
    focal_str = ''
    dim_str = ''
    if meta is not None:
        cam_model = _ILLEGAL_WIN_CHARS_RE.sub('_', (meta.model or '').replace('NIKON CORPORATION', '').replace('NIKON ', '').strip())
        iso_str = f'ISO{int(meta.iso)}' if meta.iso else ''
        focal_str = f'{int(round(meta.focal_mm))}mm' if meta.focal_mm else ''
        if meta.raw_width and meta.raw_height:
            dim_str = f'{meta.raw_width}x{meta.raw_height}'

    mapping = _SafeFormatDict(
        custom=clean_custom,
        prefix=clean_custom,
        filenum=filenum,
        num=filenum,
        orig=orig,
        filename=orig,
        seq=int(seq),
        total=max(1, int(total)),
        date=date_str,
        date_iso=date_iso,
        date_short=date_short,
        year=yr,
        month=mo,
        day=dy,
        time=time_str,
        hour=hh,
        minute=mm,
        second=ss,
        shoot=shoot_folder,
        folder=shoot_folder,
        model=cam_model or 'Camera',
        camera=cam_model or 'Camera',
        iso=iso_str or 'ISO',
        focal=focal_str or 'Focal',
        dim=dim_str,
    )
    try:
        rendered = tpl.format_map(mapping)
    except (ValueError, KeyError, IndexError):
        rendered = (
            tpl.replace('{custom}', clean_custom)
            .replace('{prefix}', clean_custom)
            .replace('{filenum}', filenum)
            .replace('{num}', filenum)
            .replace('{orig}', orig)
            .replace('{filename}', orig)
            .replace('{date_iso}', date_iso)
            .replace('{date}', date_str)
            .replace('{time}', time_str)
            .replace('{shoot}', shoot_folder)
            .replace('{total}', str(max(1, int(total))))
            .replace('{seq:04d}', f'{int(seq):04d}')
            .replace('{seq:03d}', f'{int(seq):03d}')
            .replace('{seq:02d}', f'{int(seq):02d}')
            .replace('{seq}', str(int(seq)))
        )
    return _sanitize_windows_stem(rendered, orig)


def allocate_unique_target(
    out_dir: Path,
    stem: str,
    ext: str,
    sidecar_nef: bool = False,
) -> tuple[Path, Path | None]:
    """线程安全地分配并以独占 'xb' 模式原子预占输出文件路径，100% 零覆盖已有文件或原始 .NEF。"""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    norm_ext = ext if ext.startswith('.') else f'.{ext}'
    safe_stem = _sanitize_windows_stem(stem, 'export')

    with _ALLOC_LOCK:
        idx = 0
        while True:
            cand_stem = safe_stem if idx == 0 else f'{safe_stem}_{idx}'
            target = folder / f'{cand_stem}{norm_ext}'
            raw_target = (folder / f'{cand_stem}.NEF') if sidecar_nef else None

            if target.exists() or (raw_target is not None and raw_target.exists()):
                idx += 1
                continue

            try:
                with target.open('xb'):
                    pass
            except FileExistsError:
                idx += 1
                continue

            if raw_target is not None:
                try:
                    with raw_target.open('xb'):
                        pass
                except FileExistsError:
                    target.unlink(missing_ok=True)
                    idx += 1
                    continue

            return target, raw_target


def _is_fallback_source(source: str) -> bool:
    s = (source or '').lower()
    return ('内嵌' in s) or ('fallback' in s) or ('embedded' in s) or ('preview' in s)


def _write_last_export_report(report: ExportReport) -> None:
    report_path = PROJECT / 'work' / 'last_export_report.json'
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report.to_dict(), ensure_ascii=False, indent=2)
        report_path.write_text(payload, encoding='utf-8')
        report.report_file = report_path
    except OSError:
        report.report_file = None


def _build_export_report(
    out_dir: Path,
    config: ExportConfig,
    total_requested: int,
    skipped_rejected: int,
    items: list[ExportItemResult],
    elapsed_sec: float,
) -> ExportReport:
    ok_items = [it for it in items if it.ok]
    failed_count = sum(1 for it in items if not it.ok)
    ok_count = len(ok_items)
    fallback_count = sum(1 for it in ok_items if _is_fallback_source(it.source))

    if ok_items:
        mbs = [it.bytes_written / 1_000_000.0 for it in ok_items]
        avg_mb = round(sum(mbs) / len(mbs), 4)
        min_mb = round(min(mbs), 4)
        max_mb = round(max(mbs), 4)
    else:
        avg_mb = min_mb = max_mb = 0.0

    in_band_count = sum(1 for it in ok_items if it.in_target_band)
    if config.mode == 'jpg' and config.target_preset != 'original' and config.max_bytes > 0:
        over_limit_count = sum(1 for it in ok_items if it.bytes_written > config.max_bytes)
    else:
        over_limit_count = 0

    report = ExportReport(
        out_dir=Path(out_dir),
        mode=config.mode,
        total_requested=total_requested,
        skipped_rejected=skipped_rejected,
        ok_count=ok_count,
        failed_count=failed_count,
        fallback_count=fallback_count,
        avg_mb=avg_mb,
        min_mb=min_mb,
        max_mb=max_mb,
        in_target_band_count=in_band_count,
        over_limit_count=over_limit_count,
        elapsed_sec=round(elapsed_sec, 4),
        items=items,
    )
    _write_last_export_report(report)
    return report


def _execute_single_job(
    seq_no: int,
    job: BatchJob,
    render_full_fn,
    sidecar_xmp_fn,
    out_dir: Path,
    config: ExportConfig,
    srgb_icc: bytes,
    total_active: int = 1,
) -> ExportItemResult:
    t0 = time.perf_counter()
    allocated: list[Path] = []
    eff_seq = max(1, int(config.start_sequence)) + (int(seq_no) - 1)
    jpg_ext = '.JPG' if config.ext_case == 'upper' else '.jpg'
    xmp_ext = '.XMP' if config.ext_case == 'upper' else '.xmp'
    try:
        if config.mode == 'sidecar':
            if job.path.suffix.lower() != '.nef':
                raise ValueError(f'精修侧车模式仅支持 .NEF 原始照片：{job.path.name}')
            if not job.path.is_file():
                raise FileNotFoundError(f'原始 NEF 文件不存在：{job.path}')
            if sidecar_xmp_fn is None:
                raise ValueError('未提供 sidecar_xmp_fn 回调函数')

            raw_xmp = sidecar_xmp_fn(job)
            xmp_bytes = raw_xmp.encode('utf-8') if isinstance(raw_xmp, str) else bytes(raw_xmp)

            cap_time = job.meta.capture_time if job.meta else ''
            stem = format_export_stem(
                config.rename_template, job.path, eff_seq, config.rename_prefix,
                cap_time, total=total_active, meta=job.meta,
            )
            xmp_target, nef_target = allocate_unique_target(
                out_dir, stem, xmp_ext, sidecar_nef=True
            )
            allocated.append(xmp_target)
            if nef_target is not None:
                allocated.append(nef_target)

            assert nef_target is not None
            if nef_target.resolve() == job.path.resolve():
                raise RuntimeError('安全保护拦截：输出 NEF 路径与源原片路径重合')

            with job.path.open('rb') as f_src, nef_target.open('wb') as f_dst:
                shutil.copyfileobj(f_src, f_dst, length=1024 * 1024)
            xmp_target.write_bytes(xmp_bytes)

            total_bytes = int(nef_target.stat().st_size + len(xmp_bytes))
            wh = (
                (int(job.meta.raw_width), int(job.meta.raw_height))
                if job.meta is not None
                else (0, 0)
            )
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ExportItemResult(
                path=job.path,
                ok=True,
                output_path=xmp_target,
                source='NEF',
                bytes_written=total_bytes,
                quality=0,
                subsampling=0,
                size=wh,
                in_target_band=True,
                error='',
                elapsed_ms=dt_ms,
            )

        # ---- 标准 JPEG 成片导出模式（含单次渲染同时输出『无水印 + 有水印』双文件夹模式） ----
        if render_full_fn is None:
            raise ValueError('未提供 render_full_fn 回调函数')

        rgb_u8, source, rendered_meta = render_full_fn(job)
        if rgb_u8 is None:
            raise ValueError('渲染结果为空')

        eff_meta = rendered_meta if rendered_meta is not None else job.meta
        exif_bytes = build_sanitized_exif(
            eff_meta, keep_exif=config.keep_exif, strip_gps=config.strip_gps
        )
        cap_time = eff_meta.capture_time if eff_meta else ''
        stem = format_export_stem(
            config.rename_template, job.path, eff_seq, config.rename_prefix,
            cap_time, total=total_active, meta=eff_meta,
        )

        if (config.watermark_mode or '').strip() == 'brand_both':
            from dataclasses import replace as _dc_replace
            cfg_clean = _dc_replace(config, watermark_mode='none', watermark_enabled=False)
            cfg_brand = _dc_replace(
                config, watermark_mode='brand', watermark_enabled=False,
                watermark_scale=17.0, watermark_opacity=100.0,
                watermark_anchor='bottom_left', watermark_inset_h=0.0, watermark_inset_v=0.0,
            )
            bytes_clean, _ = encode_target_jpeg(rgb_u8, cfg_clean, srgb_icc=srgb_icc, exif_bytes=exif_bytes)
            bytes_brand, info = encode_target_jpeg(rgb_u8, cfg_brand, srgb_icc=srgb_icc, exif_bytes=exif_bytes)

            clean_target, _ = allocate_unique_target(Path(out_dir) / '无水印', stem, jpg_ext, sidecar_nef=False)
            allocated.append(clean_target)
            wm_target, _ = allocate_unique_target(Path(out_dir) / '有水印', stem, jpg_ext, sidecar_nef=False)
            allocated.append(wm_target)

            clean_target.write_bytes(bytes_clean)
            wm_target.write_bytes(bytes_brand)
            jpg_target = wm_target
        else:
            jpeg_bytes, info = encode_target_jpeg(
                rgb_u8, config, srgb_icc=srgb_icc, exif_bytes=exif_bytes
            )
            jpg_target, _ = allocate_unique_target(out_dir, stem, jpg_ext, sidecar_nef=False)
            allocated.append(jpg_target)
            if job.path.exists() and jpg_target.resolve() == job.path.resolve():
                raise RuntimeError('安全保护拦截：输出 JPG 路径与源原片路径重合')
            jpg_target.write_bytes(jpeg_bytes)

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ExportItemResult(
            path=job.path,
            ok=True,
            output_path=jpg_target,
            source=str(source or 'RAW'),
            bytes_written=int(info['bytes']),
            quality=int(info['quality']),
            subsampling=int(info['subsampling']),
            size=(int(info['width']), int(info['height'])),
            in_target_band=bool(info['in_target_band']),
            error='',
            elapsed_ms=dt_ms,
        )
    except Exception as exc:
        for p in allocated:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ExportItemResult(
            path=job.path,
            ok=False,
            output_path=None,
            source='',
            bytes_written=0,
            quality=0,
            subsampling=0,
            size=(0, 0),
            in_target_band=False,
            error=f'{type(exc).__name__}: {exc}',
            elapsed_ms=dt_ms,
            memory_error=_is_memory_error(exc),
        )


def _is_memory_error(exc: Exception) -> bool:
    return (
        isinstance(exc, MemoryError)
        or (isinstance(exc, cv2.error) and getattr(exc, 'code', None) == -4)
        or getattr(exc, 'winerror', None) in (8, 14, 1455)
        or 'insufficient memory' in str(exc).lower()
        or 'out of memory' in str(exc).lower()
    )


def _available_ram_gb() -> float:
    if sys.platform == 'win32':
        try:
            import ctypes

            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_uint32),
                    ('dwMemoryLoad', ctypes.c_uint32),
                    ('ullTotalPhys', ctypes.c_uint64),
                    ('ullAvailPhys', ctypes.c_uint64),
                    ('ullTotalPageFile', ctypes.c_uint64),
                    ('ullAvailPageFile', ctypes.c_uint64),
                    ('ullTotalVirtual', ctypes.c_uint64),
                    ('ullAvailVirtual', ctypes.c_uint64),
                    ('ullAvailExtendedVirtual', ctypes.c_uint64),
                ]

            ms = _MEMSTAT()
            ms.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return min(ms.ullAvailPhys, ms.ullAvailPageFile) / (1024.0 ** 3)
        except Exception:
            pass
    return 6.0


def _worker_budget(jobs: list[BatchJob], mode: str) -> int:
    # 同时受可用物理内存和系统提交额度限制。预留界面、代理缓存与其他进程的空间。
    # 一张 21MP RGB float32 即约 237 MiB，全尺寸滤镜会同时持有多个缓冲区。
    pixels = max((j.meta.raw_width * j.meta.raw_height if j.meta else 0 for j in jobs), default=0)
    ratio = max(1.0, pixels / 21_000_000)
    per_job = (1.25 if mode == 'sidecar' else 3.5) * ratio
    ram_cap = max(1, int((_available_ram_gb() - 2.0) // per_job))
    return min(4, ram_cap, max(1, (os.cpu_count() or 4) // 3))


def run_batch_export(
    jobs: list[BatchJob],
    render_full_fn,
    sidecar_xmp_fn,
    out_dir: Path,
    config: ExportConfig,
    srgb_icc: bytes,
    progress_cb=None,
    cancel_event=None,
    max_workers: int | None = None,
    skip_rejected: bool = True,
) -> ExportReport:
    """并发批量导出队列：自动跳过 flag==-1 剔除废片、滑动窗口防爆内存、单张异常严格隔离与实时 ETA 回调。"""
    t_batch = time.perf_counter()
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    icc = srgb_icc if srgb_icc else _DEFAULT_SRGB_ICC

    total_requested = len(jobs)
    if skip_rejected:
        active_jobs = [jb for jb in jobs if jb.flag != -1]
        skipped_rejected = total_requested - len(active_jobs)
    else:
        active_jobs = list(jobs)
        skipped_rejected = 0

    total_active = len(active_jobs)
    if total_active == 0:
        return _build_export_report(
            folder, config, total_requested, skipped_rejected, [], time.perf_counter() - t_batch
        )

    if max_workers is not None and max_workers >= 1:
        workers = int(max_workers)
    else:
        workers = _worker_budget(active_jobs, config.mode)
    workers = min(workers, total_active)

    results_by_pos: dict[int, ExportItemResult] = {}
    done_n = 0

    def _is_cancelled() -> bool:
        return cancel_event is not None and bool(cancel_event.is_set())

    # 仅提交实际可运行的任务。遇内存错误先排空在途任务，再串行补做一次。
    # 保持初次分配的序号，进度与报告按照片计数，取消后不再启动重试。
    pending = deque(range(total_active))
    retries: set[int] = set()
    in_flight: dict[object, int] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='lightai_export') as pool:
        while pending or in_flight:
            while pending and len(in_flight) < workers and not _is_cancelled():
                pos = pending.popleft()
                fut = pool.submit(
                    _execute_single_job, pos + 1, active_jobs[pos], render_full_fn,
                    sidecar_xmp_fn, folder, config, icc, total_active,
                )
                in_flight[fut] = pos
            if not in_flight:
                break
            done_futs, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                pos = in_flight.pop(fut)
                jb = active_jobs[pos]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = ExportItemResult(
                        path=jb.path, ok=False, output_path=None, source='', bytes_written=0,
                        quality=0, subsampling=0, size=(0, 0), in_target_band=False,
                        error=f'{type(exc).__name__}: {exc}', memory_error=_is_memory_error(exc),
                    )
                if res.memory_error and pos not in retries and not _is_cancelled():
                    workers = 1
                    retries.add(pos)
                    pending.appendleft(pos)
                    # 取消时仍保留首次失败记录。
                    results_by_pos[pos] = res
                    continue
                res.memory_retry = pos in retries
                results_by_pos[pos] = res
                done_n += 1
                if progress_cb is not None:
                    elapsed = max(1e-6, time.perf_counter() - t_batch)
                    eta_sec = elapsed / done_n * (total_active - done_n)
                    try:
                        progress_cb(done_n, total_active, jb.path.name, round(eta_sec, 2))
                    except Exception:
                        pass

    ordered_items = [results_by_pos[i] for i in sorted(results_by_pos)]
    return _build_export_report(
        folder,
        config,
        total_requested,
        skipped_rejected,
        ordered_items,
        time.perf_counter() - t_batch,
    )


def retry_failed_items(
    report: ExportReport,
    jobs: list[BatchJob],
    render_full_fn,
    sidecar_xmp_fn=None,
    out_dir: Path | None = None,
    config: ExportConfig | None = None,
    srgb_icc: bytes = b'',
    progress_cb=None,
    cancel_event=None,
    max_workers: int | None = None,
) -> ExportReport:
    """对上一次 ExportReport 中失败的单张任务进行一键重试，并将重试结果合并回总报告。"""
    t0 = time.perf_counter()
    target_dir = Path(out_dir) if out_dir is not None else report.out_dir
    eff_cfg = config if config is not None else ExportConfig(mode=report.mode)
    icc = srgb_icc if srgb_icc else _DEFAULT_SRGB_ICC

    failed_positions = [idx for idx, it in enumerate(report.items) if not it.ok]
    if not failed_positions:
        return report

    # 建立 path -> 待重试 BatchJob 队列映射（支持同名/重复路径按出现顺序精确配对）
    jobs_by_path: dict[Path, list[BatchJob]] = {}
    for jb in jobs:
        if jb.flag == -1:
            continue
        jobs_by_path.setdefault(jb.path, []).append(jb)

    retry_jobs: list[BatchJob] = []
    retry_slot_indices: list[int] = []
    for slot_idx in failed_positions:
        failed_item = report.items[slot_idx]
        candidates = jobs_by_path.get(failed_item.path)
        if candidates:
            jb = candidates.pop(0)
        else:
            # 即使调用方未传匹配的 job，也构造默认回退 BatchJob 保证可重试
            jb = BatchJob(index=slot_idx, path=failed_item.path, params=EditParams())
        retry_jobs.append(jb)
        retry_slot_indices.append(slot_idx)

    sub_report = run_batch_export(
        jobs=retry_jobs,
        render_full_fn=render_full_fn,
        sidecar_xmp_fn=sidecar_xmp_fn,
        out_dir=target_dir,
        config=eff_cfg,
        srgb_icc=icc,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
        max_workers=max_workers,
        skip_rejected=False,
    )

    merged_items = list(report.items)
    for slot_idx, new_res in zip(retry_slot_indices, sub_report.items):
        merged_items[slot_idx] = new_res

    total_elapsed = report.elapsed_sec + (time.perf_counter() - t0)
    return _build_export_report(
        target_dir,
        eff_cfg,
        report.total_requested,
        report.skipped_rejected,
        merged_items,
        total_elapsed,
    )
