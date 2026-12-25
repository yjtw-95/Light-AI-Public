"""核心非破坏性修图状态模型、局部蒙版参数、初筛标记与撤销/重做历史栈。"""
from __future__ import annotations
from dataclasses import dataclass, field, replace, asdict
import copy, json, uuid

HSL_CHANNELS = ('red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta')
HSL_NAMES_CN = ('红', '橙', '黄', '绿', '浅蓝', '蓝', '紫', '洋红')
HSL_COLORS = ('#e8524a', '#f28b3c', '#ebd044', '#4ec468', '#3ec7c9', '#4b7bec', '#9b5de5', '#e0569c')

CURVE_PRESETS = {
    'linear': {
        'name': '线性（默认）',
        'rgb': ((0.0, 0.0), (1.0, 1.0)),
    },
    'soft_contrast': {
        'name': '柔和反差',
        'rgb': ((0.0, 0.0), (0.24, 0.21), (0.50, 0.50), (0.76, 0.80), (1.0, 1.0)),
    },
    'film': {
        'name': '胶片感（微提暗部）',
        'rgb': ((0.0, 0.035), (0.22, 0.19), (0.52, 0.53), (0.80, 0.84), (1.0, 0.985)),
    },
    'bright_clear': {
        'name': '通透亮调',
        'rgb': ((0.0, 0.0), (0.22, 0.23), (0.50, 0.55), (0.78, 0.83), (1.0, 1.0)),
    },
}

CROP_ASPECTS = {
    'original': ('原比例', None),
    'free': ('自由比例', 0.0),
    '3:2': ('3 : 2（标准横幅）', 3.0 / 2.0),
    '4:3': ('4 : 3（新闻网页）', 4.0 / 3.0),
    '16:9': ('16 : 9（宽屏视频）', 16.0 / 9.0),
    '2.35:1': ('2.35 : 1（公众号首图）', 2.35),
    '3:4': ('3 : 4（竖版海报）', 3.0 / 4.0),
}

UPRIGHT_MODES = (
    ('off', '关闭'),
    ('auto', '自动（Upright）'),
    ('level', '仅水平拉正'),
    ('vertical', '水平 + 垂直'),
    ('full', '全部透视'),
)

SYNC_GROUPS = (
    ('wb', '白平衡（色温 / 色调）'),
    ('basic', '基础光影、色彩与降噪'),
    ('hsl', 'HSL 八色混色器'),
    ('curve', '色调曲线（RGB / 单通道）'),
    ('geo', '透视校正与镜头补偿'),
    ('crop', '构图比例与裁切框'),
    ('masks', '智能蒙版与渐变蒙版'),
)


@dataclass(frozen=True)
class MaskLayer:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    kind: str = 'subject'          # 'subject' | 'sky' | 'background' | 'linear' | 'radial'
    name: str = '主体/人物'
    enabled: bool = True
    invert: bool = False
    feather: float = 25.0          # 0..100
    skin_boost: bool = True        # 主体蒙版下对肤色区域增强贴合
    # linear: (x0, y0, x1, y1); radial: (cx, cy, rx, ry) 均为 0..1 归一化坐标
    geom: tuple[float, ...] = (0.5, 0.15, 0.5, 0.75)
    exposure: float = 0.0          # -2.0 .. +2.0 EV
    highlights: float = 0.0        # -100 .. +100
    shadows: float = 0.0           # -100 .. +100
    temp: float = 0.0              # -100 .. +100
    saturation: float = 0.0        # -100 .. +100
    clarity: float = 0.0           # -100 .. +100

    def has_adjustments(self) -> bool:
        return self.enabled and any(
            abs(v) > 1e-4 for v in (
                self.exposure, self.highlights, self.shadows,
                self.temp, self.saturation, self.clarity,
            )
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d['geom'] = list(self.geom)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> MaskLayer:
        data = dict(d)
        if 'geom' in data:
            data['geom'] = tuple(float(x) for x in data['geom'])
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass(frozen=True)
class UprightEstimate:
    rotate_deg: float = 0.0
    persp_v: float = 0.0           # -100..+100
    persp_h: float = 0.0           # -100..+100
    confidence: float = 0.0        # 0..1
    applied_mode: str = 'off'      # 'off' | 'level' | 'vertical' | 'full'
    status_msg: str = ''


@dataclass(frozen=True)
class PhotoMeta:
    make: str = ''
    model: str = ''
    lens: str = ''
    iso: int = 200
    shutter: str = ''
    aperture: float = 0.0
    focal_mm: float = 0.0
    capture_time: str = ''
    orientation: str = 'flip=0'
    raw_width: int = 0
    raw_height: int = 0
    exif_bytes: bytes = b''


@dataclass(frozen=True)
class EditParams:
    preset_id: str = 'campus_auto'
    auto_enabled: bool = True      # 是否启用高校融媒体智能自动基线
    strength: float = 100.0        # 0..125 自动基线强度

    # 基础模块
    basic_enabled: bool = True
    temp: float = 0.0              # -100..+100
    tint: float = 0.0              # -100..+100
    exposure: float = 0.0          # -3.00..+3.00 EV
    contrast: float = 0.0          # -100..+100
    highlights: float = 0.0        # -100..+100
    shadows: float = 0.0           # -100..+100
    whites: float = 0.0            # -100..+100
    blacks: float = 0.0            # -100..+100
    clarity: float = 0.0           # -100..+100
    dehaze: float = 0.0            # -100..+100
    vibrance: float = 0.0          # -100..+100
    saturation: float = 0.0        # -100..+100
    luma_nr: float = -1.0          # -1 代表按 ISO 自动底值，0..100 手动覆盖
    color_nr: float = -1.0         # -1 代表按 ISO 自动底值，0..100 手动覆盖
    smart_denoise: bool = False    # 一键净噪（人脸肤色+暗部定向柔净磨噪、眉眼文字锁锐）
    color_harmonize: bool = False  # 色彩和谐（空间感知去舞台染光色溢与荧光刺眼块、守新闻真实性）
    anti_moire: bool = False       # 去摩尔纹（自动识别 LED 大屏与织物彩色水波干涉纹定向消除）
    defringe: bool = True          # 自动光学去紫边/绿边（消除逆光树叶、金属话筒与白领口高反差色差）
    dual_wb: bool = False          # 混合光源人景双色温解耦（单独中和人物面光与冷/暖背景色温冲突）
    spot_heals: tuple[tuple[float, float, float], ...] = ()  # 纪实合规小污点/CMOS灰点修复圆 (u, v, r_norm)

    # HSL 8 通道
    hsl_enabled: bool = True
    hsl_hue: tuple[float, ...] = (0.0,) * 8
    hsl_sat: tuple[float, ...] = (0.0,) * 8
    hsl_lum: tuple[float, ...] = (0.0,) * 8

    # 色调曲线
    curve_enabled: bool = True
    curve_preset: str = 'linear'
    curve_rgb: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 1.0))
    curve_r: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 1.0))
    curve_g: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 1.0))
    curve_b: tuple[tuple[float, float], ...] = ((0.0, 0.0), (1.0, 1.0))

    # 透视与构图
    geo_enabled: bool = True
    upright_mode: str = 'off'      # 'off' | 'auto' | 'level' | 'vertical' | 'full'
    rotate: float = 0.0            # -15..+15 deg
    persp_v: float = 0.0           # -100..+100
    persp_h: float = 0.0           # -100..+100
    persp_scale: float = 100.0     # 60..150 %
    constrain_crop: bool = True
    lens_distortion: float = 0.0   # -100..+100
    lens_vignette: float = 0.0     # -100..+100
    crop_aspect: str = 'original'
    crop_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

    # 局部蒙版
    masks_enabled: bool = True
    masks: tuple[MaskLayer, ...] = ()

    # 用户预设有自己的列表 ID，场馆基线独立保存，兼容旧会话。
    base_preset_id: str = ''

    @property
    def venue_hint(self) -> str:
        return self.base_preset_id or self.preset_id

    def with_updates(self, **kwargs) -> EditParams:
        return replace(self, **kwargs)

    def has_hsl(self) -> bool:
        return self.hsl_enabled and any(
            abs(v) > 1e-3 for arr in (self.hsl_hue, self.hsl_sat, self.hsl_lum) for v in arr
        )

    def has_curve(self) -> bool:
        if not self.curve_enabled:
            return False
        ident = ((0.0, 0.0), (1.0, 1.0))
        return any(c != ident for c in (self.curve_rgb, self.curve_r, self.curve_g, self.curve_b))

    def has_geometry(self) -> bool:
        if not self.geo_enabled:
            return False
        return (
            self.upright_mode != 'off'
            or abs(self.rotate) > 1e-3
            or abs(self.persp_v) > 1e-3
            or abs(self.persp_h) > 1e-3
            or abs(self.persp_scale - 100.0) > 1e-2
            or abs(self.lens_distortion) > 1e-3
            or abs(self.lens_vignette) > 1e-3
            or self.crop_aspect not in ('original', 'free')
            or self.crop_box != (0.0, 0.0, 1.0, 1.0)
        )

    def has_active_masks(self) -> bool:
        return self.masks_enabled and any(m.has_adjustments() for m in self.masks)

    def copy_groups_from(self, src: EditParams, groups: set[str] | list[str]) -> EditParams:
        g = set(groups)
        updates = {}
        if 'wb' in g:
            updates.update(temp=src.temp, tint=src.tint)
        if 'basic' in g:
            updates.update(
                preset_id=src.preset_id, base_preset_id=src.base_preset_id, auto_enabled=src.auto_enabled, strength=src.strength,
                basic_enabled=src.basic_enabled, exposure=src.exposure, contrast=src.contrast,
                highlights=src.highlights, shadows=src.shadows, whites=src.whites, blacks=src.blacks,
                clarity=src.clarity, dehaze=src.dehaze, vibrance=src.vibrance, saturation=src.saturation,
                luma_nr=src.luma_nr, color_nr=src.color_nr,
                smart_denoise=src.smart_denoise, color_harmonize=src.color_harmonize, anti_moire=src.anti_moire,
                defringe=src.defringe, dual_wb=src.dual_wb,
            )
        if 'hsl' in g:
            updates.update(
                hsl_enabled=src.hsl_enabled, hsl_hue=src.hsl_hue,
                hsl_sat=src.hsl_sat, hsl_lum=src.hsl_lum,
            )
        if 'curve' in g:
            updates.update(
                curve_enabled=src.curve_enabled, curve_preset=src.curve_preset,
                curve_rgb=src.curve_rgb, curve_r=src.curve_r, curve_g=src.curve_g, curve_b=src.curve_b,
            )
        if 'geo' in g:
            updates.update(
                geo_enabled=src.geo_enabled, upright_mode=src.upright_mode,
                rotate=src.rotate, persp_v=src.persp_v, persp_h=src.persp_h,
                persp_scale=src.persp_scale, constrain_crop=src.constrain_crop,
                lens_distortion=src.lens_distortion, lens_vignette=src.lens_vignette,
            )
        if 'crop' in g:
            updates.update(crop_aspect=src.crop_aspect, crop_box=src.crop_box)
        if 'masks' in g:
            updates.update(
                masks_enabled=src.masks_enabled,
                masks=tuple(replace(m, id=uuid.uuid4().hex[:8]) for m in src.masks),
            )
        return replace(self, **updates)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ('hsl_hue', 'hsl_sat', 'hsl_lum', 'crop_box'):
            d[k] = list(d[k])
        for k in ('curve_rgb', 'curve_r', 'curve_g', 'curve_b'):
            d[k] = [list(pt) for pt in d[k]]
        d['masks'] = [m.to_dict() for m in self.masks]
        d['spot_heals'] = [list(sp) for sp in self.spot_heals]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> EditParams:
        if not d:
            return cls()
        data = dict(d)
        for k in ('hsl_hue', 'hsl_sat', 'hsl_lum'):
            if k in data:
                vals = [float(x) for x in data[k]]
                data[k] = tuple((vals + [0.0] * 8)[:8])
        if 'crop_box' in data and len(data['crop_box']) == 4:
            data['crop_box'] = tuple(float(x) for x in data['crop_box'])
        for k in ('curve_rgb', 'curve_r', 'curve_g', 'curve_b'):
            if k in data:
                pts = tuple((float(p[0]), float(p[1])) for p in data[k])
                data[k] = pts if len(pts) >= 2 else ((0.0, 0.0), (1.0, 1.0))
        if 'masks' in data:
            data['masks'] = tuple(MaskLayer.from_dict(m) for m in data['masks'])
        if 'spot_heals' in data:
            spots = []
            for sp in data['spot_heals']:
                if isinstance(sp, (list, tuple)) and len(sp) >= 3:
                    spots.append((float(sp[0]), float(sp[1]), float(sp[2])))
            data['spot_heals'] = tuple(spots)
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class UndoRedoStack:
    """按照片维护的非破坏性编辑撤销/重做栈，支持高频滑块拖动合并。"""
    def __init__(self, initial: EditParams | None = None, limit: int = 80):
        self.limit = limit
        base = initial or EditParams()
        self._past: list[tuple[EditParams, str]] = [(base, '初始状态')]
        self._future: list[tuple[EditParams, str]] = []

    @property
    def current(self) -> EditParams:
        return self._past[-1][0]

    def can_undo(self) -> bool:
        return len(self._past) > 1

    def can_redo(self) -> bool:
        return bool(self._future)

    def push(self, state: EditParams, desc: str = '编辑') -> bool:
        if state == self.current:
            return False
        self._past.append((state, desc))
        if len(self._past) > self.limit:
            self._past.pop(0)
        self._future.clear()
        return True

    def reset_base(self, state: EditParams):
        self._past = [(state, '初始状态')]
        self._future.clear()

    def undo(self) -> tuple[EditParams, str] | None:
        if not self.can_undo():
            return None
        top = self._past.pop()
        self._future.append(top)
        return self._past[-1][0], top[1]

    def redo(self) -> tuple[EditParams, str] | None:
        if not self.can_redo():
            return None
        nxt = self._future.pop()
        self._past.append(nxt)
        return nxt
