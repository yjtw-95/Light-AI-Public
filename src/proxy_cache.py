"""双阶段秒开代理缓存管理器：
- Stage 1（秒开流）：多线程极速提取 NEF 内嵌快览 / JPG 缩略图 + EXIF 元数据 + 内容哈希，整批导入秒出缩略图与首屏画面。
- Stage 2（高精度线性浮点代理缓存）：后台生成并 LRU 缓存长边 1600px 的 float32 线性代理图（默认缓存 24 张）+ 按场馆提示缓存的自动基线配方，
  保证切换「校内剧场 / 报告厅 / 体育馆」预设或拖动曝光/曲线/HSL/透视/蒙版滑块时 0 磁盘 I/O、毫秒级纯内存实时渲染。
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import threading
import cv2
import numpy as np
from PIL import Image

from auto_campus import compute_campus_auto, normalize_venue_hint
from color_pipeline import (
    _apply_denoise_srgb, decode_linear_photo, extract_quick_preview,
    fast_content_key, iso_default_denoise, linear_to_srgb_f32, linear_to_srgb_u8, srgb_f32_to_linear
)
from edit_state import PhotoMeta, UprightEstimate
from model import Reference


@dataclass
class ProxyEntry:
    lin_f32: np.ndarray            # (H, W, 3) float32 线性空间代理图 (长边 <= 1600)
    base_srgb_u8: np.ndarray       # 预缓存无几何变形时的原图 sRGB uint8（免除每次拖动滑块重算原图）
    source: str                    # 'RAW' | '内嵌 JPEG' | 'JPG'
    diag: object                   # DecodeDiag
    meta: PhotoMeta
    full_wh: tuple[int, int]
    content_key: str
    auto_recipe: dict              # 默认 ('auto') 自动识别配方
    upright_cache: dict[str, UprightEstimate]
    _ref: Reference | None = None
    _recipes_by_venue: dict[str, dict] = field(default_factory=dict)

    def recipe_for(self, preset_id: str = '') -> dict:
        vh = normalize_venue_hint(preset_id)
        if vh == 'auto':
            return self.auto_recipe
        cached = self._recipes_by_venue.get(vh)
        if cached is not None:
            return cached
        if self._ref is None:
            return self.auto_recipe
        rec = compute_campus_auto(
            self.lin_f32, self._ref, meta=self.meta, scene_mode=0, source=self.source, venue_hint=vh
        )
        self._recipes_by_venue[vh] = rec
        return rec


class ProxyCacheManager:
    def __init__(self, ref: Reference, max_entries: int = 24, proxy_edge: int = 1600):
        self.ref = ref
        self.max_entries = max_entries
        self.proxy_edge = proxy_edge
        self._lock = threading.Lock()
        self._cache: OrderedDict[Path, ProxyEntry] = OrderedDict()

    def get(self, path: Path) -> ProxyEntry | None:
        key = Path(path)
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None:
                self._cache.move_to_end(key)
            return entry

    def put(self, path: Path, entry: ProxyEntry, pinned: Path | None = None):
        key = Path(path)
        with self._lock:
            self._cache[key] = entry
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_entries:
                victim = next((k for k in self._cache if k != pinned and k != key), None)
                if victim is None:
                    break
                self._cache.pop(victim, None)

    def remove(self, path: Path):
        with self._lock:
            self._cache.pop(Path(path), None)

    def clear(self):
        with self._lock:
            self._cache.clear()

    def load_stage1_quick(self, path: Path) -> tuple[Image.Image, Image.Image, PhotoMeta, str, str]:
        """Stage 1：毫秒级提取快览图、112x74 胶片缩略图、拍摄元数据与文件哈希。"""
        p = Path(path)
        ckey = fast_content_key(p)
        arr_u8, meta, quick_src = extract_quick_preview(p, max_edge=1280)
        quick_im = Image.fromarray(arr_u8)
        thumb_im = quick_im.copy()
        thumb_im.thumbnail((112, 74), Image.Resampling.BILINEAR)
        return quick_im, thumb_im, meta, quick_src, ckey

    def build_stage2_proxy(self, path: Path, pinned: Path | None = None, content_key: str = '', *, cache_result: bool = True) -> ProxyEntry:
        """Stage 2：构建或命中 1600px float32 线性代理图与高校融媒体自动基线。"""
        p = Path(path)
        cached = self.get(p)
        if cached is not None:
            return cached
        ckey = content_key or fast_content_key(p)
        lin_f32, source, diag, meta, full_wh = decode_linear_photo(
            p, small=True, max_proxy_edge=self.proxy_edge
        )
        lnr, cnr = iso_default_denoise(meta.iso if meta else 200)
        if lnr > 1.0 or cnr > 1.0:
            lin_f32 = srgb_f32_to_linear(_apply_denoise_srgb(linear_to_srgb_f32(lin_f32), lnr, cnr))
        auto_recipe = compute_campus_auto(
            lin_f32, self.ref, meta=meta, scene_mode=0, source=source, venue_hint='auto'
        )
        entry = ProxyEntry(
            lin_f32=lin_f32,
            base_srgb_u8=linear_to_srgb_u8(lin_f32),
            source=source,
            diag=diag,
            meta=meta,
            full_wh=full_wh,
            content_key=ckey,
            auto_recipe=auto_recipe,
            upright_cache={},
            _ref=self.ref,
            _recipes_by_venue={'auto': auto_recipe},
        )
        if cache_result:
            self.put(p, entry, pinned=pinned)
        return entry
