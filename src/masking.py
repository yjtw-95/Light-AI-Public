"""智能局部蒙版引擎：离线 ONNX 懒加载语义分割、快速子采样导向滤波、二级哈希缓存与线性空间局部调色。"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys
import threading
from typing import Iterable

import cv2
import numpy as np

try:
    from src.edit_state import MaskLayer
except ImportError:
    from edit_state import MaskLayer

HOME = Path(__file__).resolve().parent
PROJECT = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent.parent

_SUBJECT_MODEL_CANDIDATES = ('u2netp.onnx', 'u2net.onnx')
_SKY_MODEL_CANDIDATES = ('skyseg.onnx', 'sky_u2netp.onnx', 'sky.onnx')
_ALL_MODEL_CANDIDATES = _SUBJECT_MODEL_CANDIDATES + _SKY_MODEL_CANDIDATES

_W_LUMA = np.array([[0.25, 0.65, 0.10]], dtype=np.float32)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# 懒加载 ONNX 会话状态（import masking 时绝不初始化 InferenceSession 或读取 .onnx 权重）
_SESSION_LOCK = threading.RLock()
_SESSIONS: dict[str, object] = {}
_FAILED_MODELS: set[str] = set()
_CUSTOM_MODELS_DIR: Path | None = None
_FORCE_FALLBACK: bool = False

# 二级缓存：内存 OrderedDict (上限 48 项) + 磁盘 work/mask_cache/{safe_key}.npz
_CACHE_LOCK = threading.RLock()
_MEM_CACHE_LIMIT = 48
_MEM_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()

# 同分辨率导向滤波结果短期加速缓存（仅缓存预览级分辨率 <= 2.6MP，加速滑块/羽化/反相实时交互）
_GUIDED_CACHE_LIMIT = 8
_GUIDED_CACHE_MAX_PIXELS = 2_600_000
_GUIDED_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()


def _ort_spec_exists() -> bool:
    if 'onnxruntime' in sys.modules:
        return sys.modules['onnxruntime'] is not None
    try:
        return importlib.util.find_spec('onnxruntime') is not None
    except (ValueError, ImportError):
        return False


def _get_model_search_dirs() -> list[Path]:
    if _CUSTOM_MODELS_DIR is not None:
        return [_CUSTOM_MODELS_DIR]
    candidates = [
        PROJECT / 'models',
        Path(sys.executable).resolve().parent / 'models',
        Path(getattr(sys, '_MEIPASS', PROJECT)) / 'models',
        HOME.parent / 'models',
    ]
    unique: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _discover_models() -> dict[str, Path]:
    """仅检查文件名与字节数 > 1024，不读取任何模型权重内容。"""
    if _FORCE_FALLBACK:
        return {}
    found: dict[str, Path] = {}
    for d in _get_model_search_dirs():
        try:
            if not d.is_dir():
                continue
            for name in _ALL_MODEL_CANDIDATES:
                if name in found or name in _FAILED_MODELS:
                    continue
                fp = d / name
                if fp.is_file() and fp.stat().st_size > 1024:
                    found[name] = fp
        except OSError:
            continue
    return found


def set_mask_engine_options(
    *,
    models_dir: Path | str | None = None,
    force_fallback: bool = False,
    reset_sessions: bool = True,
) -> None:
    """供测试或运行时切换模型目录与无模型降级模式（线程安全）。"""
    global _CUSTOM_MODELS_DIR, _FORCE_FALLBACK
    with _SESSION_LOCK:
        _CUSTOM_MODELS_DIR = Path(models_dir) if models_dir is not None else None
        _FORCE_FALLBACK = bool(force_fallback)
        if reset_sessions:
            _SESSIONS.clear()
            _FAILED_MODELS.clear()
    with _CACHE_LOCK:
        _GUIDED_CACHE.clear()


def clear_mask_cache(include_disk: bool = False) -> None:
    """清理内存蒙版缓存（可选同时清理 work/mask_cache 下的磁盘缓存）。"""
    with _CACHE_LOCK:
        _MEM_CACHE.clear()
        _GUIDED_CACHE.clear()
        if include_disk:
            cache_dir = _get_disk_cache_dir()
            if cache_dir.is_dir():
                for fp in cache_dir.glob('*.npz'):
                    try:
                        fp.unlink(missing_ok=True)
                    except OSError:
                        pass


def _get_disk_cache_dir() -> Path:
    return PROJECT / 'work' / 'mask_cache'


def get_mask_engine_status() -> dict:
    """返回蒙版引擎状态字典（不触发 ONNX 会话创建与权重读取）。"""
    with _SESSION_LOCK:
        ort_ok = (not _FORCE_FALLBACK) and _ort_spec_exists()
        discovered = _discover_models() if ort_ok else {}
        models = list(discovered.keys())
        onnx_available = bool(ort_ok and len(models) > 0)
        onnx_loaded = bool(len(_SESSIONS) > 0 and not _FORCE_FALLBACK)
        if onnx_loaded:
            backend = 'onnxruntime-cpu'
        elif onnx_available:
            backend = 'onnxruntime-cpu (lazy)'
        else:
            backend = 'opencv-heuristic'
        return {
            'onnx_available': onnx_available,
            'onnx_loaded': onnx_loaded,
            'models': models,
            'backend': backend,
        }


def _get_or_create_session(candidates: tuple[str, ...]) -> tuple[object | None, str]:
    """线程安全懒加载 ONNX InferenceSession（仅首次语义推理时调用）。"""
    if _FORCE_FALLBACK or not _ort_spec_exists():
        return None, ''
    with _SESSION_LOCK:
        for name in candidates:
            if name in _SESSIONS:
                return _SESSIONS[name], name
        discovered = _discover_models()
        target_name = ''
        target_path: Path | None = None
        for name in candidates:
            if name in discovered:
                target_name = name
                target_path = discovered[name]
                break
        if target_path is None:
            return None, ''
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                str(target_path),
                sess_options=so,
                providers=['CPUExecutionProvider'],
            )
            _SESSIONS[target_name] = sess
            return sess, target_name
        except Exception:
            _FAILED_MODELS.add(target_name)
            return None, ''


def fast_guided_filter(
    guide_rgb_f32: np.ndarray,
    src_mask_f32: np.ndarray,
    radius: int = 12,
    eps: float = 1e-3,
    subsample: int = 2,
) -> np.ndarray:
    """
    快速子采样导向滤波（He et al., Fast Guided Filter）。
    基于 cv2.boxFilter 与亮度引导图 I = 0.25*R + 0.65*G + 0.10*B，
    将粗糙低分 Mask 精准贴合到原图边缘，消除锯齿与过冲白边，返回 (H, W) float32 [0.0, 1.0]。
    """
    guide = np.asarray(guide_rgb_f32, dtype=np.float32)
    src = np.asarray(src_mask_f32, dtype=np.float32)
    if src.ndim == 3:
        src = src[..., 0]

    H, W = guide.shape[:2]
    if H <= 0 or W <= 0:
        return np.zeros((max(H, 0), max(W, 0)), dtype=np.float32)

    if radius <= 0 or min(H, W) < 3:
        out = cv2.resize(src, (W, H), interpolation=cv2.INTER_LINEAR) if src.shape[:2] != (H, W) else src.copy()
        return np.clip(out, 0.0, 1.0, out=out).astype(np.float32, copy=False)

    if guide.ndim == 3:
        if not guide.flags['C_CONTIGUOUS']:
            guide = np.ascontiguousarray(guide)
        I_full = cv2.transform(guide, _W_LUMA)
        if I_full.ndim == 3:
            I_full = I_full.reshape(H, W)
    else:
        I_full = np.ascontiguousarray(guide)

    max_sub = max(1, min(H, W) // 4)
    s = max(1, min(int(subsample), max_sub))
    hs, ws = max(2, H // s), max(2, W // s)

    I_sub = cv2.resize(I_full, (ws, hs), interpolation=cv2.INTER_LINEAR) if s > 1 else I_full
    p_sub = cv2.resize(src, (ws, hs), interpolation=cv2.INTER_LINEAR) if src.shape[:2] != (hs, ws) else src

    r_sub = max(1, int(round(float(radius) / float(s))))
    ksize = (2 * r_sub + 1, 2 * r_sub + 1)

    mean_I = cv2.boxFilter(I_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    mean_p = cv2.boxFilter(p_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    mean_II = cv2.boxFilter(I_sub * I_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    mean_Ip = cv2.boxFilter(I_sub * p_sub, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)

    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)
    cov_Ip = mean_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + max(float(eps), 1e-8))
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REPLICATE)

    if s > 1 or mean_a.shape != (H, W):
        mean_a = cv2.resize(mean_a, (W, H), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (W, H), interpolation=cv2.INTER_LINEAR)

    q = cv2.multiply(mean_a, I_full)
    cv2.add(q, mean_b, dst=q)
    cv2.min(q, 1.0, dst=q)
    cv2.max(q, 0.0, dst=q)
    return q


def _resize_proxy(img_srgb_f32: np.ndarray, max_side: int = 384) -> np.ndarray:
    H, W = img_srgb_f32.shape[:2]
    longest = max(H, W)
    if longest <= max_side:
        return np.clip(np.asarray(img_srgb_f32, dtype=np.float32), 0.0, 1.0)
    scale = float(max_side) / float(longest)
    nw = max(16, int(round(W * scale)))
    nh = max(16, int(round(H * scale)))
    rsz = cv2.resize(img_srgb_f32, (nw, nh), interpolation=cv2.INTER_AREA)
    return np.clip(rsz, 0.0, 1.0, out=rsz)


def _compute_skin_prob(rgb_f32: np.ndarray) -> np.ndarray:
    """YCrCb + 色度饱和门控的自然肤色连续概率图 [0, 1]。"""
    r = rgb_f32[..., 0]
    g = rgb_f32[..., 1]
    b = rgb_f32[..., 2]

    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 0.5
    cb = (b - y) * 0.564 + 0.5

    p_cr = np.exp(-0.5 * ((cr - 0.585) / 0.048) ** 2)
    p_cb = np.exp(-0.5 * ((cb - 0.435) / 0.052) ** 2)

    warm_gate = np.clip((r - g - 0.012) / 0.06, 0.0, 1.0) * np.clip((r - b - 0.025) / 0.08, 0.0, 1.0)
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    sat_gate = np.clip((sat - 0.035) / 0.06, 0.0, 1.0) * np.clip((0.75 - sat) / 0.16, 0.0, 1.0)
    lum_gate = np.clip((y - 0.07) / 0.08, 0.0, 1.0) * np.clip((0.97 - y) / 0.07, 0.0, 1.0)

    skin = (p_cr * p_cb * warm_gate * sat_gate * lum_gate).astype(np.float32)
    skin = cv2.GaussianBlur(skin, (5, 5), 1.1)
    return np.clip(skin, 0.0, 1.0, out=skin)


def _run_u2net_session(sess: object, rgb_f32: np.ndarray) -> np.ndarray:
    """使用 320x320 ImageNet 标准化运行 U2Netp / SkySeg ONNX 推理，输出 proxy 尺寸概率图。"""
    ph, pw = rgb_f32.shape[:2]
    inp_320 = cv2.resize(rgb_f32, (320, 320), interpolation=cv2.INTER_AREA) if (ph, pw) != (320, 320) else rgb_f32
    mx = float(inp_320.max())
    norm_base = inp_320 / mx if mx > 1e-6 else inp_320
    tensor = ((norm_base - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)[None, ...].astype(np.float32)

    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    pred = sess.run([out_name], {inp_name: tensor})[0]
    sal = np.squeeze(pred).astype(np.float32)
    if sal.ndim != 2:
        sal = sal.reshape(320, 320)

    pmin, pmax = float(sal.min()), float(sal.max())
    if pmax - pmin > 1e-5:
        if pmin < -1e-3 or pmax > 1.001:
            sal = 1.0 / (1.0 + np.exp(-np.clip(sal, -20.0, 20.0)))
            pmin, pmax = float(sal.min()), float(sal.max())
        if pmax > 0.05:
            sal = (sal - min(pmin, 0.02)) / max(pmax - min(pmin, 0.02), 1e-6)
    sal = np.clip(sal, 0.0, 1.0)
    if sal.shape != (ph, pw):
        sal = cv2.resize(sal, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return np.clip(sal, 0.0, 1.0).astype(np.float32, copy=False)


def _heuristic_subject_raw(proxy_rgb: np.ndarray) -> np.ndarray:
    """无 ONNX 模型时的传统视觉显著主体分割回退（边界背景色差 + 多尺度局部对比度 + 梯度能量 + 中心构图先验）。"""
    ph, pw = proxy_rgb.shape[:2]
    lab = cv2.cvtColor(proxy_rgb, cv2.COLOR_RGB2Lab)
    lab_fine = cv2.GaussianBlur(lab, (5, 5), 1.2)

    # 1. 采样上/左/右外侧边缘估算背景主色调（排除底部中心人物躯干落脚区）
    bw = max(2, min(ph, pw) // 12)
    border_pixels = np.concatenate([
        lab_fine[:bw, :, :].reshape(-1, 3),
        lab_fine[:, :bw, :].reshape(-1, 3),
        lab_fine[:, -bw:, :].reshape(-1, 3),
    ], axis=0)
    bg_med = np.median(border_pixels, axis=0).astype(np.float32)
    bg_dist = np.linalg.norm(lab_fine - bg_med[None, None, :], axis=2)
    p92_bg = max(float(np.percentile(bg_dist, 92)), 6.0)
    bg_sal = np.clip(bg_dist / p92_bg, 0.0, 1.0)

    # 2. 多尺度局部环绕对比度
    k_sur = max(15, (min(ph, pw) // 4) | 1)
    lab_sur = cv2.GaussianBlur(lab_fine, (k_sur, k_sur), k_sur * 0.28)
    loc_dist = np.linalg.norm(lab_fine - lab_sur, axis=2)
    p92_loc = max(float(np.percentile(loc_dist, 92)), 4.0)
    loc_sal = np.clip(loc_dist / p92_loc, 0.0, 1.0)

    # 3. 局部高频焦点能量
    l_ch = lab_fine[..., 0]
    gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    k_foc = max(9, (min(ph, pw) // 10) | 1)
    focus = cv2.boxFilter(grad, cv2.CV_32F, (k_foc, k_foc), borderType=cv2.BORDER_REPLICATE)
    p90_foc = max(float(np.percentile(focus, 90)), 3.0)
    foc_sal = np.clip(focus / p90_foc, 0.0, 1.0)

    # 4. 摄影构图空间先验（中心偏下柔和加权）
    ys = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
    center_prior = np.exp(-(((xs - 0.5) / 0.38) ** 2 + ((ys - 0.54) / 0.42) ** 2)).astype(np.float32)

    skin = _compute_skin_prob(proxy_rgb)
    raw = (0.52 * bg_sal + 0.28 * loc_sal + 0.20 * foc_sal) * (0.42 + 0.58 * center_prior)
    raw = np.maximum(raw, 0.72 * skin * (0.35 + 0.65 * center_prior))

    # 自适应 S 型软阈值增强前景/背景分离度
    thr = float(np.clip(np.percentile(raw, 62), 0.18, 0.52))
    prob = 1.0 / (1.0 + np.exp(-8.0 * (raw - thr)))
    pmin, pmax = float(prob.min()), float(prob.max())
    if pmax - pmin > 1e-4:
        prob = (prob - pmin) / (pmax - pmin)
    prob = cv2.GaussianBlur(prob.astype(np.float32), (5, 5), 1.0)
    return np.clip(prob, 0.0, 1.0)


def _apply_skin_boost(base_subject: np.ndarray, proxy_rgb: np.ndarray) -> np.ndarray:
    """结合自然肤色概率图增强人物面部、颈部与手臂区域召回。"""
    skin = _compute_skin_prob(proxy_rgb)
    if float(skin.max()) < 0.03:
        return base_subject
    ph, pw = base_subject.shape[:2]
    k = max(9, (min(ph, pw) // 9) | 1)
    near_subj = cv2.GaussianBlur(base_subject, (k, k), k * 0.3)
    near_gate = np.clip(near_subj * 2.4 + 0.22, 0.0, 1.0)

    ys = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
    frame_gate = np.exp(-(((xs - 0.5) / 0.46) ** 2 + ((ys - 0.48) / 0.46) ** 2)).astype(np.float32)

    boosted = np.maximum(
        base_subject,
        np.clip(base_subject + 0.68 * skin * near_gate, 0.0, 1.0),
    )
    boosted = np.maximum(boosted, 0.62 * skin * frame_gate)
    return np.clip(boosted, 0.0, 1.0).astype(np.float32, copy=False)


def _compute_sky_proxy(proxy_rgb: np.ndarray, subject_raw: np.ndarray) -> np.ndarray:
    """
    天空语义基础概率图：
    若有轻量天空 ONNX 模型则优先融合，否则采用上部空间先验 + 晴空蓝青/阴天高明度低饱和双模态先验
    + 低纹理平滑度先验 + 天际线连通约束 + (1 - subject_base_mask) 前景抑制。
    """
    sky_sess, _ = _get_or_create_session(_SKY_MODEL_CANDIDATES)
    fg_suppress = np.clip(1.0 - 0.92 * subject_raw, 0.0, 1.0)
    if sky_sess is not None:
        onnx_sky = _run_u2net_session(sky_sess, proxy_rgb)
        return np.clip(onnx_sky * fg_suppress, 0.0, 1.0).astype(np.float32, copy=False)

    ph, pw = proxy_rgb.shape[:2]
    r = proxy_rgb[..., 0]
    g = proxy_rgb[..., 1]
    b = proxy_rgb[..., 2]
    luma = 0.25 * r + 0.65 * g + 0.10 * b
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = cmax - cmin

    # 1. 上部空间位置先验
    ys = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
    pos_prior = np.clip(1.12 - 1.38 * (ys ** 1.25), 0.0, 1.0)

    # 2. 双模态天空颜色/明度先验（晴空蓝/青色 + 阴天/薄云高明度中性色）
    blue_sky_a = np.clip((b - r + 0.01) / 0.15, 0.0, 1.0)
    cyan_sky_b = np.clip((0.5 * (b + g) - r + 0.01) / 0.13, 0.0, 1.0)
    blue_sky = np.sqrt(blue_sky_a * cyan_sky_b) * np.clip((luma - 0.14) / 0.18, 0.0, 1.0)

    green_excess = g - 0.5 * (r + b)
    warm_excess = r - b
    overcast_sky = (
        np.clip((luma - 0.56) / 0.24, 0.0, 1.0)
        * np.clip((0.22 - sat) / 0.15, 0.0, 1.0)
        * np.clip((0.07 - green_excess) / 0.08, 0.0, 1.0)
        * np.clip((0.10 - warm_excess) / 0.12, 0.0, 1.0)
    )
    color_prior = np.maximum(blue_sky, 0.86 * overcast_sky)

    # 3. 低高频纹理平滑度先验（区分天空与树叶/教学楼窗格/砖墙）
    luma_smooth = cv2.boxFilter(luma, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE)
    hf_dev = np.abs(luma - luma_smooth)
    local_tex = cv2.boxFilter(hf_dev, cv2.CV_32F, (9, 9), borderType=cv2.BORDER_REPLICATE)
    smooth_prior = np.exp(-((local_tex / 0.048) ** 2)).astype(np.float32)

    raw_sky = pos_prior * color_prior * smooth_prior * fg_suppress

    # 4. 上部天空垂向支撑（抑制室内孤立浅色桌面/地面误检，同时保留树枝缝隙天空）
    col_band = cv2.boxFilter(raw_sky, cv2.CV_32F, (max(3, pw // 16), 3), borderType=cv2.BORDER_REPLICATE)
    upper_density = float(raw_sky[: max(2, ph // 3), :].mean())
    if upper_density < 0.025:
        raw_sky *= 0.25
    else:
        top_env = np.maximum.accumulate(col_band[::-1, :], axis=0)[::-1, :]
        # 既有向上连通支撑，又约束下界不越过明显天际线断层
        cum_support = cv2.GaussianBlur(col_band, (0, 0), sigmaX=max(1.5, pw * 0.02), sigmaY=max(1.5, ph * 0.04))
        raw_sky = raw_sky * np.clip(0.35 + 1.45 * np.maximum(cum_support, 0.5 * top_env), 0.0, 1.0)

    sky_prob = np.clip((raw_sky - 0.06) / 0.52, 0.0, 1.0)
    sky_prob = cv2.GaussianBlur(sky_prob.astype(np.float32), (5, 5), 0.9)
    return np.clip(sky_prob * fg_suppress, 0.0, 1.0).astype(np.float32, copy=False)


def _make_safe_cache_key(content_key: str, slot: str, engine_tag: str) -> str:
    prefix = re.sub(r'[^A-Za-z0-9_.-]+', '_', content_key)[:28].strip('._-') or 'photo'
    raw = f'{content_key}|{slot}|{engine_tag}'
    digest = hashlib.sha1(raw.encode('utf-8', 'replace')).hexdigest()[:20]
    return f'{prefix}_{slot}_{digest}'


def _load_cached_base(safe_key: str) -> np.ndarray | None:
    with _CACHE_LOCK:
        if safe_key in _MEM_CACHE:
            _MEM_CACHE.move_to_end(safe_key)
            return _MEM_CACHE[safe_key]

    npz_path = _get_disk_cache_dir() / f'{safe_key}.npz'
    if npz_path.is_file():
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                arr = np.asarray(data['prob'], dtype=np.float32)
            arr = np.clip(arr, 0.0, 1.0)
            with _CACHE_LOCK:
                _MEM_CACHE[safe_key] = arr
                _MEM_CACHE.move_to_end(safe_key)
                while len(_MEM_CACHE) > _MEM_CACHE_LIMIT:
                    _MEM_CACHE.popitem(last=False)
            return arr
        except Exception:
            pass
    return None


def _save_cached_base(safe_key: str, prob_f32: np.ndarray) -> None:
    arr = np.clip(np.asarray(prob_f32, dtype=np.float32), 0.0, 1.0)
    with _CACHE_LOCK:
        _MEM_CACHE[safe_key] = arr
        _MEM_CACHE.move_to_end(safe_key)
        while len(_MEM_CACHE) > _MEM_CACHE_LIMIT:
            _MEM_CACHE.popitem(last=False)

    cache_dir = _get_disk_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_dir / f'.tmp_{safe_key}_{os.getpid()}_{threading.get_ident()}.npz'
        dst_path = cache_dir / f'{safe_key}.npz'
        np.savez_compressed(tmp_path, prob=arr.astype(np.float16))
        os.replace(tmp_path, dst_path)
    except OSError:
        try:
            if 'tmp_path' in locals() and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _get_engine_tag_for_semantic(kind: str) -> str:
    """区分 ONNX 模式与回退模式缓存键，同时首次调用语义蒙版时确保懒加载状态一致。"""
    if _FORCE_FALLBACK or not _ort_spec_exists():
        return 'fb'
    discovered = _discover_models()
    if kind == 'sky' and any(m in discovered for m in _SKY_MODEL_CANDIDATES):
        return 'onnx_sky'
    if any(m in discovered for m in _SUBJECT_MODEL_CANDIDATES):
        return 'onnx_u2'
    return 'fb'


def _get_subject_raw_proxy(img_srgb_f32: np.ndarray, content_key: str, engine_tag: str) -> np.ndarray:
    """获取未叠加 skin_boost 的主体原始显著概率图（支持 subject / background / sky 共享缓存）。"""
    safe_key = _make_safe_cache_key(content_key, 'subj_raw', engine_tag) if content_key else ''
    if safe_key:
        # 若 ONNX 可用但尚未初始化，并且磁盘已有历史缓存，仍按需保证当前会话一致，直接命中缓存极速返回
        cached = _load_cached_base(safe_key)
        if cached is not None:
            return cached

    proxy_rgb = _resize_proxy(img_srgb_f32, max_side=384)
    sess, _ = _get_or_create_session(_SUBJECT_MODEL_CANDIDATES)
    if sess is not None:
        prob = _run_u2net_session(sess, proxy_rgb)
    else:
        prob = _heuristic_subject_raw(proxy_rgb)

    if safe_key:
        _save_cached_base(safe_key, prob)
    return prob


def _get_semantic_base_mask(img_srgb_f32: np.ndarray, layer: MaskLayer, content_key: str) -> np.ndarray:
    kind = layer.kind
    engine_tag = _get_engine_tag_for_semantic(kind)

    if kind in ('subject', 'background'):
        slot = 'subj_sb1' if layer.skin_boost else 'subj_sb0'
        safe_key = _make_safe_cache_key(content_key, slot, engine_tag) if content_key else ''
        subj_prob = _load_cached_base(safe_key) if safe_key else None
        if subj_prob is None:
            raw_prob = _get_subject_raw_proxy(img_srgb_f32, content_key, engine_tag)
            if layer.skin_boost:
                proxy_rgb = _resize_proxy(img_srgb_f32, max_side=384)
                if raw_prob.shape[:2] != proxy_rgb.shape[:2]:
                    raw_prob = cv2.resize(raw_prob, (proxy_rgb.shape[1], proxy_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                subj_prob = _apply_skin_boost(raw_prob, proxy_rgb)
            else:
                subj_prob = raw_prob
            if safe_key:
                _save_cached_base(safe_key, subj_prob)
        return (1.0 - subj_prob) if kind == 'background' else subj_prob

    if kind == 'sky':
        safe_key = _make_safe_cache_key(content_key, 'sky', engine_tag) if content_key else ''
        sky_prob = _load_cached_base(safe_key) if safe_key else None
        if sky_prob is None:
            proxy_rgb = _resize_proxy(img_srgb_f32, max_side=384)
            subj_raw = _get_subject_raw_proxy(img_srgb_f32, content_key, engine_tag)
            if subj_raw.shape[:2] != proxy_rgb.shape[:2]:
                subj_raw = cv2.resize(subj_raw, (proxy_rgb.shape[1], proxy_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            sky_prob = _compute_sky_proxy(proxy_rgb, subj_raw)
            if safe_key:
                _save_cached_base(safe_key, sky_prob)
        return sky_prob

    raise ValueError(f'Unsupported semantic mask kind: {kind!r}')


def _compute_linear_gradient(H: int, W: int, geom: Iterable[float], feather: float) -> np.ndarray:
    coords = tuple(float(v) for v in geom)
    x0, y0, x1, y1 = coords[:4] if len(coords) >= 4 else (0.5, 0.15, 0.5, 0.75)

    dx = x1 - x0
    dy = y1 - y0
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-10:
        return np.ones((H, W), dtype=np.float32)

    xs = (np.arange(W, dtype=np.float32) + 0.5) / float(max(W, 1))
    ys = (np.arange(H, dtype=np.float32) + 0.5) / float(max(H, 1))

    t = ((ys - y0)[:, None] * dy + (xs - x0)[None, :] * dx) / len_sq
    f = float(np.clip(feather, 0.0, 100.0)) / 100.0
    half_w = 0.015 + 0.485 * f
    t_lo = 0.5 - half_w
    span = max(2.0 * half_w, 1e-4)

    u = np.clip((t - t_lo) / span, 0.0, 1.0)
    mask = 1.0 - u * u * (3.0 - 2.0 * u)
    return mask.astype(np.float32, copy=False)


def _compute_radial_gradient(H: int, W: int, geom: Iterable[float], feather: float) -> np.ndarray:
    coords = tuple(float(v) for v in geom)
    cx, cy, rx, ry = coords[:4] if len(coords) >= 4 else (0.5, 0.5, 0.35, 0.35)
    rx = max(abs(rx), 1e-3)
    ry = max(abs(ry), 1e-3)

    xs = (np.arange(W, dtype=np.float32) + 0.5) / float(max(W, 1))
    ys = (np.arange(H, dtype=np.float32) + 0.5) / float(max(H, 1))

    dx2 = ((xs - cx) / rx) ** 2
    dy2 = ((ys - cy) / ry) ** 2
    dist = np.sqrt(dy2[:, None] + dx2[None, :])

    f = float(np.clip(feather, 0.0, 100.0)) / 100.0
    d_in = 1.0 - 0.65 * f
    d_out = 1.015 + 0.85 * f
    u = np.clip((dist - d_in) / max(d_out - d_in, 1e-4), 0.0, 1.0)
    mask = 1.0 - u * u * (3.0 - 2.0 * u)
    return mask.astype(np.float32, copy=False)


def _apply_fast_feather(mask: np.ndarray, feather_val: float) -> np.ndarray:
    """对语义蒙版按 feather (0..100) 施加柔化羽化，大半径自动采用半分辨率高斯滤波以兼顾毫秒级速度与平滑度。"""
    if feather_val <= 1.0:
        return mask
    H, W = mask.shape[:2]
    sigma = (feather_val / 100.0) * max(1.2, min(H, W) * 0.011)
    if sigma >= 3.2 and min(H, W) >= 256:
        hs, ws = max(2, H // 2), max(2, W // 2)
        small = cv2.resize(mask, (ws, hs), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma * 0.5, sigmaY=sigma * 0.5, borderType=cv2.BORDER_REPLICATE)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def compute_layer_mask(
    img_srgb_f32: np.ndarray,
    layer: MaskLayer,
    content_key: str = '',
) -> np.ndarray:
    """
    计算单层蒙版权重图，返回 (H, W) float32 [0.0, 1.0]。
    支持 'subject' | 'sky' | 'background' | 'linear' | 'radial'。
    """
    img = np.asarray(img_srgb_f32, dtype=np.float32)
    H, W = img.shape[:2]
    kind = layer.kind
    owned = True

    if kind == 'linear':
        mask = _compute_linear_gradient(H, W, layer.geom, layer.feather)
    elif kind == 'radial':
        mask = _compute_radial_gradient(H, W, layer.geom, layer.feather)
    elif kind in ('subject', 'sky', 'background'):
        engine_tag = _get_engine_tag_for_semantic(kind)
        feather_val = round(float(np.clip(layer.feather, 0.0, 100.0)), 2)
        can_cache_guided = bool(content_key) and (H * W <= _GUIDED_CACHE_MAX_PIXELS)
        guided_key = (content_key, kind, bool(layer.skin_boost), H, W, engine_tag) if can_cache_guided else None

        guided = None
        if guided_key is not None:
            with _CACHE_LOCK:
                if guided_key in _GUIDED_CACHE:
                    _GUIDED_CACHE.move_to_end(guided_key)
                    guided = _GUIDED_CACHE[guided_key]
                    owned = False

        if guided is None:
            base_prob = _get_semantic_base_mask(img, layer, content_key)
            longest = max(H, W)
            sub = 2 if longest <= 960 else 4
            gf_radius = max(4, int(round(min(H, W) * 0.010)))
            guided = fast_guided_filter(img, base_prob, radius=gf_radius, eps=1e-3, subsample=sub)

            if guided_key is not None:
                with _CACHE_LOCK:
                    _GUIDED_CACHE[guided_key] = guided
                    _GUIDED_CACHE.move_to_end(guided_key)
                    while len(_GUIDED_CACHE) > _GUIDED_CACHE_LIMIT:
                        _GUIDED_CACHE.popitem(last=False)
                owned = False

        if feather_val > 1.0:
            mask = _apply_fast_feather(guided, feather_val)
            owned = True
        else:
            mask = guided
    else:
        raise ValueError(f'Unsupported mask kind: {kind!r}')

    if layer.invert:
        mask = cv2.subtract(1.0, mask)
    elif not owned:
        mask = mask.copy()

    if mask.dtype != np.float32:
        mask = mask.astype(np.float32)
    return mask


def _soft_highlight_rolloff(scaled: np.ndarray, ref_orig: np.ndarray, knee: float = 0.66, ceiling: float = 1.02) -> np.ndarray:
    """高光带软滚降，防止正向局部提亮拉爆死白，同时保留原图已有的超白动态余量。"""
    span = max(ceiling - knee, 0.05)
    excess = np.maximum(scaled - knee, 0.0)
    rolled = np.where(scaled > knee, knee + span * excess / (excess + span), scaled)
    return np.maximum(rolled, np.minimum(scaled, ref_orig))


def _apply_single_layer_linear(cur: np.ndarray, layer: MaskLayer) -> np.ndarray:
    """在线性光空间计算单个局部蒙版的目标调色结果。"""
    edited = cur.copy()
    H, W = edited.shape[:2]

    # 1. Exposure 曝光增益 + 高光软滚降
    if abs(layer.exposure) > 1e-4:
        ev = float(np.clip(layer.exposure, -4.0, 4.0))
        gain = float(2.0 ** ev)
        scaled = edited * gain
        edited = _soft_highlight_rolloff(scaled, edited) if gain > 1.0 else scaled

    # 2. Highlights & Shadows 局部亮部压制与暗部提亮
    if abs(layer.highlights) > 1e-4 or abs(layer.shadows) > 1e-4:
        y_lin = 0.2126 * edited[..., 0] + 0.7152 * edited[..., 1] + 0.0722 * edited[..., 2]
        y_p = np.sqrt(np.clip(y_lin, 0.0, 1.0))
        tone_exp = np.zeros_like(y_p)

        if abs(layer.shadows) > 1e-4:
            sh = float(np.clip(layer.shadows, -100.0, 100.0)) / 100.0
            w_sh = (1.0 - np.clip(y_p / 0.72, 0.0, 1.0)) ** 1.25
            tone_exp += sh * 1.45 * w_sh

        if abs(layer.highlights) > 1e-4:
            hi = float(np.clip(layer.highlights, -100.0, 100.0)) / 100.0
            w_hi = (np.clip((y_p - 0.34) / 0.66, 0.0, 1.0)) ** 1.5
            tone_exp += hi * 0.95 * w_hi

        tone_gain = (2.0 ** tone_exp)[..., None].astype(np.float32)
        scaled = edited * tone_gain
        if layer.highlights > 0 or layer.shadows > 0:
            edited = np.where(tone_gain > 1.0, _soft_highlight_rolloff(scaled, edited), scaled)
        else:
            edited = scaled

    # 3. Temp 局部冷暖白平衡微调（R/B 反向温和比例缩放，严格保持像素亮度守恒）
    if abs(layer.temp) > 1e-4:
        t = float(np.clip(layer.temp, -100.0, 100.0)) / 100.0
        wb = np.array([1.0 + 0.24 * t, 1.0 + 0.02 * t, 1.0 - 0.24 * t], dtype=np.float32)
        y_before = 0.2126 * edited[..., 0] + 0.7152 * edited[..., 1] + 0.0722 * edited[..., 2]
        shifted = edited * wb[None, None, :]
        y_after = 0.2126 * shifted[..., 0] + 0.7152 * shifted[..., 1] + 0.0722 * shifted[..., 2]
        norm_ratio = np.where(y_after > 1e-6, y_before / np.maximum(y_after, 1e-6), 1.0)
        edited = shifted * norm_ratio[..., None]

    # 4. Saturation 局部线性色度缩放
    if abs(layer.saturation) > 1e-4:
        sat_mult = max(0.0, 1.0 + float(np.clip(layer.saturation, -100.0, 100.0)) / 100.0)
        y_lin = (0.2126 * edited[..., 0] + 0.7152 * edited[..., 1] + 0.0722 * edited[..., 2])[..., None]
        edited = np.maximum(y_lin + (edited - y_lin) * sat_mult, 0.0)

    # 5. Clarity 局部中频微反差增强（保边大半径导向平滑差 + 双曲正切限幅防白边过冲）
    if abs(layer.clarity) > 1e-4:
        c_amt = (float(np.clip(layer.clarity, -100.0, 100.0)) / 100.0) * 0.85
        y_lin = 0.2126 * edited[..., 0] + 0.7152 * edited[..., 1] + 0.0722 * edited[..., 2]
        y_p = np.sqrt(np.maximum(y_lin, 0.0)).astype(np.float32)

        rad = max(12, int(round(min(H, W) * 0.035)))
        sub = 2 if max(H, W) <= 1024 else 4
        y_base = fast_guided_filter(y_p, y_p, radius=rad, eps=0.04, subsample=sub)
        detail = y_p - y_base
        detail_clamped = 0.14 * np.tanh(detail / 0.14)
        mid_w = np.clip(4.0 * y_p * np.maximum(1.0 - y_p, 0.0) + 0.22, 0.0, 1.0)

        y_p_new = np.clip(y_p + c_amt * detail_clamped * mid_w, 0.0, 1.06)
        ratio = np.where(y_lin > 1e-5, (y_p_new * y_p_new) / np.maximum(y_lin, 1e-5), 1.0)
        ratio = np.clip(ratio, 0.35, 2.4)[..., None].astype(np.float32)
        edited = edited * ratio

    return np.maximum(edited, 0.0).astype(np.float32, copy=False)


def apply_local_masks(
    lin_f32: np.ndarray,
    srgb_guide_f32: np.ndarray,
    layers: tuple[MaskLayer, ...],
    content_key: str = '',
) -> np.ndarray:
    """
    在线性光空间按蒙版图层顺序叠加局部调整，返回 (H, W, 3) float32。
    """
    lin = np.asarray(lin_f32, dtype=np.float32)
    if not layers or not any(layer.has_adjustments() for layer in layers):
        return lin.copy()

    guide = np.asarray(srgb_guide_f32, dtype=np.float32)
    H, W = lin.shape[:2]
    out = np.maximum(lin.copy(), 0.0)

    for layer in layers:
        if not layer.has_adjustments():
            continue
        mask_2d = compute_layer_mask(guide, layer, content_key=content_key)
        if mask_2d.shape[:2] != (H, W):
            mask_2d = cv2.resize(mask_2d, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha = mask_2d[..., None]
        edited = _apply_single_layer_linear(out, layer)
        out = out + alpha * (edited - out)
        np.maximum(out, 0.0, out=out)

    return out.astype(np.float32, copy=False)


def render_mask_overlay(
    rgb_u8: np.ndarray,
    mask_f32: np.ndarray,
    color: tuple[int, int, int] = (255, 58, 58),
    alpha: float = 0.48,
) -> np.ndarray:
    """在 rgb_u8 ((H, W, 3) uint8) 上叠加半透明红色蒙版预览，返回 uint8 数组。"""
    base = np.asarray(rgb_u8, dtype=np.uint8)
    H, W = base.shape[:2]
    mask = np.asarray(mask_f32, dtype=np.float32)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape[:2] != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)

    w = (np.clip(mask, 0.0, 1.0) * float(np.clip(alpha, 0.0, 1.0)))[..., None]
    col = np.array(color[:3], dtype=np.float32).reshape(1, 1, 3)
    blended = base.astype(np.float32) * (1.0 - w) + col * w
    return np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)


__all__ = [
    'get_mask_engine_status',
    'fast_guided_filter',
    'compute_layer_mask',
    'apply_local_masks',
    'render_mask_overlay',
    'set_mask_engine_options',
    'clear_mask_cache',
]
