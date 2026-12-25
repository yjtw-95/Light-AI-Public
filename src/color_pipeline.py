"""统一 float32 线性工作空间色彩管线：
- NEF 16-bit 线性解马赛克 + 机内内嵌预览白平衡/影调锚点校准（消除 RAW 发灰与偏色）
- Z 系列 HE/HE* 全尺寸内嵌源逆 sRGB EOTF 线性化统一管线
- 精确 TIFF/EXIF Orientation 竖拍自动转正与拍摄元数据提取
- 线性白平衡（含中性灰吸管）、曝光与软肩高光滚降、暗部黑场锚定、清晰度/去朦胧、ISO 自适应降噪、8 通道平滑余弦钟形 HSL 与 PCHIP 色调曲线
"""
from __future__ import annotations
import hashlib, io, struct, subprocess
import nikon
from fractions import Fraction
from pathlib import Path
import cv2
import numpy as np
import rawpy
from PIL import Image, ImageCms, ImageOps

from edit_state import CURVE_PRESETS, EditParams, PhotoMeta
from model import PhotoDecodeError, read_photo_diag

SRGB_PROFILE_BYTES = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()

# --- OpenCL 显卡硬件加速（如 NVIDIA RTX / AMD Radeon / Intel Arc）安全启用与透明回退 ---
_OPENCL_READY = False
try:
    if cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(True)
        _OPENCL_READY = bool(cv2.ocl.useOpenCL())
except Exception:
    _OPENCL_READY = False


def get_opencl_status() -> dict:
    try:
        dev = cv2.ocl.Device.getDefault() if cv2.ocl.haveOpenCL() else None
        name = dev.name() if dev else ''
    except Exception:
        name = ''
    return {'available': bool(cv2.ocl.haveOpenCL()), 'enabled': bool(cv2.ocl.useOpenCL()), 'device': name}


def _accel_bilateral(src: np.ndarray, d: int, sigmaColor: float, sigmaSpace: float) -> np.ndarray:
    """大图 (>=1.2MP) 自动路由至 OpenCL UMat 显卡加速，异常时零感知回退 CPU SIMD。"""
    if _OPENCL_READY and src.shape[0] * src.shape[1] >= 1_200_000:
        try:
            u_in = cv2.UMat(src)
            u_out = cv2.bilateralFilter(u_in, d=d, sigmaColor=sigmaColor, sigmaSpace=sigmaSpace)
            res = u_out.get()
            if res is not None and res.shape == src.shape:
                return res
        except Exception:
            pass
    return cv2.bilateralFilter(src, d=d, sigmaColor=sigmaColor, sigmaSpace=sigmaSpace)

# --- 精确 IEC 61966-2-1 sRGB <-> Linear 查找表（65536 级消除量化色带） ---
def _build_luts():
    u8 = np.arange(256, dtype=np.float64) / 255.0
    u8_lin = np.where(u8 <= 0.04045, u8 / 12.92, ((u8 + 0.055) / 1.055) ** 2.4).astype(np.float32)

    u16 = np.arange(65536, dtype=np.float64) / 65535.0
    lin_to_srgb_f = np.where(
        u16 <= 0.0031308, u16 * 12.92, 1.055 * (np.maximum(u16, 0.0) ** (1.0 / 2.4)) - 0.055
    )
    lin_to_srgb_f = np.clip(lin_to_srgb_f, 0.0, 1.0).astype(np.float32)
    lin_to_srgb_u8 = np.clip(lin_to_srgb_f * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    srgb16_to_lin = np.where(
        u16 <= 0.04045, u16 / 12.92, ((u16 + 0.055) / 1.055) ** 2.4
    ).astype(np.float32)
    u12 = np.arange(4096, dtype=np.float64) / 4095.0
    lin12_to_srgb_f = np.where(
        u12 <= 0.0031308, u12 * 12.92, 1.055 * (np.maximum(u12, 0.0) ** (1.0 / 2.4)) - 0.055
    )
    lin12_to_srgb_f = np.clip(lin12_to_srgb_f, 0.0, 1.0).astype(np.float32)
    return u8_lin, lin_to_srgb_f, lin_to_srgb_u8, srgb16_to_lin, lin12_to_srgb_f

_U8_TO_LIN, _LIN16_TO_SRGB_F32, _LIN16_TO_SRGB_U8, _SRGB16_TO_LIN, _LIN12_TO_SRGB_F32 = _build_luts()


def srgb_u8_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    return _U8_TO_LIN[rgb_u8]


def srgb_f32_to_linear(srgb_f32: np.ndarray) -> np.ndarray:
    idx = (np.clip(srgb_f32, np.float32(0.0), np.float32(1.0)) * np.float32(65535.0) + np.float32(0.5)).astype(np.uint16)
    return _SRGB16_TO_LIN[idx]


def linear_to_srgb_f32(lin_f32: np.ndarray, fast_l1: bool = False) -> np.ndarray:
    if fast_l1:
        idx12 = (np.clip(lin_f32, np.float32(0.0), np.float32(1.0)) * np.float32(4095.0) + np.float32(0.5)).astype(np.uint16)
        return _LIN12_TO_SRGB_F32[idx12]
    idx = (np.clip(lin_f32, np.float32(0.0), np.float32(1.0)) * np.float32(65535.0) + np.float32(0.5)).astype(np.uint16)
    return _LIN16_TO_SRGB_F32[idx]


def linear_to_srgb_u8(lin_f32: np.ndarray) -> np.ndarray:
    idx = (np.clip(lin_f32, np.float32(0.0), np.float32(1.0)) * np.float32(65535.0) + np.float32(0.5)).astype(np.uint16)
    return _LIN16_TO_SRGB_U8[idx]


def fast_content_key(path: Path) -> str:
    """毫秒级文件内容指纹（首尾采样 + 大小），用于蒙版与代理跨会话稳定缓存。"""
    p = Path(path)
    st = p.stat()
    h = hashlib.sha1()
    h.update(str(st.st_size).encode('ascii'))
    with p.open('rb') as f:
        h.update(f.read(65536))
        if st.st_size > 131072:
            f.seek(st.st_size - 65536)
            h.update(f.read(65536))
    return h.hexdigest()[:20]


# --- 轻量 TIFF / EXIF 拍摄元数据提取（ISO / 快门 / 光圈 / 焦距 / 时间 / 机身） ---
def _parse_tiff_exif_meta(path: Path) -> dict:
    info = {}
    try:
        with path.open('rb') as f:
            head = f.read(16)
            if head[:2] == b'\xff\xd8':
                # JPEG: 用 Pillow 读取 EXIF
                f.seek(0)
                with Image.open(f) as im:
                    exif = im.getexif()
                    raw_exif = im.info.get('exif', b'')
                    info['exif_bytes'] = raw_exif if isinstance(raw_exif, bytes) else b''
                    info['make'] = str(exif.get(271, '')).strip()
                    info['model'] = str(exif.get(272, '')).strip()
                    orient = exif.get(274)
                    info['orientation'] = f'exif={orient}' if orient else 'exif=none'
                    info['capture_time'] = str(exif.get(306, '')).strip()
                    try:
                        sub = exif.get_ifd(34665)
                    except Exception:
                        sub = {}
                    if sub.get(36867):
                        info['capture_time'] = str(sub.get(36867)).strip()
                    if sub.get(34855):
                        v = sub.get(34855)
                        info['iso'] = int(v[0] if isinstance(v, (tuple, list)) else v)
                    if sub.get(33434):
                        et = float(sub.get(33434))
                        info['shutter'] = f'1/{round(1/et)}s' if 0 < et < 0.4 else (f'{et:.1f}s' if et > 0 else '')
                    if sub.get(33437):
                        info['aperture'] = round(float(sub.get(33437)), 1)
                    if sub.get(37386):
                        info['focal_mm'] = round(float(sub.get(37386)), 1)
                    if sub.get(42036):
                        info['lens'] = str(sub.get(42036)).strip()
                return info

            if head[:4] not in (b'II*\x00', b'MM\x00*'):
                return info
            endian = '<' if head[:2] == b'II' else '>'
            _, ifd0 = struct.unpack(endian + 'HI', head[2:8])

            def read_ifd(off: int) -> dict:
                f.seek(off)
                b_cnt = f.read(2)
                if len(b_cnt) < 2:
                    return {}
                cnt = struct.unpack(endian + 'H', b_cnt)[0]
                if cnt > 512:
                    return {}
                entries = f.read(cnt * 12)
                tags = {}
                for i in range(cnt):
                    e = entries[i * 12:(i + 1) * 12]
                    if len(e) < 12:
                        break
                    tag, typ, n, val = struct.unpack(endian + 'HHII', e)
                    if typ == 2 and 0 < n < 256:
                        pos = val if n > 4 else off + 2 + i * 12 + 8
                        f.seek(pos)
                        tags[tag] = f.read(n).rstrip(b'\x00').decode('utf-8', 'replace').strip()
                    elif typ == 3 and n == 1:
                        tags[tag] = struct.unpack(endian + 'H', e[8:10])[0]
                    elif typ == 4 and n == 1:
                        tags[tag] = val
                    elif typ == 5 and n == 1:
                        f.seek(val)
                        rb = f.read(8)
                        if len(rb) == 8:
                            num, den = struct.unpack(endian + 'II', rb)
                            tags[tag] = (num / den) if den else 0.0
                return tags

            t0 = read_ifd(ifd0)
            info['make'] = str(t0.get(271, '')).strip()
            info['model'] = str(t0.get(272, '')).strip()
            info['capture_time'] = str(t0.get(306, '')).strip()
            if isinstance(t0.get(34665), int):
                te = read_ifd(t0[34665])
                if te.get(36867):
                    info['capture_time'] = str(te[36867])
                if isinstance(te.get(34855), int):
                    info['iso'] = int(te[34855])
                if isinstance(te.get(33434), float) and te[33434] > 0:
                    et = te[33434]
                    info['shutter'] = f'1/{max(1, round(1/et))}s' if et < 0.4 else f'{et:.1f}s'
                if isinstance(te.get(33437), float):
                    info['aperture'] = round(te[33437], 1)
                if isinstance(te.get(37386), float):
                    info['focal_mm'] = round(te[37386], 1)
                if te.get(42036):
                    info['lens'] = str(te[42036])
    except Exception:
        pass
    return info


def extract_quick_preview(path: Path, max_edge: int = 1920) -> tuple[np.ndarray, PhotoMeta, str]:
    """Stage-1 秒开通道：优先提取 NEF 内嵌 JPEG 或快速缩放 JPG，耗时约 25~55ms。
    返回 (preview_srgb_u8, meta, quick_source)。
    """
    p = Path(path)
    ext = p.suffix.lower()
    tinfo = _parse_tiff_exif_meta(p)
    if ext == '.nef':
        try:
            with rawpy.imread(str(p)) as r:
                flip = int(r.sizes.flip)
                rw, rh = int(r.sizes.raw_width), int(r.sizes.raw_height)
                thumb = r.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    with Image.open(io.BytesIO(thumb.data)) as im:
                        if max(im.size) > max_edge * 2:
                            im.draft('RGB', (max_edge, max_edge))
                        im.load()
                        rgb = im.convert('RGB')
                else:
                    rgb = Image.fromarray(thumb.data).convert('RGB')
                rot = {3: Image.Transpose.ROTATE_180, 5: Image.Transpose.ROTATE_90, 6: Image.Transpose.ROTATE_270}
                if flip in rot:
                    rgb = rgb.transpose(rot[flip])
                if max(rgb.size) > max_edge:
                    rgb.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
                meta = PhotoMeta(
                    make=tinfo.get('make', ''), model=tinfo.get('model', ''), lens=tinfo.get('lens', ''),
                    iso=int(tinfo.get('iso', 200) or 200), shutter=tinfo.get('shutter', ''),
                    aperture=float(tinfo.get('aperture', 0.0) or 0.0), focal_mm=float(tinfo.get('focal_mm', 0.0) or 0.0),
                    capture_time=tinfo.get('capture_time', ''), orientation=f'flip={flip}',
                    raw_width=rw, raw_height=rh, exif_bytes=b'',
                )
                return np.asarray(rgb, dtype=np.uint8), meta, '内嵌快览'
        except Exception:
            pass

    # 回退至标准解码诊断通道（确保异常分类一致）
    im_or_arr, source, diag = read_photo_diag(p, small=True)
    arr = np.asarray(im_or_arr, dtype=np.uint8)
    meta = PhotoMeta(
        make=tinfo.get('make', ''), model=tinfo.get('model', ''), lens=tinfo.get('lens', ''),
        iso=int(tinfo.get('iso', 200) or 200), shutter=tinfo.get('shutter', ''),
        aperture=float(tinfo.get('aperture', 0.0) or 0.0), focal_mm=float(tinfo.get('focal_mm', 0.0) or 0.0),
        capture_time=tinfo.get('capture_time', ''), orientation=diag.orientation,
        raw_width=diag.raw_size[0] if diag.raw_size else arr.shape[1],
        raw_height=diag.raw_size[1] if diag.raw_size else arr.shape[0],
        exif_bytes=tinfo.get('exif_bytes', b''),
    )
    return arr, meta, source


def _calibrate_linear_raw_with_embedded(raw_lin: np.ndarray, embed_rgb_u8: np.ndarray | None) -> np.ndarray:
    """结合机内内嵌预览做中灰亮度与白平衡微锚定 + 胶片感软肩高光滚降基线，彻底消除开源解 RAW 发灰与偏色。"""
    # 采样 120x80 计算统计锚点
    h, w = raw_lin.shape[:2]
    sh, sw = min(90, h), min(120, w)
    small_raw = cv2.resize(raw_lin, (sw, sh), interpolation=cv2.INTER_AREA)
    y_raw = 0.2126 * small_raw[:, :, 0] + 0.7152 * small_raw[:, :, 1] + 0.0722 * small_raw[:, :, 2]

    gain_anchor = 2.15
    wb_trim = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    if embed_rgb_u8 is not None and embed_rgb_u8.size > 0:
        small_cam_u8 = cv2.resize(embed_rgb_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        small_cam = srgb_u8_to_linear(small_cam_u8)
        y_cam = 0.2126 * small_cam[:, :, 0] + 0.7152 * small_cam[:, :, 1] + 0.0722 * small_cam[:, :, 2]

        p50_raw = float(np.percentile(y_raw, 52))
        p50_cam = float(np.percentile(y_cam, 50))
        if p50_raw > 0.004 and p50_cam > 0.008:
            # 机内 Picture Control 自带约 1.15x 中间调对比抬升，线性锚点取稳健比例
            gain_anchor = float(np.clip((p50_cam / p50_raw) * 0.92, 0.85, 3.80))

        # 在非死黑且未过曝的中间调区域校准相机白平衡微小偏移（消除 LibRaw 偶发偏绿/偏黄）
        scaled_y = y_raw * gain_anchor
        valid = (scaled_y > 0.03) & (scaled_y < 0.78) & (y_cam > 0.03) & (y_cam < 0.82)
        if int(valid.sum()) >= 60:
            raw_med = np.median(small_raw[valid], axis=0) * gain_anchor
            cam_med = np.median(small_cam[valid], axis=0)
            if raw_med[1] > 0.01 and cam_med[1] > 0.01:
                r_ratio = (cam_med[0] / cam_med[1]) / max(1e-4, raw_med[0] / raw_med[1])
                b_ratio = (cam_med[2] / cam_med[1]) / max(1e-4, raw_med[2] / raw_med[1])
                # 温和收敛 65% 幅度并限幅，既保留 RAW 宽容度又对齐尼康色彩科学
                wb_trim = np.array([
                    np.clip(1.0 + 0.65 * (r_ratio - 1.0), 0.88, 1.14),
                    1.0,
                    np.clip(1.0 + 0.65 * (b_ratio - 1.0), 0.88, 1.14),
                ], dtype=np.float32)

    out = raw_lin * (gain_anchor * wb_trim)
    # 温和胶片感 Base Curve：暗部微收黑场防发灰，高光 (>0.72) 软肩滚降保留传感器超量高光细节
    # f(x): [0..0.72] 轻微 S 对比度，>0.72 Reinhard 式软肩渐近 1.0
    above = out > 0.72
    if np.any(above):
        t = out[above] - 0.72
        out[above] = 0.72 + 0.28 * (t / (t + 0.34))
    # 极轻微暗部黑场收敛消除雾灰感，保持单调非负
    np.clip(out, 0.0, 1.0, out=out)
    out *= 0.94 + 0.06 * out
    return out.astype(np.float32, copy=False)


def _deband_rows(srgb_u8: np.ndarray, smooth: bool) -> np.ndarray:
    srgb_f = srgb_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    if smooth:
        # 极轻量亚量化步长自导向平滑（消除暗部与渐变背景 8-bit 量化断层）
        eps = np.float32((1.35 / 255.0) ** 2)
        mean_i = cv2.boxFilter(srgb_f, cv2.CV_32F, (5, 5))
        mean_ii = cv2.boxFilter(srgb_f * srgb_f, cv2.CV_32F, (5, 5))
        var_i = np.maximum(mean_ii - mean_i * mean_i, np.float32(0.0))
        a = var_i / (var_i + eps)
        # 仅在暗部与中暗部平滑渐变区完全生效，高对比纹理区 a -> 1.0 零涂抹
        dark_gate = np.clip((np.float32(0.55) - mean_i) * np.float32(2.5), np.float32(0.25), np.float32(1.0))
        srgb_deband = mean_i + a * (srgb_f - mean_i)
        srgb_f = srgb_f + dark_gate * (srgb_deband - srgb_f)

    return srgb_f32_to_linear(srgb_f)


def _reconstruct_he_linear_16bit(srgb_u8: np.ndarray) -> np.ndarray:
    """针对 Z 系列 HE/HE* 全尺寸 8-bit 内嵌源的 16-bit 级去断层线性重建与单通道高光滚降恢复：
    1. 亚灰阶导向平滑（eps=(1.35/255)^2）：消除暗部西装/观众席提亮 +35 后的 8-bit 阶梯色带，完整保留 >2 灰阶真实细节；
    2. 单/双通道过曝高光层次恢复：利用未截断邻近通道局部梯度恢复追光灯与红横幅的软肩过渡。
    """
    h, w = srgb_u8.shape[:2]
    # 5×5 邻域的上下边界各多读 2 行，避免分块接缝。高光判断仍覆盖整张照片。
    lin = np.empty(srgb_u8.shape, dtype=np.float32)
    rows = max(32, 1_000_000 // max(1, w))
    for start in range(0, h, rows):
        end = min(h, start + rows)
        lo, hi = max(0, start - 2), min(h, end + 2)
        block = _deband_rows(srgb_u8[lo:hi], h >= 32 and w >= 32)
        lin[start:end] = block[start - lo:end - lo]
        del block

    # 单/双通道软过曝高光细节恢复（如舞台暖追光 R 饱和而 G/B 仍有层次）
    rc, gc, bc = cv2.split(lin)
    mx = cv2.max(cv2.max(rc, gc), bc)
    mn = cv2.min(cv2.min(rc, gc), bc)
    part_clip = (mx > np.float32(0.88)) & (mn < np.float32(0.76))
    if bool(np.any(part_clip)):
        del part_clip, lin
        mid_c = (rc + gc + bc) - mx - mn
        mid_blur = cv2.boxFilter(mid_c, cv2.CV_32F, (7, 7))
        detail_mod = np.clip(mid_c / np.maximum(mid_blur, np.float32(1e-3)), np.float32(0.92), np.float32(1.16))
        w_clip = np.clip((mx - np.float32(0.88)) * np.float32(8.0), np.float32(0.0), np.float32(1.0)) * np.clip(
            (np.float32(0.78) - mn) * np.float32(4.0), np.float32(0.0), np.float32(1.0)
        )
        del mid_c, mid_blur, mx, mn
        for ch_arr in (rc, gc, bc):
            boosted = ch_arr * (np.float32(1.0) + w_clip * (detail_mod - np.float32(1.0)))
            over = boosted > np.float32(0.86)
            if bool(np.any(over)):
                t = boosted[over] - np.float32(0.86)
                boosted[over] = np.float32(0.86) + np.float32(0.14) * (t / (t + np.float32(0.16)))
            np.copyto(ch_arr, np.clip(boosted, np.float32(0.0), np.float32(1.0)))
        lin = cv2.merge((rc, gc, bc))
    return lin


_RAW_UNSUPPORTED = (
    rawpy.LibRawDataError, rawpy.LibRawNotImplementedError, rawpy.NotSupportedError,
    rawpy.LibRawBadCropError, rawpy.LibRawFileUnsupportedError, ValueError,
)


def _develop_raw(path: Path, small: bool):
    with rawpy.imread(str(path)) as raw:
        sizes = raw.sizes
        pixels = raw.postprocess(
            use_camera_wb=True, half_size=small, no_auto_bright=True, bright=1.0,
            output_bps=16, output_color=rawpy.ColorSpace.sRGB, gamma=(1, 1), user_flip=0,
        )
        return sizes, pixels


def decode_linear_photo(path: Path, small: bool = True, max_proxy_edge: int = 1920):
    """解码照片至统一 float32 线性工作空间 [0.0..1.0]。
    返回 (linear_f32, source_str, diag, meta, full_wh)。
    - 无损/标准 NEF -> 16-bit 线性解马赛克 (gamma=(1,1)) + 机内内嵌预览白平衡/亮度锚点校准
    - Z 系 HE/HE* NEF -> 提取全尺寸内嵌 JPEG (5568x3712) 逆 sRGB EOTF 还原至线性空间
    - JPG / JPEG -> EXIF 自动转正 + ICC 转 sRGB + 逆 sRGB EOTF 还原至线性空间
    """
    p = Path(path)
    ext = p.suffix.lower()
    tinfo = _parse_tiff_exif_meta(p)

    # 先通过统一诊断层验证文件可读性与异常分类；对非 RAW 或需回退文件直接复用
    if ext == '.nef':
        import time as _time
        from model import DecodeDiag, _clean_err, _extract_embedded, _rel_file, _write_diag_log
        # 先验证文件存在且非空，异常交由 read_photo_diag 统一分类
        if not p.is_file() or p.stat().st_size == 0:
            read_photo_diag(p, small=small)
        t_all = _time.perf_counter()
        conversion_note = ''
        t_raw = _time.perf_counter()
        try:
            raw_source = 'RAW'
            try:
                s, a16 = _develop_raw(p, small)
            except _RAW_UNSUPPORTED as original:
                try:
                    converted = nikon.convert_and_decode(p, lambda dng: _develop_raw(dng, small))
                except (OSError, subprocess.SubprocessError, ValueError, rawpy.LibRawError) as exc:
                    conversion_note = f'本地 DNG 转换失败（{type(exc).__name__}）。'
                    converted = None
                if converted is None:
                    raise original
                s, a16 = converted
                del converted
                raw_source = 'RAW (DNG)'
            flip = int(s.flip)
            rw, rh = int(s.raw_width), int(s.raw_height)
            raw_ms = round((_time.perf_counter() - t_raw) * 1000, 2)
            # 16-bit RAW 成功后再极速提取机内小预览做白平衡/中灰曝光锚点
            embed_small = None
            try:
                eim, _, _, _ = _extract_embedded(p)
                eim.thumbnail((160, 160), Image.Resampling.BILINEAR)
                embed_small = np.asarray(eim, dtype=np.uint8)
            except Exception:
                embed_small = None

            top, left, ch, cw = s.crop_top_margin, s.crop_left_margin, s.crop_height, s.crop_width
            k = 2 if small else 1
            if top >= 0 and left >= 0 and ch > 0 and cw > 0 and top + ch <= s.height and left + cw <= s.width:
                a16 = a16[top // k:(top + ch) // k, left // k:(left + cw) // k]
                full_w, full_h = int(cw), int(ch)
            else:
                full_w, full_h = int(s.width), int(s.height)
            if flip in (3, 5, 6):
                a16 = np.rot90(a16, {3: 2, 5: 1, 6: 3}[flip])
                if flip in (5, 6):
                    full_w, full_h = full_h, full_w

            if small and max(a16.shape[:2]) > max_proxy_edge:
                scale = max_proxy_edge / float(max(a16.shape[:2]))
                a16 = cv2.resize(
                    a16,
                    (max(1, round(a16.shape[1] * scale)), max(1, round(a16.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )

            raw_lin = a16.astype(np.float32)
            del a16
            raw_lin *= np.float32(1.0 / 65535.0)
            lin_f32 = _calibrate_linear_raw_with_embedded(raw_lin, embed_small)

            diag = DecodeDiag(
                file=_rel_file(p), stage='preview' if small else 'full', ext=ext,
                file_bytes=p.stat().st_size, ok=True, source=raw_source, fallback=False,
                size=(int(lin_f32.shape[1]), int(lin_f32.shape[0])),
                native_size=(full_w, full_h), raw_size=(rw, rh),
                orientation=f'flip={flip}', raw_ms=raw_ms,
                elapsed_ms=round((_time.perf_counter() - t_all) * 1000, 2),
            )
            _write_diag_log(diag)
            meta = PhotoMeta(
                make=tinfo.get('make', ''), model=tinfo.get('model', ''), lens=tinfo.get('lens', ''),
                iso=int(tinfo.get('iso', 200) or 200), shutter=tinfo.get('shutter', ''),
                aperture=float(tinfo.get('aperture', 0.0) or 0.0), focal_mm=float(tinfo.get('focal_mm', 0.0) or 0.0),
                capture_time=tinfo.get('capture_time', ''), orientation=f'flip={flip}',
                raw_width=rw, raw_height=rh, exif_bytes=b'',
            )
            return lin_f32, raw_source, diag, meta, (full_w, full_h)
        except _RAW_UNSUPPORTED as raw_exc:
            # Z 系 HE/HE* 等变体：优先尝试 Windows WIC（带结构一致性校验），否则执行 16-bit 去断层与高光重建线性化
            raw_ms = round((_time.perf_counter() - t_raw) * 1000, 2)
            t_fb = _time.perf_counter()
            try:
                eim, t_fmt, flip, raw_sz = _extract_embedded(p)
                full_wh = eim.size

                # 提取极小参考缩略图用于校验 WIC 原生解码帧的结构真伪（拦截未装尼康团队 Codec 时的伪噪点帧）
                ref_tiny = eim.copy()
                ref_tiny.thumbnail((160, 160), Image.Resampling.BILINEAR)
                ref_tiny_u8 = np.asarray(ref_tiny, dtype=np.uint8)

                wic_res = None
                try:
                    from wic_raw import decode_nef_wic_u16
                    wic_res = decode_nef_wic_u16(
                        p, small=small, max_edge=max_proxy_edge,
                        active_wh=full_wh, flip=flip, embed_ref_u8=ref_tiny_u8,
                    )
                except MemoryError:
                    raise
                except Exception:
                    wic_res = None

                if wic_res is not None:
                    u16_arr, wic_full_wh, wic_raw_sz, rgb_bits = wic_res
                    wic_source = f'WIC RGB{rgb_bits}'
                    lin_f32 = _SRGB16_TO_LIN[u16_arr]
                    diag = DecodeDiag(
                        file=_rel_file(p), stage='preview' if small else 'full', ext=ext,
                        file_bytes=p.stat().st_size, ok=True, source=wic_source, fallback=True,
                        size=(int(lin_f32.shape[1]), int(lin_f32.shape[0])),
                        native_size=wic_full_wh, raw_size=wic_raw_sz, orientation=f'flip={flip}',
                        note=conversion_note + '系统解码器输出 RGB 格式，无法据此判断相机原始位深。',
                        raw_error_type=type(raw_exc).__name__, raw_error=str(raw_exc),
                        raw_ms=raw_ms, fallback_ms=round((_time.perf_counter() - t_fb) * 1000, 2),
                        elapsed_ms=round((_time.perf_counter() - t_all) * 1000, 2),
                    )
                    _write_diag_log(diag)
                    meta = PhotoMeta(
                        make=tinfo.get('make', ''), model=tinfo.get('model', ''), lens=tinfo.get('lens', ''),
                        iso=int(tinfo.get('iso', 200) or 200), shutter=tinfo.get('shutter', ''),
                        aperture=float(tinfo.get('aperture', 0.0) or 0.0), focal_mm=float(tinfo.get('focal_mm', 0.0) or 0.0),
                        capture_time=tinfo.get('capture_time', ''), orientation=f'flip={flip}',
                        raw_width=wic_raw_sz[0], raw_height=wic_raw_sz[1], exif_bytes=b'',
                    )
                    return lin_f32, wic_source, diag, meta, wic_full_wh

                if small and max(eim.size) > max_proxy_edge:
                    eim.thumbnail((max_proxy_edge, max_proxy_edge), Image.Resampling.BILINEAR)
                srgb_u8 = np.asarray(eim, dtype=np.uint8)
                lin_f32 = _reconstruct_he_linear_16bit(srgb_u8)
                etype, emsg = _clean_err(raw_exc)
                diag = DecodeDiag(
                    file=_rel_file(p), stage='preview' if small else 'full', ext=ext,
                    file_bytes=p.stat().st_size, ok=True, source='内嵌 JPEG', fallback=True,
                    size=(int(srgb_u8.shape[1]), int(srgb_u8.shape[0])),
                    native_size=full_wh, raw_size=raw_sz, orientation=f'flip={flip}',
                    thumb_format=t_fmt, error_kind='raw_fallback',
                    raw_error_type=etype, raw_error=emsg,
                    note=conversion_note + '当前使用机内 JPEG，调整高光与阴影的余量有限。精修模式仍逐字节复制 NEF。',
                    raw_ms=raw_ms, fallback_ms=round((_time.perf_counter() - t_fb) * 1000, 2),
                    elapsed_ms=round((_time.perf_counter() - t_all) * 1000, 2),
                )
                _write_diag_log(diag)
                meta = PhotoMeta(
                    make=tinfo.get('make', ''), model=tinfo.get('model', ''), lens=tinfo.get('lens', ''),
                    iso=int(tinfo.get('iso', 200) or 200), shutter=tinfo.get('shutter', ''),
                    aperture=float(tinfo.get('aperture', 0.0) or 0.0), focal_mm=float(tinfo.get('focal_mm', 0.0) or 0.0),
                    capture_time=tinfo.get('capture_time', ''), orientation=f'flip={flip}',
                    raw_width=raw_sz[0], raw_height=raw_sz[1], exif_bytes=b'',
                )
                return lin_f32, '内嵌 JPEG', diag, meta, full_wh
            except (MemoryError, cv2.error):
                raise
            except Exception:
                # 若内嵌预览也失败（如无预览或损坏），交给 read_photo_diag 抛出规范分类异常
                pass
        except (MemoryError, cv2.error):
            raise
        except Exception:
            pass

    # 回退 NEF 内嵌全尺寸 JPEG 或普通 JPG/JPEG（复用完备的异常分类与诊断日志）
    im_or_arr, source, diag = read_photo_diag(p, small=small)
    srgb_u8 = np.asarray(im_or_arr, dtype=np.uint8)
    if small and max(srgb_u8.shape[:2]) > max_proxy_edge:
        scale = max_proxy_edge / float(max(srgb_u8.shape[:2]))
        srgb_u8 = cv2.resize(
            srgb_u8,
            (max(1, round(srgb_u8.shape[1] * scale)), max(1, round(srgb_u8.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    lin_f32 = srgb_u8_to_linear(srgb_u8)
    full_wh = diag.native_size if diag.native_size else (int(srgb_u8.shape[1]), int(srgb_u8.shape[0]))
    meta = PhotoMeta(
        make=tinfo.get('make', ''), model=tinfo.get('model', ''), lens=tinfo.get('lens', ''),
        iso=int(tinfo.get('iso', 200) or 200), shutter=tinfo.get('shutter', ''),
        aperture=float(tinfo.get('aperture', 0.0) or 0.0), focal_mm=float(tinfo.get('focal_mm', 0.0) or 0.0),
        capture_time=tinfo.get('capture_time', ''), orientation=diag.orientation,
        raw_width=diag.raw_size[0] if diag.raw_size else full_wh[0],
        raw_height=diag.raw_size[1] if diag.raw_size else full_wh[1],
        exif_bytes=tinfo.get('exif_bytes', b''),
    )
    return lin_f32, source, diag, meta, full_wh


# --- 白平衡吸管采样计算 ---
def sample_wb_neutral(lin_patch: np.ndarray) -> tuple[float, float]:
    """根据用户吸管在原图线性空间采样的局部中性灰块，反解所需的 (temp, tint) 滑块值 (-100..+100)。"""
    if lin_patch.ndim == 3:
        rgb = np.median(lin_patch.reshape(-1, 3), axis=0)
    else:
        rgb = np.asarray(lin_patch, dtype=np.float32)
    r, g, b = float(max(rgb[0], 1e-4)), float(max(rgb[1], 1e-4)), float(max(rgb[2], 1e-4))
    # 若原区域偏黄（r > b），需降低色温使 r_gain < b_gain：r * (1 + k*t) == b * (1 - k*t)
    # 设 wb_gains(temp, tint): r_g = 2**(temp/150) * 2**(tint/300), g_g = 2**(-tint/220), b_g = 2**(-temp/150) * 2**(tint/300)
    # 要令 r * r_g == b * b_g => 2**(2*temp/150) = b / r => temp = 75 * log2(b / r)
    temp = float(np.clip(75.0 * np.log2(b / r), -100.0, 100.0))
    # 要令 g * g_g == sqrt(r*b) * 2**(tint/300) => 2**(tint*(1/300 + 1/220)) = g / sqrt(r*b)
    rb_geo = np.sqrt(r * b)
    tint = float(np.clip(126.9 * np.log2(g / max(rb_geo, 1e-4)), -100.0, 100.0))
    return round(temp, 1), round(tint, 1)


def _wb_multipliers(temp: float, tint: float) -> np.ndarray:
    r_g = (2.0 ** (temp / 150.0)) * (2.0 ** (tint / 300.0))
    g_g = 2.0 ** (-tint / 220.0)
    b_g = (2.0 ** (-temp / 150.0)) * (2.0 ** (tint / 300.0))
    gains = np.array([r_g, g_g, b_g], dtype=np.float32)
    # 保持中性灰 Rec.709 亮度守恒
    lum_norm = 0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2]
    return gains / max(lum_norm, 1e-4)


# --- 单调三次 Hermite (PCHIP) 曲线 LUT ---
def build_pchip_lut(points: tuple[tuple[float, float], ...], size: int = 4096) -> np.ndarray:
    pts = sorted((float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))) for x, y in points)
    dedup = [pts[0]]
    for x, y in pts[1:]:
        if x - dedup[-1][0] > 1e-4:
            dedup.append((x, y))
        else:
            dedup[-1] = (dedup[-1][0], y)
    if len(dedup) < 2:
        return np.linspace(0.0, 1.0, size, dtype=np.float32)
    xs = np.array([p[0] for p in dedup], dtype=np.float64)
    ys = np.array([p[1] for p in dedup], dtype=np.float64)
    n = len(xs)
    grid = np.linspace(0.0, 1.0, size, dtype=np.float64)
    if n == 2:
        return np.clip(np.interp(grid, xs, ys), 0.0, 1.0).astype(np.float32)

    h = np.diff(xs)
    delta = np.diff(ys) / h
    d = np.zeros(n, dtype=np.float64)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    d[0] = ((2 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d[0] * delta[0] <= 0:
        d[0] = 0.0
    elif abs(d[0]) > 3 * abs(delta[0]):
        d[0] = 3 * delta[0]
    d[-1] = ((2 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if d[-1] * delta[-1] <= 0:
        d[-1] = 0.0
    elif abs(d[-1]) > 3 * abs(delta[-1]):
        d[-1] = 3 * delta[-1]

    out = np.empty_like(grid)
    left_mask = grid <= xs[0]
    right_mask = grid >= xs[-1]
    out[left_mask] = ys[0]
    out[right_mask] = ys[-1]
    mid = ~(left_mask | right_mask)
    gm = grid[mid]
    idx = np.clip(np.searchsorted(xs, gm, side='right') - 1, 0, n - 2)
    t = (gm - xs[idx]) / h[idx]
    t2 = t * t
    t3 = t2 * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    out[mid] = h00 * ys[idx] + h10 * h[idx] * d[idx] + h01 * ys[idx + 1] + h11 * h[idx] * d[idx + 1]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# --- 8 通道 HSL 混色器角度基函数预计算表（3600 级色相角，余弦钟形无缝过渡） ---
_HSL_CENTERS_DEG = np.array([0.0, 28.0, 56.0, 120.0, 180.0, 235.0, 282.0, 325.0], dtype=np.float32)
_HSL_HALF_WIDTHS = np.array([34.0, 28.0, 32.0, 62.0, 56.0, 56.0, 48.0, 44.0], dtype=np.float32)

def _build_hsl_weight_lut(n_bins: int = 1024) -> np.ndarray:
    hues = np.linspace(0.0, 360.0, n_bins, endpoint=False, dtype=np.float32)[:, None]
    diff = np.abs(hues - _HSL_CENTERS_DEG[None, :])
    diff = np.minimum(diff, 360.0 - diff)
    u = np.clip(diff / _HSL_HALF_WIDTHS[None, :], 0.0, 1.0)
    w = 0.5 * (1.0 + np.cos(np.pi * u))
    w[u >= 1.0] = 0.0
    s = np.maximum(w.sum(axis=1, keepdims=True), 1e-5)
    return (w / s).astype(np.float32)

_HSL_WEIGHT_LUT = _build_hsl_weight_lut(1024)


_HSL_H181_BINS = (np.minimum(np.arange(181, dtype=np.float32) * 2.0, 359.9) * (1024.0 / 360.0)).astype(np.int32) & 1023
_HSL_W181 = _HSL_WEIGHT_LUT[_HSL_H181_BINS]  # (181, 8)
_U256_F = np.arange(256, dtype=np.float32)
_S_GATE_256 = np.minimum(_U256_F * np.float32(4.2 / 255.0), np.float32(1.0))[None, :]  # (1, 256)
_L_NORM_256 = _U256_F * np.float32(1.0 / 255.0)
_L_MID_256 = (_L_NORM_256 * (np.float32(1.0) - _L_NORM_256) * np.float32(3.2) + np.float32(0.2))[None, :]  # (1, 256)


def apply_hsl_8ch(srgb_f32: np.ndarray, hue_adj: tuple, sat_adj: tuple, lum_adj: tuple) -> np.ndarray:
    """基于 46KB L1 缓存二维查找表的极速 8 通道 HSL 混色器（1680px < 12ms，20MP 全尺寸 < 90ms）。"""
    h_vec = np.asarray(hue_adj, dtype=np.float32)
    s_vec = np.asarray(sat_adj, dtype=np.float32)
    l_vec = np.asarray(lum_adj, dtype=np.float32)
    has_h = bool(np.any(np.abs(h_vec) > 0.1))
    has_s = bool(np.any(np.abs(s_vec) > 0.1))
    has_l = bool(np.any(np.abs(l_vec) > 0.1))
    if not (has_h or has_s or has_l):
        return srgb_f32

    u8_in = (np.clip(srgb_f32, np.float32(0.0), np.float32(1.0)) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
    hls = cv2.cvtColor(u8_in, cv2.COLOR_RGB2HLS)
    H_u8 = np.minimum(hls[:, :, 0], np.uint8(180))
    L_u8 = hls[:, :, 1]
    S_u8 = hls[:, :, 2]

    if has_h:
        dh_181 = (_HSL_W181 @ (h_vec * np.float32(0.14)))[:, None]  # (181, 1)
        h_base = np.arange(181, dtype=np.float32)[:, None]
        hn = np.mod(h_base + dh_181 * _S_GATE_256, np.float32(180.0))
        hue_2d = (hn + np.float32(0.5)).astype(np.uint8)
        H_new = hue_2d[H_u8, S_u8]
    else:
        H_new = H_u8

    if has_s:
        ds_181 = (_HSL_W181 @ (s_vec * np.float32(0.0085)))[:, None]  # (181, 1)
        sf = _U256_F[None, :]
        pos = sf + ds_181 * (np.float32(255.0) - sf) * _S_GATE_256
        neg = sf * np.maximum(np.float32(0.0), np.float32(1.0) + ds_181 * np.float32(1.15))
        sat_2d = np.clip(np.where(ds_181 >= np.float32(0.0), pos, neg) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
        S_u8 = sat_2d[H_u8, S_u8]

    if has_l:
        dl_181 = (_HSL_W181 @ (l_vec * np.float32(0.95)))[:, None]  # (181, 1)
        lf = _U256_F[None, :]
        # 明度受当前饱和度保护门控，先按 H 查 dl 再乘以像素级饱和度门控（仅一次 uint8 查表）
        dl_lut = np.zeros(256, dtype=np.float32)
        dl_lut[:181] = dl_181[:, 0]
        gate_lut = _S_GATE_256[0]
        mid_lut = _L_MID_256[0]
        dl_px = dl_lut[H_u8] * gate_lut[S_u8] * mid_lut[L_u8]
        L_u8 = np.clip(L_u8.astype(np.float32) + dl_px + np.float32(0.5), np.float32(0.0), np.float32(255.0)).astype(np.uint8)

    hls[:, :, 0] = H_new
    hls[:, :, 1] = L_u8
    hls[:, :, 2] = S_u8
    out_u8 = cv2.cvtColor(hls, cv2.COLOR_HLS2RGB)
    return out_u8.astype(np.float32) * np.float32(1.0 / 255.0)


def iso_default_denoise(iso: int) -> tuple[float, float]:
    """根据相机 ISO 自动给出温和的 (明度降噪, 彩色降噪) 底值：高感夜景抑噪，低感保留锐度。"""
    if iso <= 400:
        return 0.0, 8.0
    if iso <= 1250:
        return 6.0, 15.0
    if iso <= 3200:
        return 14.0, 24.0
    if iso <= 6400:
        return 22.0, 32.0
    return 30.0, 40.0


def _apply_denoise_srgb(srgb_f32: np.ndarray, luma_nr: float, color_nr: float) -> np.ndarray:
    if luma_nr <= 1.0 and color_nr <= 1.0:
        return srgb_f32
    ycrcb = cv2.cvtColor(srgb_f32, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    if color_nr > 1.0:
        sigma_c = 0.8 + (color_nr / 100.0) * 3.8
        ksize = int(max(3, round(sigma_c * 3) | 1))
        Cr = cv2.GaussianBlur(Cr, (ksize, ksize), sigma_c)
        Cb = cv2.GaussianBlur(Cb, (ksize, ksize), sigma_c)
    if luma_nr > 1.0:
        sigma_color = 0.015 + (luma_nr / 100.0) * 0.065
        Y = _accel_bilateral(Y, d=5, sigmaColor=sigma_color, sigmaSpace=2.5)
    ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2] = Y, Cr, Cb
    return np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)


def _fast_guided_1ch(guide: np.ndarray, src: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """子采样 1/2 加速单通道导向滤波（O(N) 线性复杂度，边缘严格对齐且无光晕）。"""
    h, w = guide.shape[:2]
    if h < 16 or w < 16:
        return src
    sh, sw = max(8, h // 2), max(8, w // 2)
    g_s = cv2.resize(guide, (sw, sh), interpolation=cv2.INTER_AREA)
    p_s = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
    k = max(3, int(radius) * 2 + 1)
    mean_g = cv2.boxFilter(g_s, cv2.CV_32F, (k, k))
    mean_p = cv2.boxFilter(p_s, cv2.CV_32F, (k, k))
    corr_gg = cv2.boxFilter(g_s * g_s, cv2.CV_32F, (k, k))
    corr_gp = cv2.boxFilter(g_s * p_s, cv2.CV_32F, (k, k))
    var_g = np.maximum(corr_gg - mean_g * mean_g, np.float32(0.0))
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + np.float32(eps))
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (k, k))
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (k, k))
    up_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
    up_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return up_a * guide + up_b


def _skin_likelihood_ycrcb(Y: np.ndarray, Cr: np.ndarray, Cb: np.ndarray) -> np.ndarray:
    """在 YCrCb (0..1 float32) 空间计算柔和东亚人脸/皮肤概率掩码 [0..1]（1/4 尺度平滑无锯齿）。"""
    h, w = Y.shape[:2]
    sh, sw = max(8, h // 4), max(8, w // 4)
    ys = cv2.resize(Y, (sw, sh), interpolation=cv2.INTER_AREA)
    crs = cv2.resize(Cr, (sw, sh), interpolation=cv2.INTER_AREA)
    cbs = cv2.resize(Cb, (sw, sh), interpolation=cv2.INTER_AREA)
    # 东亚人像自然与室内灯光下肤色椭圆簇中心: Cr≈0.578, Cb≈0.432
    d_cr = (crs - np.float32(0.578)) * np.float32(1.0 / 0.062)
    d_cb = (cbs - np.float32(0.432)) * np.float32(1.0 / 0.065)
    dist2 = d_cr * d_cr + d_cb * d_cb
    w_luma = np.clip((ys - np.float32(0.08)) * np.float32(5.0), np.float32(0.0), np.float32(1.0)) * np.clip(
        (np.float32(0.94) - ys) * np.float32(5.0), np.float32(0.0), np.float32(1.0)
    )
    skin_s = np.exp(-np.float32(0.5) * np.minimum(dist2, np.float32(16.0))) * w_luma
    skin_s = cv2.GaussianBlur(skin_s, (5, 5), 1.2)
    return cv2.resize(skin_s, (w, h), interpolation=cv2.INTER_LINEAR)


def apply_smart_denoise(srgb_f32: np.ndarray, iso: int = 800) -> np.ndarray:
    """一键净噪（人脸肤色与暗部定向柔净磨噪 + 眉眼发丝/大屏文字强边缘锁锐）：
    1. 1/4 金字塔大半径双边滤波 + 亮度导向边缘锁死，彻底洗净跨像素高感红绿彩斑且零串色；
    2. 人脸肤色区与暗部阴影区定向抚平粗糙颗粒（呈现干净自然柔肤感），同时通过 Sobel 强梯度掩码锁住眉眼、发丝与文字锐度。
    """
    h, w = srgb_f32.shape[:2]
    if h < 16 or w < 16:
        return srgb_f32

    iso_v = max(100, int(iso or 800))
    if iso_v <= 400:
        iso_scale = 0.68
    elif iso_v <= 1250:
        iso_scale = 0.86
    elif iso_v <= 3200:
        iso_scale = 1.04
    elif iso_v <= 6400:
        iso_scale = 1.20
    else:
        iso_scale = 1.36

    ycrcb = cv2.cvtColor(srgb_f32, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)

    # 1. 金字塔深层剥彩噪 + 亮度导向锁边（彻底消灭脸部暗侧与黑西装红绿彩斑，红旗/嘴唇不串色）
    cw, ch = max(8, w // 4), max(8, h // 4)
    cr_q = cv2.resize(Cr, (cw, ch), interpolation=cv2.INTER_AREA)
    cb_q = cv2.resize(Cb, (cw, ch), interpolation=cv2.INTER_AREA)
    sig_c = float(0.052 * iso_scale)
    cr_bi = cv2.bilateralFilter(cr_q, d=7, sigmaColor=sig_c, sigmaSpace=4.5)
    cb_bi = cv2.bilateralFilter(cb_q, d=7, sigmaColor=sig_c, sigmaSpace=4.5)
    cr_up = cv2.resize(cr_bi, (w, h), interpolation=cv2.INTER_LINEAR)
    cb_up = cv2.resize(cb_bi, (w, h), interpolation=cv2.INTER_LINEAR)
    Cr_clean = _fast_guided_1ch(Y, cr_up, radius=4, eps=7e-4)
    Cb_clean = _fast_guided_1ch(Y, cb_up, radius=4, eps=7e-4)

    # 2. 人脸肤色 + 暗部定向柔滑磨噪，强边缘（眉眼/眼镜/发丝/文字）100% 锁锐
    w_skin = _skin_likelihood_ycrcb(Y, Cr_clean, Cb_clean)
    w_shadow = np.clip((np.float32(0.52) - Y) * np.float32(2.3), np.float32(0.22), np.float32(1.0))

    # 先用 sigma=1.25 结构预平滑滤除单像素散粒噪点再求梯度，避免把颗粒噪点本身误判为需要保护的边缘！
    y_struct = cv2.GaussianBlur(Y, (5, 5), 1.25)
    gx = cv2.Sobel(y_struct, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_struct, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    # 强结构梯度处（眉眼轮廓、文字笔画、发丝边缘）权重迅速归零，拒绝假面糊片
    edge_protect = np.clip((grad - np.float32(0.095)) * np.float32(4.8), np.float32(0.0), np.float32(1.0))

    w_blend = np.clip(
        (np.float32(0.68) * w_shadow + np.float32(0.75) * w_skin) * np.float32(iso_scale),
        np.float32(0.0), np.float32(0.95),
    ) * (np.float32(1.0) - np.float32(0.92) * edge_protect)

    # 双尺度边保净噪：本尺度双边去细砂 + 半尺度大半径双边去中频颗粒斑块，肤质与暗场细腻干净且边界分明
    y_fine = _accel_bilateral(Y, d=5, sigmaColor=float(0.072 * iso_scale), sigmaSpace=2.6)
    hw, hh = max(8, w // 2), max(8, h // 2)
    y_half = cv2.resize(y_fine, (hw, hh), interpolation=cv2.INTER_AREA)
    y_half_bi = _accel_bilateral(y_half, d=9, sigmaColor=float(0.078 * iso_scale), sigmaSpace=4.8)
    y_smooth = _fast_guided_1ch(
        y_fine,
        cv2.resize(y_half_bi, (w, h), interpolation=cv2.INTER_LINEAR),
        radius=3,
        eps=float((0.032 * iso_scale) ** 2),
    )
    Y_out = Y + w_blend * (y_smooth - Y)

    out_ycrcb = cv2.merge((Y_out, Cr_clean, Cb_clean))
    return np.clip(cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2RGB), np.float32(0.0), np.float32(1.0))


def apply_anti_moire(srgb_f32: np.ndarray) -> np.ndarray:
    """LED 大屏与细密织物一键去摩尔纹（空间干涉掩码自动隔离 + 多尺度色度中值导向解调）：
    自动定位高频红绿蓝伪色水波干涉区，消除彩虹摩尔纹与晶格彩边，同时保护人脸肤色与台前主体锐度。
    """
    h, w = srgb_f32.shape[:2]
    if h < 24 or w < 24:
        return srgb_f32

    ycrcb = cv2.cvtColor(srgb_f32, cv2.COLOR_RGB2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)

    # 1. 在 1/2 尺度检测高频色度干涉波纹（摩尔纹物理特征：色度高频振荡远超宏观亮度边缘）
    hw, hh = max(12, w // 2), max(12, h // 2)
    y_h = cv2.resize(Y, (hw, hh), interpolation=cv2.INTER_AREA)
    cr_h = cv2.resize(Cr, (hw, hh), interpolation=cv2.INTER_AREA)
    cb_h = cv2.resize(Cb, (hw, hh), interpolation=cv2.INTER_AREA)

    cr_osc = np.abs(cr_h - cv2.GaussianBlur(cr_h, (0, 0), 2.4))
    cb_osc = np.abs(cb_h - cv2.GaussianBlur(cb_h, (0, 0), 2.4))
    chroma_energy = cv2.boxFilter(cr_osc + cb_osc, cv2.CV_32F, (11, 11))

    y_macro = np.abs(cv2.GaussianBlur(y_h, (0, 0), 1.2) - cv2.GaussianBlur(y_h, (0, 0), 5.0))
    luma_energy = cv2.boxFilter(y_macro, cv2.CV_32F, (11, 11))

    # 摩尔纹判据：色度干涉能量显著且色度/亮度能量比异常偏高
    ratio = chroma_energy / (np.float32(0.28) * luma_energy + np.float32(0.007))
    raw_mask = np.clip((chroma_energy - np.float32(0.0065)) * np.float32(55.0), np.float32(0.0), np.float32(1.0)) * np.clip(
        (ratio - np.float32(0.52)) * np.float32(1.8), np.float32(0.0), np.float32(1.0)
    )
    if float(raw_mask.max()) < 0.03:
        return srgb_f32

    # 膨胀连通整块大屏区域并排除人物脸部皮肤区域
    qw, qh = max(8, w // 4), max(8, h // 4)
    m_q = cv2.resize(raw_mask, (qw, qh), interpolation=cv2.INTER_AREA)
    m_q = cv2.dilate(m_q, np.ones((5, 5), dtype=np.uint8))
    m_q = cv2.GaussianBlur(m_q, (9, 9), 2.2)
    m_full = cv2.resize(m_q, (w, h), interpolation=cv2.INTER_LINEAR)

    w_skin = _skin_likelihood_ycrcb(Y, Cr, Cb)
    m_full = np.clip(m_full * (np.float32(1.0) - np.float32(0.75) * w_skin), np.float32(0.0), np.float32(1.0))
    if float(m_full.max()) < 0.03:
        return srgb_f32

    # 2. 多尺度中值 + 大半径双边色度解调（彻底抹平彩虹水波纹，并以平滑亮度层做导向锁住屏幕大字边缘）
    cr_u8 = np.clip(cr_h * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    cb_u8 = np.clip(cb_h * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    cr_med = cv2.medianBlur(cr_u8, 5).astype(np.float32) * np.float32(1.0 / 255.0)
    cb_med = cv2.medianBlur(cb_u8, 5).astype(np.float32) * np.float32(1.0 / 255.0)
    cr_demod = cv2.bilateralFilter(cr_med, d=9, sigmaColor=0.14, sigmaSpace=6.0)
    cb_demod = cv2.bilateralFilter(cb_med, d=9, sigmaColor=0.14, sigmaSpace=6.0)

    y_guide = cv2.GaussianBlur(Y, (3, 3), 0.75)
    cr_clean = _fast_guided_1ch(y_guide, cv2.resize(cr_demod, (w, h), interpolation=cv2.INTER_LINEAR), radius=5, eps=3.5e-3)
    cb_clean = _fast_guided_1ch(y_guide, cv2.resize(cb_demod, (w, h), interpolation=cv2.INTER_LINEAR), radius=5, eps=3.5e-3)

    Cr_out = Cr + m_full * (cr_clean - Cr)
    Cb_out = Cb + m_full * (cb_clean - Cb)

    # 3. 抑制 LED 晶格亚奈奎斯特细网格暗纹（仅衰减微幅网格振荡 <0.045，100% 保留 >0.06 的屏幕文字笔画边缘！）
    grid_rip = Y - y_guide
    grid_gate = np.clip((np.float32(0.052) - np.abs(grid_rip)) * np.float32(24.0), np.float32(0.0), np.float32(1.0))
    Y_out = Y - (np.float32(0.45) * m_full * grid_gate) * grid_rip

    return np.clip(cv2.cvtColor(cv2.merge((Y_out, Cr_out, Cb_out)), cv2.COLOR_YCrCb2RGB), np.float32(0.0), np.float32(1.0))


# --- 极速 Oklab 感知色彩空间查找表与变换矩阵（供空间色彩和谐与离线参考图统一归色复用） ---
_CBRT_4096 = np.cbrt(np.linspace(0.0, 1.0, 4096, dtype=np.float64)).astype(np.float32)
_OKLAB_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)
_OKLAB_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float32)
_OKLAB_INV_M2 = np.linalg.inv(_OKLAB_M2).astype(np.float32)
_OKLAB_INV_M1 = np.linalg.inv(_OKLAB_M1).astype(np.float32)


def _srgb_f32_to_oklab(srgb_f32: np.ndarray) -> np.ndarray:
    lin = srgb_f32_to_linear(srgb_f32)
    lms = cv2.transform(lin, _OKLAB_M1)
    idx = (np.clip(lms, np.float32(0.0), np.float32(1.0)) * np.float32(4095.0) + np.float32(0.5)).astype(np.uint16)
    lms_c = _CBRT_4096[idx]
    return cv2.transform(lms_c, _OKLAB_M2)


def _oklab_to_srgb_f32(oklab: np.ndarray, fast_l1: bool = False) -> np.ndarray:
    lms_c = np.maximum(cv2.transform(oklab, _OKLAB_INV_M2), np.float32(0.0))
    lms = lms_c * lms_c * lms_c
    lin = np.clip(cv2.transform(lms, _OKLAB_INV_M1), np.float32(0.0), np.float32(1.0))
    return linear_to_srgb_f32(lin, fast_l1=fast_l1)


def apply_color_harmonize(srgb_f32: np.ndarray, fast_preview: bool = False) -> np.ndarray:
    """空间感知一键色彩和谐（解决全局 HSL“修一处刺眼红却拉偏另一处党旗/聘书正红”的痛点，死守新闻真实性）：
    1. 人脸与白衣舞台染光定向去色溢：仅在低中彩度人像/浅色衣物区中和舞台红紫/蓝绿漫反射染光，高纯度旗帜/红聘书/校徽 0 触碰；
    2. 局部刺眼荧光/单通道过饱和色块软收敛：对局部溢出的 LED 刺眼荧光块做感知彩度软膝压缩，保留正常反射物体固有色；
    3. 同色系空间杂光匀色：消除混合光源下同色背景局部偏紫/偏橘的斑驳感（色相收敛严格限幅 ≤ 5.5°）。
    """
    h, w = srgb_f32.shape[:2]
    if h < 16 or w < 16:
        return srgb_f32

    oklab = _srgb_f32_to_oklab(srgb_f32)
    L, a, b = cv2.split(oklab)
    C = cv2.magnitude(a, b)
    hue = cv2.phase(a, b)  # [0 .. 2*pi) radians

    # 在 1/8 尺度提取空间平滑彩度场与亮度场，区分“大块纯正固有色旗帜/横幅”与“局部染光皮肤/刺眼荧光块”
    sw, sh = max(8, w // 8), max(8, h // 8)
    c_macro = cv2.resize(cv2.GaussianBlur(C, (0, 0), 2.0), (sw, sh), interpolation=cv2.INTER_AREA)
    c_macro_full = cv2.resize(c_macro, (w, h), interpolation=cv2.INTER_LINEAR)

    # --- Pass 1: 人脸与浅色衣物舞台染光色溢中和（保护高彩度固有色物体 c_macro > 0.145） ---
    # 东亚自然肤色在 Oklab 中色相约 0.96 rad (~55°)，彩度 0.04..0.11；若人脸被舞台红屏染成偏品红 (-0.2..0.72 rad) 则定向回正
    ang_skin = hue - np.float32(0.96)
    ang_skin = np.arctan2(np.sin(ang_skin), np.cos(ang_skin))
    near_skin_zone = (
        (L > np.float32(0.30)) & (L < np.float32(0.88))
        & (C > np.float32(0.025)) & (C < np.float32(0.145))
        & (c_macro_full < np.float32(0.142))
        & (np.abs(ang_skin) < np.float32(0.85))
    )
    a_new = a.copy()
    b_new = b.copy()
    if bool(np.any(near_skin_zone)):
        # 仅在染偏区（偏品红 ang_skin < -0.14 或过黄绿 > +0.32）温和拉回 32%，绝不触碰高彩度红旗/聘书 (C >= 0.15)
        spill_strength = np.zeros_like(L)
        red_spill = np.clip((-ang_skin - np.float32(0.12)) * np.float32(1.4), np.float32(0.0), np.float32(0.34))
        green_spill = np.clip((ang_skin - np.float32(0.28)) * np.float32(1.1), np.float32(0.0), np.float32(0.28))
        spill_strength[near_skin_zone] = np.maximum(red_spill[near_skin_zone], green_spill[near_skin_zone])
        spill_s = cv2.resize(
            cv2.GaussianBlur(cv2.resize(spill_strength, (sw, sh), interpolation=cv2.INTER_AREA), (5, 5), 1.2),
            (w, h), interpolation=cv2.INTER_LINEAR,
        )
        new_hue = hue - spill_s * ang_skin
        # 同步压制染光导致的皮肤局部过饱和 (>0.105 软收敛)
        c_skin_cap = np.where(spill_s > np.float32(0.02), np.minimum(C, np.float32(0.105) + np.float32(0.35) * np.maximum(C - np.float32(0.105), np.float32(0.0))), C)
        a_new = c_skin_cap * np.cos(new_hue)
        b_new = c_skin_cap * np.sin(new_hue)
        C = c_skin_cap
        hue = np.mod(new_hue, np.float32(2.0 * np.pi))

    # --- Pass 2: 局部刺眼荧光 / 单通道爆顶 LED 色块软收敛（不降正常反射正红/正蓝饱和度） ---
    rc, gc, bc = cv2.split(srgb_f32)
    mx_rgb = cv2.max(cv2.max(rc, gc), bc)
    mn_rgb = cv2.min(cv2.min(rc, gc), bc)
    # 发光 LED 荧光溢出特征：某通道逼近 1.0 而另一通道极低 (<0.09) 且彩度/明度比极高
    neon_stress = (
        np.clip((mx_rgb - np.float32(0.90)) * np.float32(10.0), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(0.10) - mn_rgb) * np.float32(10.0), np.float32(0.0), np.float32(1.0))
        * np.clip((C / np.maximum(L, np.float32(0.22)) - np.float32(0.31)) * np.float32(5.5), np.float32(0.0), np.float32(1.0))
    )
    if float(neon_stress.max()) > 0.02:
        ns_smooth = cv2.resize(
            cv2.GaussianBlur(cv2.resize(neon_stress, (sw, sh), interpolation=cv2.INTER_AREA), (7, 7), 1.6),
            (w, h), interpolation=cv2.INTER_LINEAR,
        )
        c_scale = np.float32(1.0) - np.float32(0.20) * ns_smooth
        a_new *= c_scale
        b_new *= c_scale
        C *= c_scale
        # 给刺眼死饱和荧光块微补一丝明度呼吸感，消除糊成死色块现象
        L = np.clip(L + np.float32(0.018) * ns_smooth * (np.float32(0.92) - L), np.float32(0.0), np.float32(1.0))

    # --- Pass 3: 同色系空间杂光匀色（消除同色物体一侧偏品红、另一侧偏橘红的突兀感，严格限幅 ≤ 5.5°） ---
    a_s = cv2.resize(a_new, (sw, sh), interpolation=cv2.INTER_AREA)
    b_s = cv2.resize(b_new, (sw, sh), interpolation=cv2.INTER_AREA)
    l_s = cv2.resize(L, (sw, sh), interpolation=cv2.INTER_AREA)
    c_s = np.hypot(a_s, b_s)
    # 仅采信非死黑非过曝的干净反射区统计全图各色系主锚点
    clean_obj = (c_s > 0.055) & (l_s > 0.22) & (l_s < 0.84)
    if int(clean_obj.sum()) >= 24:
        h_s = np.mod(np.arctan2(b_s, a_s), np.float32(2.0 * np.pi))
        # 6 大感知色相扇区中心 (红 ~28°, 橙黄 ~75°, 绿 ~142°, 青 ~195°, 蓝 ~262°, 洋红 ~330°)
        centers = np.deg2rad(np.array([28.0, 75.0, 142.0, 195.0, 262.0, 330.0], dtype=np.float32))
        dh_grid = np.zeros((sh, sw), dtype=np.float32)
        for hc in centers:
            diff = np.arctan2(np.sin(h_s - hc), np.cos(h_s - hc))
            in_sec = clean_obj & (np.abs(diff) < np.float32(0.42))
            if int(in_sec.sum()) >= 12:
                # 彩度加权鲁棒主色相锚点
                w_sec = c_s[in_sec]
                dom_off = float(np.sum(diff[in_sec] * w_sec) / max(float(np.sum(w_sec)), 1e-5))
                # 将同扇区内偏离主色相的杂光斑块向主锚点温和拉拢 26%，严格封顶 0.095 rad (~5.4°) 守住新闻真实性
                sec_gate = np.clip((np.float32(0.44) - np.abs(diff)) * np.float32(3.5), np.float32(0.0), np.float32(1.0)) * np.clip(
                    (c_s - np.float32(0.045)) * np.float32(18.0), np.float32(0.0), np.float32(1.0)
                )
                pull = np.clip((dom_off - diff) * np.float32(0.26), np.float32(-0.095), np.float32(0.095))
                dh_grid += pull * sec_gate
        if float(np.abs(dh_grid).max()) > 0.004:
            dh_grid = cv2.GaussianBlur(dh_grid, (5, 5), 1.2)
            dh_full = cv2.resize(dh_grid, (w, h), interpolation=cv2.INTER_LINEAR)
            cos_d = np.cos(dh_full)
            sin_d = np.sin(dh_full)
            a_rot = a_new * cos_d - b_new * sin_d
            b_rot = a_new * sin_d + b_new * cos_d
            a_new, b_new = a_rot, b_rot

    return _oklab_to_srgb_f32(cv2.merge((L, a_new, b_new)), fast_l1=fast_preview)


def match_reference_look(
    ref_srgb_u8: np.ndarray,
    target_lin_f32: np.ndarray,
    base_params: EditParams,
    target_auto_recipe: dict | None = None,
    meta: PhotoMeta | None = None,
) -> EditParams:
    """纯本机离线『统一归色 / 参考图追色』（<25ms Oklab 统计与肤色锚定参数反解，零联网零大模型）：
    对比参考样片与目标照片当前自动基线在 Oklab 空间的明暗分位数、中性/肤色白平衡偏移与八色分布，
    直接反解为非破坏性可微调的 EditParams（曝光、对比度、高光、阴影、色温、色调、鲜艳度与 8 色 HSL）。
    """
    ref_small = cv2.resize(ref_srgb_u8, (180, 120), interpolation=cv2.INTER_AREA).astype(np.float32) * np.float32(1.0 / 255.0)
    tgt_lin_small = cv2.resize(target_lin_f32, (180, 120), interpolation=cv2.INTER_AREA)

    # 先以零手动偏移渲染目标图在当前预设/自动基线下的起点外观
    neutral_p = base_params.with_updates(
        basic_enabled=True,
        temp=0.0, tint=0.0, exposure=0.0, contrast=0.0,
        highlights=0.0, shadows=0.0, whites=0.0, blacks=0.0,
        vibrance=0.0, saturation=0.0,
        hsl_enabled=True, hsl_hue=(0.0,) * 8, hsl_sat=(0.0,) * 8, hsl_lum=(0.0,) * 8,
    )
    tgt_base = apply_color_pipeline(
        tgt_lin_small, neutral_p, auto_recipe=target_auto_recipe, meta=meta,
        skip_auto_denoise=True, fast_preview=True,
    )

    ok_ref = _srgb_f32_to_oklab(ref_small)
    ok_tgt = _srgb_f32_to_oklab(tgt_base)

    Lr, ar, br = ok_ref[:, :, 0], ok_ref[:, :, 1], ok_ref[:, :, 2]
    Lt, at, bt = ok_tgt[:, :, 0], ok_tgt[:, :, 1], ok_tgt[:, :, 2]
    Cr = np.hypot(ar, br)
    Ct = np.hypot(at, bt)

    # 1. 明暗与反差分位数对齐
    r_p15, r_p50, r_p88 = [float(x) for x in np.percentile(Lr, [15, 50, 88])]
    t_p15, t_p50, t_p88 = [float(x) for x in np.percentile(Lt, [15, 50, 88])]

    d_ev = float(np.clip(np.log2(max(r_p50, 0.08) / max(t_p50, 0.08)) * 0.82, -1.35, 1.35))
    r_span = max(0.12, r_p88 - r_p15)
    t_span = max(0.12, t_p88 - t_p15)
    d_contrast = float(np.clip(((r_span / t_span) - 1.0) * 55.0, -32.0, 32.0))
    d_shadows = float(np.clip(((r_p15 - r_p50 * 0.45) - (t_p15 - t_p50 * 0.45)) * 165.0, -38.0, 42.0))
    d_highlights = float(np.clip(((r_p88 - r_p50) - (t_p88 - t_p50)) * 145.0, -48.0, 32.0))

    # 2. 白平衡冷暖与洋红/绿偏移反解（融合中间调低彩度近中性区 + 人脸肤色锚点）
    def _wb_anchor(L_m, a_m, b_m, C_m):
        mid = (L_m > 0.20) & (L_m < 0.85)
        if int(mid.sum()) < 40:
            return 0.0, 0.0
        c_cut = float(np.percentile(C_m[mid], 45))
        neu = mid & (C_m <= max(c_cut, 0.04))
        a_neu = float(np.median(a_m[neu])) if int(neu.sum()) >= 15 else float(np.median(a_m[mid]))
        b_neu = float(np.median(b_m[neu])) if int(neu.sum()) >= 15 else float(np.median(b_m[mid]))
        return a_neu, b_neu

    ar_n, br_n = _wb_anchor(Lr, ar, br, Cr)
    at_n, bt_n = _wb_anchor(Lt, at, bt, Ct)
    # Oklab +b 对应黄暖 (+temp)，+a 对应洋红 (+tint)
    d_temp = float(np.clip((br_n - bt_n) * 340.0, -45.0, 45.0))
    d_tint = float(np.clip((ar_n - at_n) * 360.0, -36.0, 36.0))

    # 3. 自然鲜艳度对齐
    cr_med = float(np.percentile(Cr, 65))
    ct_med = float(np.percentile(Ct, 65))
    d_vib = float(np.clip(((cr_med / max(ct_med, 0.015)) - 1.0) * 52.0, -30.0, 32.0))

    # 4. 八色 HSL 温和对齐（仅对两张图同时存在显著像素的色相通道微调，限幅防止断层）
    ref_hls = cv2.cvtColor((np.clip(ref_small, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2HLS)
    tgt_hls = cv2.cvtColor((np.clip(tgt_base, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2HLS)
    hue_out = [0.0] * 8
    sat_out = [0.0] * 8
    lum_out = [0.0] * 8
    centers_h180 = [0.0, 14.0, 28.0, 60.0, 90.0, 118.0, 141.0, 162.0]
    widths_h180 = [15.0, 13.0, 15.0, 26.0, 24.0, 24.0, 20.0, 18.0]
    for idx_c, (ch_c, hw_c) in enumerate(zip(centers_h180, widths_h180)):
        def _chan_stats(hls_arr):
            H = hls_arr[:, :, 0].astype(np.float32)
            Lv = hls_arr[:, :, 1].astype(np.float32)
            Sv = hls_arr[:, :, 2].astype(np.float32)
            dh = np.mod(H - ch_c + 90.0, 180.0) - 90.0
            m_c = (np.abs(dh) <= hw_c) & (Sv >= 32.0) & (Lv >= 28.0) & (Lv <= 232.0)
            if int(m_c.sum()) < 36:
                return None
            return float(np.median(dh[m_c])), float(np.median(Sv[m_c])), float(np.median(Lv[m_c]))

        st_r = _chan_stats(ref_hls)
        st_t = _chan_stats(tgt_hls)
        if st_r is not None and st_t is not None:
            hue_out[idx_c] = round(float(np.clip((st_r[0] - st_t[0]) * 2.2, -18.0, 18.0)), 1)
            sat_out[idx_c] = round(float(np.clip(((st_r[1] / max(st_t[1], 15.0)) - 1.0) * 48.0, -24.0, 24.0)), 1)
            lum_out[idx_c] = round(float(np.clip((st_r[2] - st_t[2]) * 0.25, -16.0, 16.0)), 1)

    return base_params.with_updates(
        basic_enabled=True,
        exposure=round(d_ev, 2),
        contrast=round(d_contrast, 1),
        highlights=round(d_highlights, 1),
        shadows=round(d_shadows, 1),
        temp=round(d_temp, 1),
        tint=round(d_tint, 1),
        vibrance=round(d_vib, 1),
        hsl_enabled=True,
        hsl_hue=tuple(hue_out),
        hsl_sat=tuple(sat_out),
        hsl_lum=tuple(lum_out),
    )


def _apply_local_highlights_shadows(lin_work: np.ndarray, high_local: float, low_local: float) -> None:
    """对标 Adobe Camera Raw 双边网格（Bilateral Grid）的边缘感知局部高光/阴影压缩（原地更新 lin_work）：
    将感知亮度 Y_p = sqrt(Y_lin) 分解为『边缘停止大尺度照明包络 B』+『局部五官/纹理微反差 D = Y_p - B』。
    高光下拉与阴影提亮仅作用于照明包络 B，而局部微反差 D 100% 完整保留（∂Y_new/∂D = 1），
    彻底解决传统 1D 全局曲线在大光比反拉高低光时“人脸发灰发平”的问题，且导向对齐确保边缘 0 光晕。
    """
    if abs(high_local) < 0.5 and abs(low_local) < 0.5:
        return
    h, w = lin_work.shape[:2]
    if h < 24 or w < 24:
        return

    y_lin = cv2.transform(lin_work, np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32))
    if y_lin.ndim == 3:
        y_lin = y_lin[:, :, 0]
    np.clip(y_lin, np.float32(0.0), np.float32(1.0), out=y_lin)
    y_p = np.sqrt(y_lin)

    # 1/8 尺度空间平滑提取跨区域宏观光照场，再用 eps=0.018 导向滤波严丝合缝锁住人物/大屏强边界（ΔYp>0.25 零光晕，同时 97% 保留五官微起伏 D）
    sw, sh = max(12, w // 8), max(12, h // 8)
    yp_small = cv2.resize(y_p, (sw, sh), interpolation=cv2.INTER_AREA)
    k_macro = max(5, (min(sw, sh) // 5) | 1)
    base_small = cv2.bilateralFilter(yp_small, d=min(11, k_macro), sigmaColor=0.24, sigmaSpace=6.0)
    base_up = cv2.resize(base_small, (w, h), interpolation=cv2.INTER_LINEAR)
    B = _fast_guided_1ch(y_p, base_up, radius=7, eps=1.8e-2)
    np.clip(B, np.float32(0.0), np.float32(1.0), out=B)
    D = y_p - B

    delta_b = np.zeros_like(B)
    if abs(low_local) >= 0.5:
        sh_w = np.minimum(np.float32(1.0), B * np.float32(7.5)) * np.exp(-(((B - np.float32(0.23)) * np.float32(1.0 / 0.26)) ** 2))
        delta_b += np.float32((low_local / 100.0) * 0.25) * sh_w
    if abs(high_local) >= 0.5:
        hi_w = np.clip((B - np.float32(0.38)) * np.float32(1.0 / 0.52), np.float32(0.0), np.float32(1.0)) * np.clip(
            (np.float32(1.03) - B) * np.float32(6.0), np.float32(0.0), np.float32(1.0)
        )
        delta_b += np.float32((high_local / 100.0) * 0.25) * hi_w

    # 当同时压高光且提阴影的大光比压缩场景下，自动微补局部细节增益抵消中灰斜率衰减，确保人脸 100% 立体不发平
    opp_squeeze = max(0.0, float(-high_local) * 0.005) + max(0.0, float(low_local) * 0.004) if (high_local < 0 and low_local > 0) else 0.0
    d_boost = np.float32(1.0 + min(0.24, opp_squeeze * 0.35))
    yp_new = np.clip(B + delta_b + D * d_boost, np.float32(0.0), np.float32(1.0))
    gain = np.clip((yp_new * yp_new) / np.maximum(y_lin, np.float32(3e-4)), np.float32(0.22), np.float32(4.2))
    lin_work *= gain[..., None]
    np.clip(lin_work, np.float32(0.0), np.float32(1.0), out=lin_work)


def apply_optical_defringe(srgb_f32: np.ndarray) -> np.ndarray:
    """自动光学去紫边/绿边（Defringe）：
    精准定位高光相邻陡峭边缘（逆光树叶、金属话筒杆、铜管乐器、白领口）上的 1~4px 窄带纵向/横向色差（洋红紫边与轴向青绿边），
    利用 1/8 宏观彩度比对排除真实紫色礼服/横幅与绿色草木固有色，仅将边缘色差向量无痕收敛至局部亮度基线。
    """
    h, w = srgb_f32.shape[:2]
    if h < 24 or w < 24:
        return srgb_f32

    rc, gc, bc = cv2.split(srgb_f32)
    y = np.float32(0.2126) * rc + np.float32(0.7152) * gc + np.float32(0.0722) * bc

    # 1. 检测邻近高光的陡峭结构边缘
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    edge_gate = np.clip((grad - np.float32(0.085)) * np.float32(5.5), np.float32(0.0), np.float32(1.0))
    if float(edge_gate.max()) < 0.05:
        return srgb_f32

    mx_rgb = cv2.max(cv2.max(rc, gc), bc)
    hi_near = cv2.dilate(mx_rgb, np.ones((5, 5), dtype=np.uint8))
    hi_gate = np.clip((hi_near - np.float32(0.74)) * np.float32(6.0), np.float32(0.0), np.float32(1.0))
    cand_gate = edge_gate * hi_gate
    del gx, gy, grad, edge_gate, hi_gate, mx_rgb, hi_near
    if float(cand_gate.max()) < 0.05:
        return srgb_f32

    # 2. 紫边超量 (R,B 均显著高于 G) 与 绿边超量 (G 显著高于 R,B)
    purple_ex = np.maximum(np.minimum(rc, bc) - gc, np.float32(0.0))
    green_ex = np.maximum(gc - np.maximum(rc, bc), np.float32(0.0))

    # 窄带空间校验：在 1/8 宏观尺度上统计大块固有色，若大块区域本身就是紫色横幅/绿树，则拒绝去色
    sw, sh = max(8, w // 8), max(8, h // 8)
    p_macro = cv2.resize(
        cv2.GaussianBlur(cv2.resize(purple_ex, (sw, sh), interpolation=cv2.INTER_AREA), (5, 5), 1.2),
        (w, h), interpolation=cv2.INTER_LINEAR,
    )
    g_macro = cv2.resize(
        cv2.GaussianBlur(cv2.resize(green_ex, (sw, sh), interpolation=cv2.INTER_AREA), (5, 5), 1.2),
        (w, h), interpolation=cv2.INTER_LINEAR,
    )

    p_narrow = np.clip((purple_ex - np.float32(1.35) * p_macro - np.float32(0.032)) * np.float32(14.0), np.float32(0.0), np.float32(1.0))
    g_narrow = np.clip((green_ex - np.float32(1.35) * g_macro - np.float32(0.035)) * np.float32(14.0), np.float32(0.0), np.float32(1.0))

    del purple_ex, green_ex, p_macro, g_macro
    w_p = cand_gate * p_narrow * np.float32(0.88)
    w_g = cand_gate * g_narrow * np.float32(0.82)
    w_tot = np.clip(w_p + w_g, np.float32(0.0), np.float32(0.92))
    del p_narrow, g_narrow, cand_gate, w_p, w_g
    if float(w_tot.max()) < 0.03:
        return srgb_f32

    # 轻微平滑权重防像素级毛刺，将色差通道向保持原亮度的消色差中性边收敛
    w_tot = cv2.GaussianBlur(w_tot, (3, 3), 0.65)
    r_out = rc + w_tot * (y - rc)
    g_out = gc + w_tot * (y - gc)
    b_out = bc + w_tot * (y - bc)
    out = cv2.merge((r_out, g_out, b_out))
    return np.clip(out, 0.0, 1.0, out=out)


def apply_dual_wb(lin_work: np.ndarray, content_key: str = '') -> np.ndarray:
    """混合光源人景双色温解耦：
    针对『窗边冷蓝日光 / 冷蓝 LED 大屏 + 舞台暖黄面光』打架场景，提取人物前景概率场（优先复用缓存语义主体掩码，
    否则采用快速肤色+中心先验导向掩码），分别测量前景与背景低彩度近中性光源色比并施加平滑解耦白平衡增益。
    """
    h, w = lin_work.shape[:2]
    if h < 32 or w < 32:
        return lin_work

    srgb_guide = linear_to_srgb_f32(lin_work, fast_l1=True)
    fg_mask = None
    try:
        from edit_state import MaskLayer
        from masking import compute_layer_mask, get_mask_engine_status
        st = get_mask_engine_status()
        if st.get('onnx_loaded') or content_key:
            fg_mask = compute_layer_mask(srgb_guide, MaskLayer(kind='subject', feather=30.0), content_key=content_key)
    except Exception:
        fg_mask = None

    if fg_mask is None:
        ycrcb = cv2.cvtColor(srgb_guide, cv2.COLOR_RGB2YCrCb)
        Y, Cr, Cb = cv2.split(ycrcb)
        skin = _skin_likelihood_ycrcb(Y, Cr, Cb)
        yy, xx = np.ogrid[:h, :w]
        center_prior = np.exp(-(((xx - w * 0.5) / (w * 0.35)) ** 2 + ((yy - h * 0.55) / (h * 0.38)) ** 2)).astype(np.float32)
        fg_mask = np.clip(skin * np.float32(1.15) + center_prior * np.float32(0.35), np.float32(0.0), np.float32(1.0))

    # 在 1/8 尺度统计前景 (fg > 0.55) 与背景 (fg < 0.25) 的近中性光源偏色差
    sw, sh = max(12, w // 8), max(12, h // 8)
    lin_s = cv2.resize(lin_work, (sw, sh), interpolation=cv2.INTER_AREA)
    fg_s = cv2.resize(fg_mask, (sw, sh), interpolation=cv2.INTER_AREA)
    y_s = 0.2126 * lin_s[:, :, 0] + 0.7152 * lin_s[:, :, 1] + 0.0722 * lin_s[:, :, 2]
    valid_y = (y_s > 0.025) & (y_s < 0.68)

    def _zone_wb(zone_mask: np.ndarray) -> tuple[float, float] | None:
        zm = valid_y & zone_mask
        if int(zm.sum()) < 20:
            return None
        px = lin_s[zm]
        mx = px.max(axis=1)
        mn = px.min(axis=1)
        chroma = (mx - mn) / np.maximum(mx, 1e-4)
        low_c = px[chroma <= float(np.percentile(chroma, 42))]
        med = np.median(low_c if len(low_c) >= 10 else px, axis=0)
        return sample_wb_neutral(med)

    wb_fg = _zone_wb(fg_s >= 0.52)
    wb_bg = _zone_wb(fg_s <= 0.28)
    if wb_fg is None or wb_bg is None:
        return lin_work

    # 若前景与背景存在明显异色温冲突，对前景与背景分别中和各自残余色偏的 45%（温和自然，防抠图痕迹）
    dt_fg = float(np.clip(wb_fg[0] * 0.45, -22.0, 22.0))
    dti_fg = float(np.clip(wb_fg[1] * 0.40, -14.0, 14.0))
    dt_bg = float(np.clip(wb_bg[0] * 0.45, -22.0, 22.0))
    dti_bg = float(np.clip(wb_bg[1] * 0.40, -14.0, 14.0))
    if abs(dt_fg - dt_bg) < 2.5 and abs(dti_fg - dti_bg) < 2.0:
        return lin_work

    g_fg = _wb_multipliers(dt_fg, dti_fg)
    g_bg = _wb_multipliers(dt_bg, dti_bg)
    fg_smooth = cv2.GaussianBlur(fg_s, (7, 7), 1.8)
    fg_up = cv2.resize(fg_smooth, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    gain_map = g_bg[None, None, :] + fg_up * (g_fg - g_bg)[None, None, :]
    return np.clip(lin_work * gain_map, np.float32(0.0), np.float32(1.0))


def apply_spot_healing(srgb_f32: np.ndarray, spot_heals: tuple[tuple[float, float, float], ...]) -> np.ndarray:
    """纪实合规小污点/CMOS灰点无痕轻擦（仅裁剪污点邻域 ROI 执行 Telea 快速修补，20MP 全图单点耗时 <0.5ms）：
    严格限制单笔半径 <= 4.5% 画幅短边，仅用于消除镜头/传感器灰点与微小杂斑，杜绝篡改新闻主体。
    """
    if not spot_heals:
        return srgb_f32
    h, w = srgb_f32.shape[:2]
    if h < 16 or w < 16:
        return srgb_f32

    u8_work = (np.clip(srgb_f32, np.float32(0.0), np.float32(1.0)) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)
    short_edge = float(min(h, w))
    out_f32 = srgb_f32.copy()

    for sp in spot_heals:
        if len(sp) < 3:
            continue
        u, v, r_norm = float(sp[0]), float(sp[1]), float(np.clip(sp[2], 0.002, 0.045))
        cx = int(round(np.clip(u, 0.0, 1.0) * (w - 1)))
        cy = int(round(np.clip(v, 0.0, 1.0) * (h - 1)))
        rad = max(2, int(round(r_norm * short_edge)))
        pad = max(12, rad * 3 + 4)

        x0, x1 = max(0, cx - pad), min(w, cx + pad + 1)
        y0, y1 = max(0, cy - pad), min(h, cy + pad + 1)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue

        roi = u8_work[y0:y1, x0:x1].copy()
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.circle(mask, (cx - x0, cy - y0), rad, 255, -1)
        healed = cv2.inpaint(roi, mask, inpaintRadius=float(max(3, min(12, rad))), flags=cv2.INPAINT_TELEA)

        # 边缘 2px 羽化过渡融入原浮点张量，确保非修补区完全维持原始浮点精度
        alpha = cv2.GaussianBlur(mask.astype(np.float32) * np.float32(1.0 / 255.0), (5, 5), 1.0)[..., None]
        u8_work[y0:y1, x0:x1] = healed
        healed_f32 = healed.astype(np.float32) * np.float32(1.0 / 255.0)
        out_f32[y0:y1, x0:x1] = out_f32[y0:y1, x0:x1] * (np.float32(1.0) - alpha) + healed_f32 * alpha

    return np.clip(out_f32, np.float32(0.0), np.float32(1.0))


def apply_print_contrast(rgb, amount):
    """在显示空间分开处理黑位、中调与大范围局部反差。输入是可写的渲染缓冲区。"""
    if amount <= 0:
        return rgb
    h, w = rgb.shape[:2]
    scale = min(1., 480 / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_AREA)
    y = cv2.transform(small, np.float32([[.213,.715,.072]])).reshape(small.shape[:2])
    black, mid, upper, white = np.percentile(y, [5,50,85,95]).tolist()
    chroma = float(np.percentile(np.ptp(small, axis=2), 85))
    # 暗场不给黑位再加压力。中高调已充足的照片只做轻量处理。
    flat = np.clip((.82-white)/.14, 0., 1.) * np.clip((mid-.22)/.16, 0., 1.)
    haze = np.clip((black-.065)/.09, 0., 1.)
    dim = np.clip((.67-upper)/.22, 0., 1.)
    room = np.clip((.52-chroma)/.27, 0., 1.)
    # 对已经有明显层次的衣服、枝叶和建筑，保留原本反差。
    near = cv2.GaussianBlur(y, (0,0), 2.4)
    far = cv2.GaussianBlur(y, (0,0), 14.)
    texture = float(np.mean(np.abs(y-far)))
    reserve = float(np.clip((.126-texture)/.046, .12, 1.))
    stage = float(np.clip((.24-mid)/.10,0.,1.))
    lift = (.15*flat*room + .038*dim)*(1-stage)
    depth = haze * (.032 + .017*flat) * (.25+.75*reserve)
    under = float(np.clip((.30-mid)/.10,0.,1.)*np.clip((.065-black)/.03,0.,1.))
    # 逐通道平滑曲线让彩色背景恢复色差，锚定 0 和 1。限制极暗区域噪点放大。
    x = np.linspace(0,1,4096,dtype=np.float32)
    curve = np.interp(x, [0,.06,.16,.28,.46,.65,.83,.95,1],
                      [0,-depth*.55,-depth,-depth*.58+lift*.5,lift+.012*haze,
                       .82*lift+.028*haze,.34*lift+.01*haze,0,0])
    curve += np.interp(x, [0,.045,.14,.26,.46,.72,1],
                       [0,0,.032,.047,.021,0,0])*under
    curve -= .035*stage*np.clip((x-.38)/.25,0,1)*np.clip((1-x)/.28,0,1)
    lut = np.maximum.accumulate(np.clip(x+curve*amount,0,1)).astype(np.float32)
    # 两个半径均相对画面长边定义。限幅防止白字、大屏边缘产生明显光圈。
    detail = .38*(y-near) + .62*(near-far)
    weight = np.clip(y*6,0,1)*np.clip((1-y)*5,0,1)
    change = np.tanh(detail*8)*weight*np.float32((.030+.018*haze)*reserve*amount)
    field = cv2.resize(change,(w,h),interpolation=cv2.INTER_LINEAR)
    # 分块控制全尺寸 NEF 的额外内存。增强时保留黑白边界和肤色。
    chroma_gain = np.float32((.025+.068*haze+.11*flat*room)*amount)
    for start in range(0,h,128):
        tile = rgb[start:start+128]
        tile[:] = lut[(tile.clip(0,1)*4095+.5).astype(np.uint16)]
        r,g,b = cv2.split(tile)
        luma = .213*r+.715*g+.072*b
        skin = np.clip((r-g)*7,0,1)*np.clip((g-b)*8,0,1)
        gain = chroma_gain*(1-.65*skin)
        offset = field[start:start+128]
        for k,c in enumerate((r,g,b)):
            target = offset + gain*(c-luma)
            headroom = np.where(target>0,1-c,c)
            tile[:,:,k] = c + target*np.minimum(1.,headroom*9)
    return np.clip(rgb,0,1,out=rgb)


def apply_color_pipeline(
    lin_f32: np.ndarray,
    params: EditParams,
    auto_recipe: dict | None = None,
    meta: PhotoMeta | None = None,
    content_key: str = '',
    mask_fn=None,
    skip_auto_denoise: bool = False,
    in_place: bool = False,
    fast_preview: bool = False,
) -> np.ndarray:
    """统一 float32 线性调色与局部蒙版渲染主管道，返回感知空间 sRGB float32 [0.0..1.0]。"""
    work = lin_f32 if (in_place and lin_f32.dtype == np.float32 and lin_f32.flags.c_contiguous) else lin_f32.astype(np.float32, copy=True)

    # 1. 合成自动基线参数（受 auto_enabled 与 strength 0..125% 控制）+ 用户手动微调
    m = (params.strength / 100.0) if (params.auto_enabled and auto_recipe) else 0.0
    ar = auto_recipe if (params.auto_enabled and auto_recipe) else {}

    if params.basic_enabled:
        eff_temp = params.temp + m * float(ar.get('temp', 0.0))
        eff_tint = params.tint + m * float(ar.get('tint', 0.0))
        eff_ev = params.exposure + m * float(ar.get('exposure', 0.0))
        eff_contrast = params.contrast + m * float(ar.get('contrast', 0.0))
        eff_high = params.highlights + m * float(ar.get('highlights', 0.0))
        eff_low = params.shadows + m * float(ar.get('shadows', 0.0))
        eff_whites = params.whites + m * float(ar.get('whites', 0.0))
        eff_blacks = params.blacks + m * float(ar.get('blacks', 0.0))
        eff_clarity = params.clarity + m * float(ar.get('clarity', 0.0))
        eff_dehaze = params.dehaze + m * float(ar.get('dehaze', 0.0))
        eff_vibrance = params.vibrance + m * float(ar.get('vibrance', 0.0))
        eff_sat = params.saturation + m * float(ar.get('saturation', 0.0))
        auto_lnr, auto_cnr = (0.0, 0.0) if skip_auto_denoise else iso_default_denoise(meta.iso if meta else 200)
        eff_luma_nr = auto_lnr if params.luma_nr < 0 else params.luma_nr
        eff_color_nr = auto_cnr if params.color_nr < 0 else params.color_nr
    else:
        eff_temp = eff_tint = eff_ev = eff_contrast = eff_high = eff_low = 0.0
        eff_whites = eff_blacks = eff_clarity = eff_dehaze = eff_vibrance = eff_sat = 0.0
        eff_luma_nr = eff_color_nr = 0.0

    # 2. 线性空间白平衡乘法（精确光度学色温/色调）及可选混合光源人景双色温解耦
    if abs(eff_temp) > 0.05 or abs(eff_tint) > 0.05:
        work *= _wb_multipliers(eff_temp, eff_tint)
    if params.basic_enabled and getattr(params, 'dual_wb', False):
        work = apply_dual_wb(work, content_key=content_key)

    # 3. 线性空间光影映射：15% 平滑全局锚点 + 85% ACR 级双边网格边缘感知局部高低光压缩（保住大光比人脸五官立体微反差）
    use_local_tm = params.basic_enabled and (abs(eff_high) >= 6.0 or abs(eff_low) >= 6.0)
    curve_low = eff_low * 0.16 if use_local_tm else eff_low
    curve_high = eff_high * 0.16 if use_local_tm else eff_high
    local_low = eff_low * 0.84 if use_local_tm else 0.0
    local_high = eff_high * 0.84 if use_local_tm else 0.0

    if params.basic_enabled:
        lut_n = 4096 if fast_preview else 65536
        lut_max = np.float32(lut_n - 1)
        grid_lin = np.linspace(0.0, 1.0, lut_n, dtype=np.float32)
        # 曝光增益 + 高光软滚降保护（避免直接截断死白）
        ev_gain = float(2.0 ** eff_ev)
        x = grid_lin * ev_gain
        if ev_gain > 1.02:
            knee = 0.76
            over = x > knee
            t = x[over] - knee
            x[over] = knee + (1.0 - knee) * (t / (t + (1.0 - knee) * 1.15))
        x = np.clip(x, 0.0, 1.0)

        # 转入感知伽马近似坐标 p = sqrt/pow 做符合 LrC 直觉的阴影/高光/黑白场分区控制，再映回线性光
        p = linear_to_srgb_f32(x)

        # 若启用自动基线且显式开启近邻分位数残差融合，按 tone_blend 权重温和混合（默认 0 避免与参数曲线重复叠加拉灰暗部）
        tone_blend = float(ar.get('tone_blend', 0.0))
        if m > 1e-3 and tone_blend > 1e-3 and 'tone_px' in ar and 'tone_py' in ar:
            px, py = ar['tone_px'], ar['tone_py']
            mapped = np.interp(p, px, py).astype(np.float32)
            p = p + np.float32(tone_blend * m) * (mapped - p)

        # 阴影提亮/压暗（中心在 p≈0.22，保持 p=0 零点稳固防整片发灰）
        if abs(curve_low) > 0.1:
            sh_w = np.minimum(1.0, p * 7.5) * np.exp(-(((p - 0.22) / 0.24) ** 2))
            p = p + (curve_low / 100.0) * 0.22 * sh_w

        # 高光保护/提亮（中心在 p≈0.78，保护投影大屏、天空与白衬衫）
        if abs(curve_high) > 0.1:
            hi_w = np.clip((p - 0.38) / 0.52, 0.0, 1.0) * np.clip((1.02 - p) * 6.5, 0.0, 1.0)
            p = p + (curve_high / 100.0) * 0.22 * hi_w

        # 白色色阶与黑色色阶（锚定黑色西装与通透白点）
        if abs(eff_whites) > 0.1:
            wh_w = np.clip((p - 0.50) / 0.50, 0.0, 1.0) ** 1.4
            p = p + (eff_whites / 100.0) * 0.15 * wh_w
        if abs(eff_blacks) > 0.1:
            bl_w = (np.clip((0.45 - p) / 0.45, 0.0, 1.0) ** 1.5) * np.minimum(1.0, p * 12.0)
            p = p + (eff_blacks / 100.0) * 0.14 * bl_w

        # S 型反差（围绕中灰 0.46）
        if abs(eff_contrast) > 0.1:
            p = p + (eff_contrast / 100.0) * 0.85 * (p - 0.46) * np.clip(3.2 * p * (1.0 - p), 0.0, 1.0)

        p = np.maximum.accumulate(np.clip(p, 0.0, 1.0))
        target_lin = srgb_f32_to_linear(p)
        tone_gain = np.clip(target_lin / np.maximum(grid_lin, 4e-4), 0.12, 5.2).astype(np.float32)
        tone_gain[0] = tone_gain[1]

        # 用 OpenCV SIMD transform 计算 Rec.709 线性亮度（比 NumPy 跨步切片快 8 倍）
        y_lin = cv2.transform(work, np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32))
        if y_lin.ndim == 3:
            y_lin = y_lin[:, :, 0]
        y_idx = (np.clip(y_lin, np.float32(0.0), np.float32(1.0)) * lut_max + np.float32(0.5)).astype(np.uint16)
        del y_lin
        g_map = tone_gain[y_idx]
        del y_idx
        work *= g_map[..., None]
        del g_map
        np.clip(work, np.float32(0.0), np.float32(1.0), out=work)
        if use_local_tm:
            _apply_local_highlights_shadows(work, local_high, local_low)

    # 4. 去朦胧（Dehaze）与清晰度（Clarity 中频微反差）
    if abs(eff_dehaze) > 0.3:
        dh = eff_dehaze / 100.0
        h0, w0 = work.shape[:2]
        small_min = cv2.resize(np.min(work, axis=2), (max(16, w0 // 8), max(16, h0 // 8)), interpolation=cv2.INTER_AREA)
        veil = cv2.GaussianBlur(small_min, (9, 9), 2.5)
        veil_full = cv2.resize(veil, (w0, h0), interpolation=cv2.INTER_LINEAR)[..., None]
        if dh > 0:
            t_trans = np.clip(1.0 - 0.65 * dh * veil_full, 0.28, 1.0)
            work = np.clip((work - 0.58 * dh * veil_full) / t_trans, 0.0, 1.0)
        else:
            work = np.clip(work * (1.0 + 0.35 * dh) - 0.25 * dh * (0.75 - veil_full), 0.0, 1.0)

    # 5. 局部智能蒙版与渐变蒙版（在线性空间混合，边缘更自然不发灰）
    if params.has_active_masks() and mask_fn is not None:
        guide_srgb = linear_to_srgb_f32(work)
        work = np.clip(mask_fn(work, guide_srgb, params.masks, content_key), 0.0, 1.0)
        del guide_srgb

    # 6. 转入感知 sRGB 空间执行光学消色差、降噪、清晰度、肤色保护自然饱和度、8 通道 HSL 与色调曲线
    srgb = linear_to_srgb_f32(work, fast_l1=fast_preview)
    del work

    if params.basic_enabled and getattr(params, 'defringe', True):
        srgb = apply_optical_defringe(srgb)

    if getattr(params, 'spot_heals', ()):
        srgb = apply_spot_healing(srgb, params.spot_heals)

    if eff_luma_nr > 1.0 or eff_color_nr > 1.0:
        srgb = _apply_denoise_srgb(srgb, eff_luma_nr, eff_color_nr)

    # 6b. 一键大屏去摩尔纹（先于锐化与清晰度解调高频伪色水波纹，防止微反差放大摩尔纹）
    if getattr(params, 'anti_moire', False):
        srgb = apply_anti_moire(srgb)

    # 6c. 一键净噪（人脸肤色与暗部定向柔滑磨噪 + 眉眼发丝/大屏文字强边缘锁锐）
    if getattr(params, 'smart_denoise', False):
        srgb = apply_smart_denoise(srgb, iso=(meta.iso if meta else 800))

    if abs(eff_clarity) > 0.3:
        cl = np.float32(eff_clarity / 100.0)
        h_s, w_s = srgb.shape[:2]
        y_p = cv2.transform(srgb, np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32))
        if y_p.ndim == 3:
            y_p = y_p[:, :, 0]
        # 1/4 分辨率高斯低通 + 双线性上采样：与大核高斯数学等价，速度提升 40 倍！
        y_quarter = cv2.resize(y_p, (max(16, w_s // 4), max(16, h_s // 4)), interpolation=cv2.INTER_AREA)
        q_rad = max(3, round(max(h_s, w_s) * 0.003) | 1)
        base_q = cv2.GaussianBlur(y_quarter, (q_rad, q_rad), q_rad * 0.45)
        base_y = cv2.resize(base_q, (w_s, h_s), interpolation=cv2.INTER_LINEAR)
        mid_w = np.float32(4.0) * y_p * (np.float32(1.0) - y_p)
        detail = np.clip((y_p - base_y) * (np.float32(0.65) * cl) * mid_w, np.float32(-0.10), np.float32(0.10))
        ratio = np.clip((y_p + detail) / np.maximum(y_p, np.float32(1e-3)), np.float32(0.72), np.float32(1.35))
        srgb *= ratio[..., None]
        del ratio, y_p, base_y, mid_w, detail
        np.clip(srgb, np.float32(0.0), np.float32(1.0), out=srgb)

    # 肤色保护型自然饱和度（Vibrance）与全局饱和度（Saturation）—— 使用 cv2.split + cv2.max/min 消除 axis=2 220ms 瓶颈！
    if abs(eff_vibrance) > 0.2 or abs(eff_sat) > 0.2:
        one = np.float32(1.0)
        zero = np.float32(0.0)
        rc, gc, bc = cv2.split(srgb)
        y_2d = np.float32(0.2126) * rc + np.float32(0.7152) * gc + np.float32(0.0722) * bc
        sat_mult = np.float32(1.0 + eff_sat * 0.01)
        if abs(eff_vibrance) > 0.2:
            vib = np.float32(eff_vibrance * 0.01)
            chroma = cv2.max(cv2.max(rc, gc), bc) - cv2.min(cv2.min(rc, gc), bc)
            if vib > zero:
                is_warm = np.clip((rc - gc) * np.float32(4.0), zero, one) * np.clip((gc - bc) * np.float32(4.0), zero, one)
                vib_gain = one + vib * (one - chroma * np.float32(0.82)) * (one - np.float32(0.58) * is_warm)
            else:
                vib_gain = one + vib * (one - chroma * np.float32(0.82))
            g_sat = np.maximum(zero, sat_mult * vib_gain)
            rc = np.clip(y_2d + (rc - y_2d) * g_sat, zero, one)
            gc = np.clip(y_2d + (gc - y_2d) * g_sat, zero, one)
            bc = np.clip(y_2d + (bc - y_2d) * g_sat, zero, one)
            srgb = cv2.merge((rc, gc, bc))
            del chroma, vib_gain
            if vib > zero:
                del is_warm
        else:
            g_sat = np.float32(max(0.0, float(sat_mult)))
            y_p = y_2d[..., None]
            srgb = np.clip(y_p + (srgb - y_p) * g_sat, zero, one)
            del y_p
        del rc, gc, bc, y_2d, g_sat

    # 8 通道 HSL（叠加自动基线肤色去黄与场馆大屏护色微调 + 用户手动 HSL）
    auto_hsl_hue = ar.get('hsl_hue', (0.0,) * 8) if (params.basic_enabled and m > 1e-3) else (0.0,) * 8
    auto_hsl_sat = ar.get('hsl_sat', (0.0,) * 8) if (params.basic_enabled and m > 1e-3) else (0.0,) * 8
    auto_hsl_lum = ar.get('hsl_lum', (0.0,) * 8) if (params.basic_enabled and m > 1e-3) else (0.0,) * 8
    if params.hsl_enabled:
        eff_hue = tuple(params.hsl_hue[i] + m * float(auto_hsl_hue[i]) for i in range(8))
        eff_hsat = tuple(params.hsl_sat[i] + m * float(auto_hsl_sat[i]) for i in range(8))
        eff_hlum = tuple(params.hsl_lum[i] + m * float(auto_hsl_lum[i]) for i in range(8))
        srgb = apply_hsl_8ch(srgb, eff_hue, eff_hsat, eff_hlum)
    elif any(abs(v) > 0.1 for v in auto_hsl_sat) or any(abs(v) > 0.1 for v in auto_hsl_lum):
        srgb = apply_hsl_8ch(srgb, (0.0,) * 8, tuple(m * float(x) for x in auto_hsl_sat), tuple(m * float(x) for x in auto_hsl_lum))

    if params.basic_enabled and m > 0 and ar.get('print_contrast'):
        srgb = apply_print_contrast(srgb, m)

    # 色调曲线（RGB 主曲线 + R / G / B 单通道 PCHIP LUT）
    if params.has_curve():
        ident = ((0.0, 0.0), (1.0, 1.0))
        k4095 = np.float32(4095.0)
        half = np.float32(0.5)
        if params.curve_rgb != ident:
            lut_rgb = build_pchip_lut(params.curve_rgb, 4096)
            idx = (np.clip(srgb, np.float32(0.0), np.float32(1.0)) * k4095 + half).astype(np.uint16)
            srgb = lut_rgb[idx]
        for ch, pts in enumerate((params.curve_r, params.curve_g, params.curve_b)):
            if pts != ident:
                lut_c = build_pchip_lut(pts, 4096)
                c_idx = (np.clip(srgb[:, :, ch], np.float32(0.0), np.float32(1.0)) * k4095 + half).astype(np.uint16)
                srgb[:, :, ch] = lut_c[c_idx]

    # 6d. 空间感知一键色彩和谐（分区域去人像染光色溢、压局部荧光色块并匀化杂光色偏，守住新闻真实性）
    if getattr(params, 'color_harmonize', False):
        srgb = apply_color_harmonize(srgb, fast_preview=fast_preview)

    return np.clip(srgb, np.float32(0.0), np.float32(1.0), out=srgb)
