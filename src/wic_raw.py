"""Windows WIC 备用解码。输出格式仅表示转换器的 RGB 位宽，无法证明传感器有效位深。"""
from __future__ import annotations
import ctypes
from ctypes import POINTER, byref, c_double, c_int, c_uint, c_uint32, c_uint64, c_ushort, c_void_p, c_wchar_p
from pathlib import Path
import sys
import numpy as np


class _GUID(ctypes.Structure):
    _fields_ = [
        ('Data1', c_uint32),
        ('Data2', c_ushort),
        ('Data3', c_ushort),
        ('Data4', ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_hex(cls, s: str) -> '_GUID':
        s = s.strip('{}').replace('-', '')
        d1 = int(s[0:8], 16)
        d2 = int(s[8:12], 16)
        d3 = int(s[12:16], 16)
        d4 = (ctypes.c_ubyte * 8)(*[int(s[16 + i * 2:18 + i * 2], 16) for i in range(8)])
        return cls(d1, d2, d3, d4)


class _WICRect(ctypes.Structure):
    _fields_ = [
        ('X', c_int),
        ('Y', c_int),
        ('Width', c_int),
        ('Height', c_int),
    ]


_IS_WIN = sys.platform == 'win32'

if _IS_WIN:
    _CLSID_WICImagingFactory2 = _GUID.from_hex('317D06E8-5F24-433D-BDF7-79CE68D8ABC2')
    _CLSID_WICImagingFactory1 = _GUID.from_hex('CACAF262-9370-4615-A13B-9F5539DA4C0A')
    _IID_IWICImagingFactory = _GUID.from_hex('EC5EC8A9-C395-4314-9C77-54D7A935FF70')
    # 48bppRGB (每通道 16-bit 无符号整数 R, G, B 顺序)
    _GUID_WICPixelFormat48bppRGB = _GUID.from_hex('6fddc324-4e03-4bfe-b185-3d77768dc915')
    # 24bppRGB 兜底格式
    _GUID_WICPixelFormat24bppRGB = _GUID.from_hex('6fddc324-4e03-4bfe-b185-3d77768dc90d')

    _CLSCTX_INPROC_SERVER = 0x1
    _GENERIC_READ = 0x80000000
    _WICDecodeMetadataCacheOnDemand = 0x0
    _WICBitmapDitherTypeNone = 0x0
    _WICBitmapPaletteTypeCustom = 0x0
    _WICBitmapInterpolationModeFant = 0x3  # 高质量面积盒式重采样（等价于 INTER_AREA）
    _COINIT_MULTITHREADED = 0x0
    _RPC_E_CHANGED_MODE = -2147417850  # 0x80010106 (当前线程已按 STA 初始化，直接复用即可)


def _vcall(com_ptr: c_void_p, index: int, restype, *argtypes):
    vtbl = ctypes.cast(com_ptr, POINTER(POINTER(c_void_p))).contents
    fn_proto = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)
    return fn_proto(vtbl[index])


def _release(com_ptr: c_void_p | None) -> None:
    if com_ptr and com_ptr.value:
        try:
            fn = _vcall(com_ptr, 2, c_uint32)
            fn(com_ptr)
        except Exception:
            pass


def decode_nef_wic_u16(
    path: Path | str,
    *,
    small: bool = True,
    max_edge: int = 1920,
    active_wh: tuple[int, int] | None = None,
    flip: int = 0,
    embed_ref_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int], int] | None:
    """尝试通过 Windows WIC 解码 NEF。统一返回 uint16 缓冲区及转换器输出位宽。

    参数：
    - small: True 时返回裁剪后的缩略图。False 时输出全尺寸。
    - active_wh: 相机有效成像区宽高（未旋转前横幅尺寸，如 Z50_2 为 (5568, 3712)），自动居中裁掉传感器光学暗边 (5600x3728 -> 5568x3712)。
    - flip: LibRaw 方向枚举 (0/3/5/6)。

    成功返回 (rgb_u16, full_active_wh_after_rot, raw_sensor_wh, rgb_bits)；不支持或失败返回 None。
    """
    if not _IS_WIN:
        return None
    p = Path(path)
    if not p.is_file():
        return None

    ole32 = ctypes.windll.ole32
    hr_init = ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
    need_uninit = hr_init in (0, 1)  # S_OK or S_FALSE
    if hr_init not in (0, 1, _RPC_E_CHANGED_MODE):
        return None

    factory = c_void_p()
    decoder = c_void_p()
    frame = c_void_p()
    converter = c_void_p()
    scaler = c_void_p()

    try:
        hr = ole32.CoCreateInstance(
            byref(_CLSID_WICImagingFactory2), None, _CLSCTX_INPROC_SERVER,
            byref(_IID_IWICImagingFactory), byref(factory),
        )
        if hr != 0 or not factory.value:
            hr = ole32.CoCreateInstance(
                byref(_CLSID_WICImagingFactory1), None, _CLSCTX_INPROC_SERVER,
                byref(_IID_IWICImagingFactory), byref(factory),
            )
            if hr != 0 or not factory.value:
                return None

        # 3: CreateDecoderFromFilename
        fn_create_dec = _vcall(
            factory, 3, ctypes.c_long,
            c_wchar_p, c_void_p, c_uint32, c_uint32, POINTER(c_void_p),
        )
        hr = fn_create_dec(
            factory, str(p.resolve()), None, _GENERIC_READ,
            _WICDecodeMetadataCacheOnDemand, byref(decoder),
        )
        if hr != 0 or not decoder.value:
            return None

        # 13: GetFrame(0)
        fn_get_frame = _vcall(decoder, 13, ctypes.c_long, c_uint, POINTER(c_void_p))
        hr = fn_get_frame(decoder, 0, byref(frame))
        if hr != 0 or not frame.value:
            return None

        # 3: GetSize
        raw_w = c_uint(0)
        raw_h = c_uint(0)
        fn_get_size = _vcall(frame, 3, ctypes.c_long, POINTER(c_uint), POINTER(c_uint))
        if fn_get_size(frame, byref(raw_w), byref(raw_h)) != 0:
            return None
        rw, rh = int(raw_w.value), int(raw_h.value)
        # 防护：若系统仅安装了微缩图 handler 返回小图 (<2000px)，拒绝采纳以免画质退化
        if rw < 2000 or rh < 1500:
            return None

        # 计算有效画幅居中裁剪框（剥离传感器四周未校准边框，如 5600x3728 -> 5568x3712）
        crop_x, crop_y, crop_w, crop_h = 0, 0, rw, rh
        if active_wh and active_wh[0] > 0 and active_wh[1] > 0:
            aw, ah = int(active_wh[0]), int(active_wh[1])
            # 若 active_wh 已经是竖拍旋转后的宽高而传感器是横幅，自动对齐方向比较
            if (rw > rh and aw < ah) or (rw < rh and aw > ah):
                aw, ah = ah, aw
            if 0 < aw <= rw and 0 < ah <= rh and (aw < rw or ah < rh):
                crop_x = (rw - aw) // 2
                crop_y = (rh - ah) // 2
                crop_w, crop_h = aw, ah
        else:
            # 尼康常见 Z 系列传感器默认去除 32x16 光学黑边 (5600x3728 -> 5568x3712, 8288x5520 -> 8256x5504)
            if (rw, rh) == (5600, 3728):
                crop_x, crop_y, crop_w, crop_h = 16, 8, 5568, 3712
            elif (rw, rh) == (8288, 5520):
                crop_x, crop_y, crop_w, crop_h = 16, 8, 8256, 5504
            elif (rw, rh) == (6064, 4040):
                crop_x, crop_y, crop_w, crop_h = 12, 6, 6048, 4024

        # 已知 8 位/通道帧直接请求 RGB24，避免人为升位后被误报为高位深。
        fmt = _GUID()
        get_format = _vcall(frame, 4, ctypes.c_long, POINTER(_GUID))
        is_8bit = (
            get_format(frame, byref(fmt)) == 0
            and bytes(fmt)[:-1] == bytes(_GUID_WICPixelFormat24bppRGB)[:-1]
            and fmt.Data4[7] in (0x0c, 0x0d, 0x0e, 0x0f, 0x10)
        )

        # 10: CreateFormatConverter -> 转为 48bppRGB (uint16 x 3)
        fn_create_conv = _vcall(factory, 10, ctypes.c_long, POINTER(c_void_p))
        if fn_create_conv(factory, byref(converter)) != 0 or not converter.value:
            return None

        fn_init_conv = _vcall(
            converter, 8, ctypes.c_long,
            c_void_p, POINTER(_GUID), c_uint32, c_void_p, c_double, c_uint32,
        )
        use_u16 = not is_8bit
        hr = -1 if is_8bit else fn_init_conv(
            converter, frame, byref(_GUID_WICPixelFormat48bppRGB),
            _WICBitmapDitherTypeNone, None, 0.0, _WICBitmapPaletteTypeCustom,
        )
        if hr != 0:
            # 若个别老驱动不支持直接转 48bpp，则尝试 24bpp 并扩展为 16-bit
            use_u16 = False
            hr = fn_init_conv(
                converter, frame, byref(_GUID_WICPixelFormat24bppRGB),
                _WICBitmapDitherTypeNone, None, 0.0, _WICBitmapPaletteTypeCustom,
            )
            if hr != 0:
                return None

        # 读取有效画幅像素（注意：直接按 WICRect 从 converter 拷贝仅裁剪区域，省去边缘拷贝）
        rect = _WICRect(crop_x, crop_y, crop_w, crop_h)
        fn_copy = _vcall(
            converter, 7, ctypes.c_long,
            POINTER(_WICRect), c_uint, c_uint, c_void_p,
        )
        if use_u16:
            arr = np.empty((crop_h, crop_w, 3), dtype=np.uint16)
            stride = crop_w * 6
            buf_size = crop_h * stride
            if fn_copy(converter, byref(rect), stride, buf_size, arr.ctypes.data_as(c_void_p)) != 0:
                return None
        else:
            arr8 = np.empty((crop_h, crop_w, 3), dtype=np.uint8)
            stride = crop_w * 3
            buf_size = crop_h * stride
            if fn_copy(converter, byref(rect), stride, buf_size, arr8.ctypes.data_as(c_void_p)) != 0:
                return None
            arr = arr8.astype(np.uint16)
            arr *= np.uint16(257)
            del arr8

        full_w, full_h = crop_w, crop_h
        # 若 WIC 输出未自动旋转但 LibRaw header 标记了竖拍 flip，则对齐旋转（若 WIC 已自身旋转则尺寸已竖置，避免重转）
        if flip in (3, 5, 6):
            if flip == 3:
                arr = np.ascontiguousarray(np.rot90(arr, 2))
            elif flip in (5, 6) and full_w >= full_h:
                arr = np.ascontiguousarray(np.rot90(arr, 1 if flip == 5 else 3))
                full_w, full_h = full_h, full_w

        if small and max(arr.shape[:2]) > max_edge:
            import cv2
            sc = max_edge / float(max(arr.shape[:2]))
            nw = max(1, int(round(arr.shape[1] * sc)))
            nh = max(1, int(round(arr.shape[0] * sc)))
            arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)

        # 结构一致性门控：过滤未安装尼康团队 NEF Codec 时旧版 Microsoft Raw Image Decoder 对 TicoRAW 吐出的伪噪点帧
        if embed_ref_u8 is not None and embed_ref_u8.size >= 300:
            import cv2
            ref_small = cv2.resize(embed_ref_u8, (96, 64), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
            wic_small = cv2.resize(arr, (96, 64), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 65535.0)
            r_flat = ref_small.ravel()
            w_flat = wic_small.ravel()
            r_std = float(r_flat.std())
            w_std = float(w_flat.std())
            if w_std < 1e-4:
                return None
            if r_std > 1e-3:
                corr = float(np.corrcoef(r_flat, w_flat)[0, 1])
                if not np.isfinite(corr) or corr < 0.72:
                    return None

        return arr, (full_w, full_h), (rw, rh), 48 if use_u16 else 24
    except MemoryError:
        raise
    except Exception:
        return None
    finally:
        _release(scaler)
        _release(converter)
        _release(frame)
        _release(decoder)
        _release(factory)
        if need_uninit:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass
