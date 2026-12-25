"""Nikon Z50 II 白平衡标定及可选的本地 Adobe DNG 转换。"""
from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading

from model import PROJECT


def nikon_gains(path: Path) -> tuple[float, float] | None:
    """只读有界 TIFF 头，读取 Nikon Type 3 MakerNote 的 WB_RBLevels。"""
    try:
        with path.open('rb') as f:
            data = f.read(128 * 1024)

        def order(start):
            return {b'II*\0': '<', b'MM\0*': '>'}[data[start:start + 4]]

        def lookup(endian, offset, tag, dtype, count=None):
            size, = struct.unpack_from(endian + 'H', data, offset)
            if size > 512:
                raise ValueError('invalid IFD')
            for i in range(size):
                key, kind, n, value = struct.unpack_from(endian + 'HHII', data, offset + 2 + 12*i)
                if key == tag and kind == dtype and (count is None or count == n):
                    return value
            raise KeyError(tag)

        e = order(0)
        first, = struct.unpack_from(e + 'I', data, 4)
        exif = lookup(e, first, 34665, 4, 1)
        note = lookup(e, exif, 37500, 7)
        if data[note:note+7] != b'Nikon\0\x02':
            return None
        base = note + 10
        e = order(base)
        rel, = struct.unpack_from(e + 'I', data, base + 4)
        pos = base + lookup(e, base + rel, 12, 5, 4)
        values = struct.unpack_from(e + '8I', data, pos)
        r, b, g1, g2 = (x / y for x, y in zip(values[::2], values[1::2]))
        if not (0.99 <= g1 <= 1.01 and 0.99 <= g2 <= 1.01):
            return None
        if 1.20 <= r <= 2.35 and 1.05 <= b <= 2.15:
            return r, b
    except (KeyError, OSError, struct.error, ValueError, ZeroDivisionError):
        pass
    return None


def z50_white_balance(gains, temp: float, tint: float) -> tuple[int, int] | None:
    """由相机通道增益估算 Adobe Standard 下的绝对 K 与 Tint。仅适用 Z50 II。"""
    if gains is None:
        return None
    # 在 92 份 As Shot 数据上拟合倒色温和 Tint。滑块的增量按线性白平衡增益估算。
    x, y = map(math.log2, gains)
    if not (0.95 <= x + y <= 1.74):
        return None
    mired = 240.1184 - 157.92694*x + 168.28130*y + 43.00660*x*x - 31.34870*x*y - 47.30074*y*y
    baseline = -125.62105 + 97.81833*x + 113.57030*y + 0.98026*x*x + 1.12574*x*y - 25.82558*y*y
    if not (120 <= mired <= 355 and abs(baseline) <= 55):
        return None
    # 一阶近似避免在极端手动偏移下对二次曲线做远距离外推。
    dx = temp / 150 + tint * (1/300 + 1/220)
    dy = -temp / 150 + tint * (1/300 + 1/220)
    mired += (-157.92694 + 86.0132*x - 31.34870*y)*dx + (168.28130 - 31.34870*x - 94.60148*y)*dy
    baseline += (97.81833 + 1.96052*x + 1.12574*y)*dx + (113.57030 + 1.12574*x - 51.65116*y)*dy
    return round(1e6 / min(500, max(20, mired))), round(min(150, max(-150, baseline)))


def converter_path() -> Path | None:
    if os.name != 'nt' or not os.getenv('ProgramFiles'):
        return None
    exe = Path(os.environ['ProgramFiles']) / 'Adobe/Adobe DNG Converter/Adobe DNG Converter.exe'
    return exe if exe.is_file() else None


_enabled = threading.Event()
_slot = threading.Lock()


def enable_converter(checked: bool):
    if checked:
        _enabled.set()
    else:
        _enabled.clear()


def convert_and_decode(path: Path, decode):
    """只接受本轮私有目录中生成的 DNG，不查找或覆盖用户同名文件。"""
    if not _enabled.is_set():
        return None
    exe = converter_path()
    if exe is None:
        return None
    work = PROJECT / 'work'
    work.mkdir(exist_ok=True)
    with _slot, tempfile.TemporaryDirectory(prefix='nef_', dir=work) as folder:
        if not _enabled.is_set():
            return None
        source = Path(folder) / 'input.nef'
        shutil.copyfile(path, source)
        subprocess.run(
            [str(exe), '-c', '-d', folder, str(source)], cwd=folder,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=120, check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        dng = source.with_suffix('.dng')
        if not dng.is_file() or dng.stat().st_size == 0:
            raise ValueError('Adobe DNG Converter 未生成可用的 DNG')
        return decode(dng)
