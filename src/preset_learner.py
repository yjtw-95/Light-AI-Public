"""从学校过审终稿图包（成片文件夹）3 秒离线自学习新场馆预设引擎：
无需联网、无需独立显卡训练，直接并行采样 5~150 张已通过宣传部/融媒体终审的成片 JPG/PNG，
在 Oklab 感知色彩空间与亮度分位数空间提取该场景的目标影调锚点（中灰亮度、暗席黑场深度、高光护字余量、
近中性白平衡冷暖/洋红倾向、肤色与八色饱和度约束），自动蒸馏生成一套可永久复用、滑块全活的 EditParams 场馆预设。
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from color_pipeline import _srgb_f32_to_oklab
from edit_state import EditParams


@dataclass
class LearnedStyleSummary:
    sample_count: int
    params: EditParams
    description: str
    median_luma_p50: float
    warmth_shift: float
    tint_shift: float


def _analyze_one_approved_photo(path: Path) -> dict | None:
    try:
        with Image.open(path) as im:
            if max(im.size) > 720:
                im.draft('RGB', (360, 360))
            im.load()
            rgb = im.convert('RGB')
            rgb.thumbnail((240, 160), Image.Resampling.BILINEAR)
            arr_u8 = np.asarray(rgb, dtype=np.uint8)
        if arr_u8.ndim != 3 or arr_u8.shape[2] != 3 or arr_u8.size < 300:
            return None

        srgb = arr_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        y_s = 0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]
        p05, p15, p50, p85, p95, p98 = [float(v) for v in np.percentile(y_s, [5, 15, 50, 85, 95, 98])]
        dark_ratio = float(np.mean(y_s < 0.16))

        ok = _srgb_f32_to_oklab(srgb)
        L, a, b = ok[:, :, 0], ok[:, :, 1], ok[:, :, 2]
        C = np.hypot(a, b)

        # 提取中间调近中性区域（40% 最低彩度）评估成片白平衡清透度与冷暖/洋红基准
        mid = (L > 0.22) & (L < 0.84)
        if int(mid.sum()) >= 30:
            c_cut = float(np.percentile(C[mid], 40))
            neu = mid & (C <= max(c_cut, 0.038))
            a_neu = float(np.median(a[neu])) if int(neu.sum()) >= 12 else float(np.median(a[mid]))
            b_neu = float(np.median(b[neu])) if int(neu.sum()) >= 12 else float(np.median(b[mid]))
        else:
            a_neu, b_neu = 0.0, 0.0

        # 提取肤色区明度与彩度特征
        ang_skin = np.arctan2(b, a) - 0.96
        ang_skin = np.arctan2(np.sin(ang_skin), np.cos(ang_skin))
        skin_m = (L > 0.35) & (L < 0.86) & (C > 0.03) & (C < 0.13) & (np.abs(ang_skin) < 0.42)
        skin_c = float(np.median(C[skin_m])) if int(skin_m.sum()) >= 20 else 0.068
        skin_l = float(np.median(L[skin_m])) if int(skin_m.sum()) >= 20 else 0.64

        c_p65 = float(np.percentile(C, 65))
        return {
            'p05': p05, 'p15': p15, 'p50': p50, 'p85': p85, 'p95': p95, 'p98': p98,
            'dark_ratio': dark_ratio, 'a_neu': a_neu, 'b_neu': b_neu,
            'skin_c': skin_c, 'skin_l': skin_l, 'c_p65': c_p65,
        }
    except Exception:
        return None


def learn_preset_from_folder(folder: Path | str, max_samples: int = 120) -> LearnedStyleSummary:
    """扫描过审成片文件夹并在 1~3 秒内离线拟合生成专属场馆 EditParams 预设。"""
    root = Path(folder)
    if not root.is_dir():
        raise ValueError(f'目标路径不是有效文件夹：{root}')

    exts = {'.jpg', '.jpeg', '.png'}
    candidates = [p for p in sorted(root.rglob('*')) if p.is_file() and p.suffix.lower() in exts]
    if not candidates:
        raise ValueError('所选文件夹内未找到任何 JPG / PNG 成片图片，请选择包含过审成片的文件夹。')

    # 均匀抽样最多 max_samples 张，确保百张大图包也能在 2 秒内完成分析
    if len(candidates) > max_samples:
        idxs = np.linspace(0, len(candidates) - 1, max_samples, dtype=int)
        sampled = [candidates[i] for i in idxs]
    else:
        sampled = candidates

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix='style_learn') as pool:
        raw_stats = list(pool.map(_analyze_one_approved_photo, sampled))

    stats = [s for s in raw_stats if s is not None]
    if len(stats) < 1:
        raise ValueError('无法从所选图片中读取有效色彩统计，请检查图片是否损坏。')

    def med(key: str) -> float:
        return float(np.median([s[key] for s in stats]))

    p05 = med('p05')
    p15 = med('p15')
    p50 = med('p50')
    p85 = med('p85')
    p95 = med('p95')
    dark_ratio = med('dark_ratio')
    a_neu = med('a_neu')
    b_neu = med('b_neu')
    skin_c = med('skin_c')
    skin_l = med('skin_l')
    c_p65 = med('c_p65')

    # 1. 自动判定该图包最接近的底层场馆基线类别（确保新照片套用此预设时底层自动基线方向一致）
    if dark_ratio >= 0.27 and a_neu > 0.0045:
        base_pid = 'stage_evening'   # 体育馆/大型晚会模态
    elif dark_ratio >= 0.24:
        base_pid = 'youth_theater'   # 剧场礼堂模态
    elif p50 >= 0.44 and dark_ratio < 0.22:
        base_pid = 'indoor_meeting'  # 明亮报告厅模态
    else:
        base_pid = 'campus_auto'

    # 2. 反解相对基线的微调偏移量（限幅在自然纪实区间，确保套用到新原片时稳健不崩）
    # 标准融媒体基线 p50 锚点约 0.43（剧场约 0.24）
    ref_p50 = 0.24 if base_pid == 'youth_theater' else (0.31 if base_pid == 'stage_evening' else 0.46)
    ev_trim = float(np.clip(np.log2(max(p50, 0.10) / ref_p50) * 0.35, -0.45, 0.45))

    # 高光保护与阴影/黑场深度
    hi_trim = float(np.clip((0.76 - p95) * -95.0, -48.0, 12.0)) if p95 < 0.82 else -22.0
    sh_trim = float(np.clip((p15 - 0.13) * 140.0, -10.0, 36.0))
    bl_trim = float(np.clip((p05 - 0.035) * 180.0, -18.0, 10.0))
    contrast_trim = float(np.clip(((p85 - p15) - 0.48) * 45.0, -14.0, 18.0))

    # 白平衡冷暖与色调微调（Oklab b_neu < 0 代表清爽偏冷去黄，a_neu > 0 代表补洋红去青绿）
    temp_trim = float(np.clip((b_neu - 0.006) * 260.0, -24.0, 20.0))
    tint_trim = float(np.clip((a_neu - 0.001) * 280.0, -14.0, 22.0))

    # 鲜艳度与橙黄肤色通透度
    vib_trim = float(np.clip((c_p65 - 0.068) * 210.0, -12.0, 22.0))
    orange_sat = float(np.clip((skin_c - 0.072) * 240.0, -18.0, 10.0))
    orange_lum = float(np.clip((skin_l - 0.63) * 85.0, -8.0, 16.0))

    learned_params = EditParams(
        preset_id=base_pid,
        auto_enabled=True,
        strength=95.0,
        basic_enabled=True,
        temp=round(temp_trim, 1),
        tint=round(tint_trim, 1),
        exposure=round(ev_trim, 2),
        contrast=round(contrast_trim, 1),
        highlights=round(hi_trim, 1),
        shadows=round(sh_trim, 1),
        whites=4.0 if p95 > 0.78 else 0.0,
        blacks=round(bl_trim, 1),
        clarity=0.0 if dark_ratio >= 0.24 else 5.0,
        vibrance=round(vib_trim, 1),
        hsl_enabled=True,
        hsl_sat=(0.0, round(orange_sat, 1), round(orange_sat * 0.8, 1), -6.0, 0.0, 4.0, 0.0, 0.0),
        hsl_lum=(0.0, round(orange_lum, 1), round(orange_lum * 0.5, 1), 0.0, 0.0, -4.0, 0.0, 0.0),
        upright_mode='auto' if base_pid == 'indoor_meeting' else 'off',
        constrain_crop=True,
        defringe=True,
    )

    style_tag = '清爽冷净' if temp_trim < -4 else ('温暖庄重' if temp_trim > 4 else '中性清透')
    tone_tag = '暗场稳黑' if dark_ratio >= 0.24 else ('明亮通透' if p50 >= 0.45 else '均衡反差')
    desc = f'自学习自 {len(stats)} 张过审成片（{style_tag} · {tone_tag} · 中位亮度 {p50:.2f}）'

    return LearnedStyleSummary(
        sample_count=len(stats),
        params=learned_params,
        description=desc,
        median_luma_p50=round(p50, 3),
        warmth_shift=round(temp_trim, 1),
        tint_shift=round(tint_trim, 1),
    )
