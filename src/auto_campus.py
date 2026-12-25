"""高校融媒体多场馆自适应自动基线引擎（精准分辨并标定「校内剧场」、「报告厅」、「体育馆」及「户外日常」四大模态）：
1. 校内剧场（校内剧场：演出音乐会 & 礼堂大会）：
   - 光学指纹：顶部酒红幕幔/暖吸音顶 (top_B/R < 0.78) + 大比例红绒暗席/墨绿侧幕 (dark_ratio >= 0.25) + 3500K~4400K 暖面光与高反差主副屏；
   - 审美基线（131 张终审成片）：~4175K 清爽去黄白平衡、Tint +3~+4、三档亮区主体 (p85/p95) 曝光锚定、轻提阴影 (+14~+22) 稳护暗席、零清晰度柔肤。
2. 报告厅（大型报告厅 / 学院学术报告厅：论坛、讲座、会议）：
   - 光学指纹：白色吊顶筒灯全场常亮 (dark_ratio < 0.25) + 两侧浅黄木质吸音墙漫反射 + 白色椅套与正面红/蓝会标 LED 大屏；
   - 审美基线（学术论坛 79 张 + 院系会议 44 张终审成片）：~5025K 中性清透（去木墙黄气但保白椅套纯净白）、全场明亮端庄 (p50≈0.51)、提亮深色西装 (+26~+32) 并压实黑发黑场 (-8)。
3. 体育馆（室内体育馆：大型迎新晚会舞美 & 羽毛球等室内赛事/招聘会）：
   - 光学指纹：高空黑钢网架与蓝色看台/高色温金卤顶灯/冷蓝光束 (top_B/R >= 0.98 或近中性 B > R) 或绿色塑胶运动场地 (mid R/G < 0.86, B/G > 0.88)；
   - 审美基线（晚会 31 对 + 羽毛球 20 张终审成片）：~5550K 适度回暖抗冷 + 显著正向洋红色调 (Tint +10~+16) 去顶灯与塑胶地青绿气、强压射灯/侧窗高光 (-38~-54)、大幅提亮高阔看台与背光阴影 (+32~+42) 同步深压黑网架黑场 (-12~-16)、强压橙黄防溢色。
4. 户外校园（迎新、军训、考研外景）：阳光通透、压高光保蓝天帐篷、提亮帽檐阴影。
"""
from __future__ import annotations
import cv2
import numpy as np
from PIL import Image

from color_pipeline import iso_default_denoise, linear_to_srgb_u8
from edit_state import PhotoMeta
from model import NAMES, Reference, describe


def normalize_venue_hint(preset_id: str) -> str:
    pid = (preset_id or '').strip()
    if pid in ('youth_theater',):
        return 'youth_theater'
    if pid in ('indoor_meeting', 'lecture_hall'):
        return 'lecture_hall'
    if pid in ('stage_evening', 'gymnasium'):
        return 'gymnasium'
    if pid in ('outdoor_sunny', 'arch_night', 'outdoor'):
        return 'outdoor'
    return 'auto'


def compute_campus_auto(
    lin_proxy_f32: np.ndarray,
    ref: Reference,
    meta: PhotoMeta | None = None,
    scene_mode: int = 0,
    source: str = '',
    venue_hint: str = '',
) -> dict:
    """分析单张线性代理图并输出场馆精准匹配的自动基线配方与中文诊断标签。"""
    srgb_u8 = linear_to_srgb_u8(lin_proxy_f32)
    pil_small = Image.fromarray(cv2.resize(srgb_u8, (96, 72), interpolation=cv2.INTER_AREA))
    x_feat = describe(pil_small)

    matched_scene, tone, _tint_vec, sat_ratio, lrc_params = ref.fit(x_feat, scene_mode)
    iso_val = int(meta.iso) if (meta and meta.iso) else 200

    # 在 120x90 线性与感知缩略图上提取空间几何、光影分位数及近中性消色差光源统计
    small_lin = cv2.resize(lin_proxy_f32, (120, 90), interpolation=cv2.INTER_AREA)
    y_lin = 0.2126 * small_lin[:, :, 0] + 0.7152 * small_lin[:, :, 1] + 0.0722 * small_lin[:, :, 2]
    small_srgb = cv2.resize(srgb_u8, (120, 90), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    y_srgb = 0.2126 * small_srgb[:, :, 0] + 0.7152 * small_srgb[:, :, 1] + 0.0722 * small_srgb[:, :, 2]

    p05, p15, p50, p70, p85, p95, p98, p995 = [
        float(v) for v in np.percentile(y_srgb, [5, 15, 50, 70, 85, 95, 98, 99.5])
    ]
    bright_ratio = float(np.mean(y_srgb > 0.88))
    dark_ratio = float(np.mean(y_srgb < 0.16))

    # 顶部 20% 空间区域（区分户外蓝天 vs 体育馆高空黑网架冷光 vs 校内剧场酒红顶幔 vs 报告厅白吊顶）
    top_rgb = small_srgb[:18, :, :]
    top_y = float(np.mean(y_srgb[:18, :]))
    top_b_over_r = float(np.mean(top_rgb[:, :, 2]) / max(float(np.mean(top_rgb[:, :, 0])), 1e-4))

    # 全图中亮部色彩（用于辅助识别体育馆绿色球场塑胶地面与蓝色看台）
    mid_srgb = (y_srgb > 0.14) & (y_srgb < 0.82)
    if int(mid_srgb.sum()) >= 35:
        m_s = np.median(small_srgb[mid_srgb], axis=0)
        all_rg = float(m_s[0] / max(m_s[1], 1e-4))
        all_bg = float(m_s[2] / max(m_s[1], 1e-4))
    else:
        all_rg, all_bg = 1.0, 1.0

    # 反射主体亮度带 (0.025 < y_lin < 0.48) 提取 35% 最低彩度近中性像素，避开高色温自发光 LED 巨幕与死黑背景
    refl_mask = (y_lin > 0.025) & (y_lin < 0.48)
    if int(refl_mask.sum()) < 45:
        refl_mask = (y_lin > 0.025) & (y_lin < 0.74)
    n_rg, n_bg, g_excess = 1.0, 1.0, 1.0
    if int(refl_mask.sum()) >= 35:
        px = small_lin[refl_mask]
        mx = px.max(axis=1)
        mn = px.min(axis=1)
        chroma = (mx - mn) / np.maximum(mx, 1e-4)
        low_c = px[chroma <= float(np.percentile(chroma, 35))]
        n_med = np.median(low_c if len(low_c) >= 12 else px, axis=0)
        n_rg = float(n_med[0] / max(n_med[1], 1e-4))
        n_bg = float(n_med[2] / max(n_med[1], 1e-4))
        rb_geo = float(np.sqrt(max(n_med[0] * n_med[2], 1e-6)))
        g_excess = float(n_med[1] / max(rb_geo, 1e-4))

    warm_ratio = n_rg / max(n_bg, 0.25)
    skew_ratio = p85 / max(p50, 0.045)

    # ==================== 1. 三大核心场馆 + 户外模态智能分辨 ====================
    norm_hint = normalize_venue_hint(venue_hint)
    if norm_hint != 'auto':
        venue = norm_hint
        auto_detected = False
    else:
        auto_detected = True
        is_outdoor_sky = (matched_scene == 2 and scene_mode != 3 and top_b_over_r > 0.90) or (top_y > 0.44 and top_b_over_r > 1.08)
        # 体育馆特征：(1) 体育馆大型晚会（顶部黑网架低亮度 top_y<0.28 + 冷蓝顶架/看台 top_B/R>=1.02 且近中性偏冷 B>=R）；
        #             (2) 体育馆球场赛事（绿色羽球/球场地面 all_rg<0.86 & all_bg>0.88，或高 ISO 下显著金卤灯绿偏 g_excess>1.08）
        is_gym_gala = (not is_outdoor_sky) and dark_ratio >= 0.28 and top_y < 0.28 and top_b_over_r >= 1.02 and (n_bg >= n_rg * 0.98)
        is_gym_court = (not is_outdoor_sky) and ((all_rg < 0.85 and all_bg > 0.88) or (g_excess > 1.085 and iso_val >= 1600))
        is_gymnasium = is_gym_gala or is_gym_court

        # 校内剧场特征：非户外且非冷顶架体育馆，存在显著暗部红绒席/幕布 (dark_ratio>=0.25) 且呈高偏态舞台/大屏亮区或酒红低顶幔
        is_youth_theater = (not is_outdoor_sky) and (not is_gymnasium) and (
            (dark_ratio >= 0.26 and (skew_ratio >= 1.85 or bright_ratio >= 0.06 or iso_val >= 1400 or top_y < 0.28))
            or (dark_ratio >= 0.20 and iso_val >= 1600 and skew_ratio >= 1.85)
        )

        # 报告厅特征：室内常亮顶灯会议（dark_ratio < 0.26，非户外晴空，带木墙暖反射或匹配会议先验）
        is_lecture_hall = (not is_outdoor_sky) and (not is_gymnasium) and (not is_youth_theater) and (
            matched_scene == 1 or (dark_ratio < 0.26 and top_b_over_r < 0.96 and (warm_ratio > 1.15 or iso_val >= 400))
        )

        if is_outdoor_sky:
            venue = 'outdoor'
        elif is_gymnasium:
            venue = 'gymnasium'
        elif is_youth_theater:
            venue = 'youth_theater'
        elif is_lecture_hall:
            venue = 'lecture_hall'
        else:
            venue = 'outdoor'

    venue_labels = {
        'youth_theater': '校内剧场',
        'lecture_hall': '报告厅',
        'gymnasium': '体育馆',
        'outdoor': NAMES[matched_scene] if matched_scene in (2, 4) else '户外/综合',
    }
    scene_name = venue_labels.get(venue, '综合活动')

    tags: list[str] = []
    hsl_hue = [0.0] * 8
    hsl_sat = [0.0] * 8
    hsl_lum = [0.0] * 8
    temp = 0.0
    tint = 0.0

    # ==================== 2. 分场馆物理曝光、光影反差与色彩校准 ====================
    if venue == 'youth_theater':
        # 【场馆一：校内剧场】对齐 131 张文艺演出终审成片 + 综合活动内场：~4175K 去黄净肤、暗席稳黑、主屏与两侧蓝屏护字
        if dark_ratio >= 0.55:
            ev_85 = np.log2(0.43 / max(p85, 0.08)) * 1.30
            ev_95 = np.log2(0.66 / max(p95, 0.14)) * 1.35
            raw_ev = float(np.clip(0.50 * ev_85 + 0.50 * ev_95, -0.45, 0.72))
            if p98 > 0.86 or bright_ratio > 0.03:
                raw_ev = min(raw_ev, 0.15)
            pred_p98 = min(1.0, p98 * (2.0 ** (max(raw_ev, 0.0) * 0.42)))
            highlights = -8.0 if pred_p98 < 0.78 else float(np.clip(-14.0 - (pred_p98 - 0.76) * 125.0, -42.0, -10.0))
            shadows = float(np.clip(6.0 + max(0.0, 0.36 - p85) * 24.0, 0.0, 12.0))
            blacks = -4.0 if p05 > 0.022 else -2.0
            whites = 6.0 if pred_p98 < 0.78 else 0.0
        elif dark_ratio >= 0.26:
            ev_85 = np.log2(0.54 / max(p85, 0.10)) * 1.35
            ev_95 = np.log2(0.75 / max(p95, 0.18)) * 1.30
            raw_ev = float(np.clip(0.55 * ev_85 + 0.45 * ev_95, -0.50, 0.78))
            # 当全局暗席占比较高 (p50 < 0.34) 但台上存在大块白底 PPT 巨幕时，禁止负向压暗全场，改由高光滑块护字
            if p50 < 0.34 and raw_ev < -0.05:
                raw_ev = -0.04
            if bright_ratio > 0.05 or p995 > 0.95 or (bright_ratio >= 0.07 and p85 >= 0.76):
                raw_ev = min(raw_ev, 0.12 if bright_ratio < 0.11 else 0.0)
            pred_p98 = min(1.0, p98 * (2.0 ** (max(raw_ev, 0.0) * 0.42)))
            if pred_p98 < 0.80 and bright_ratio < 0.015:
                highlights = -12.0
                whites = 6.0
            else:
                highlights = float(np.clip(-18.0 - bright_ratio * 135.0 - max(0.0, pred_p98 - 0.78) * 105.0, -44.0, -14.0))
                whites = 2.0 if pred_p98 < 0.88 else 0.0
            shadows = float(np.clip(15.0 + max(0.0, 0.48 - p85) * 28.0, 10.0, 22.0))
            blacks = -5.0 if p05 > 0.018 else -2.0
        else:
            # 校内剧场开场灯席位或高占比亮屏全景
            raw_ev = float(np.clip(np.log2(0.38 / max(p50, 0.10)) * 1.15, -0.55, 0.65))
            if bright_ratio > 0.06 or p98 > 0.89:
                raw_ev = min(raw_ev, 0.10 if bright_ratio < 0.16 else -0.15)
            highlights = float(np.clip(-28.0 - bright_ratio * 120.0, -50.0, -22.0))
            shadows = 22.0
            blacks = -5.0
            whites = 2.0 if p98 < 0.82 else 0.0

        contrast = 5.0
        clarity = 0.0
        vibrance = 11.0
        saturation = -1.0
        hsl_sat[5] = -3.0
        hsl_lum[5] = 2.5

        if warm_ratio > 1.22 and n_bg < 0.98:
            warm_excess = min(1.0, (warm_ratio - 1.20) * 0.95)
            temp = round(float(-20.0 * warm_excess), 1)
            tint = round(float(min(4.0, 1.5 + 2.6 * warm_excess)), 1)
            hsl_hue[1] = round(1.5 * warm_excess, 1)
            hsl_sat[1] = round(-10.0 * warm_excess, 1)
            hsl_sat[2] = round(-8.0 * warm_excess, 1)
            hsl_lum[1] = round(7.0 * warm_excess, 1)
        if g_excess > 1.08:
            tint = round(float(np.clip(tint + (g_excess - 1.07) * 35.0, -6.0, 10.0)), 1)

    elif venue == 'lecture_hall':
        # 【场馆二：报告厅】对齐学术论坛 79 张 + 院系会议 44 张终审成片：~5025K 清透端庄、白椅套净白、黑西装提亮稳黑
        target_mid = 0.55
        raw_ev = float(np.clip(np.log2(target_mid / max(p50, 0.09)) * 1.15, -0.50, 0.88))
        if bright_ratio > 0.08 or p995 > 0.97 or p95 > 0.89:
            raw_ev = min(raw_ev, 0.26 if bright_ratio < 0.18 else 0.06)

        pred_p98 = min(1.0, p98 * (2.0 ** (max(raw_ev, 0.0) * 0.42)))
        highlights = float(np.clip(-20.0 - bright_ratio * 105.0 - max(0.0, pred_p98 - 0.82) * 65.0, -42.0, -14.0))
        shadows = float(np.clip(24.0 + dark_ratio * 35.0 + max(0.0, 0.48 - p50) * 22.0, 18.0, 34.0))
        blacks = -8.0 if p05 > 0.035 else -5.0
        whites = 7.0 if (pred_p98 < 0.86 and raw_ev >= -0.05) else 2.0
        contrast = 5.0
        clarity = 2.5
        vibrance = 9.0
        saturation = 0.0

        # 报告厅降温至 ~5025K（结合近中性与两侧木墙漫反射温和去黄，确保白椅套与白吊顶纯净净白）
        hall_warm = max(warm_ratio, all_rg / max(all_bg, 0.25) * 0.88)
        if hall_warm > 1.14 and n_bg < 1.02:
            warm_excess = min(1.0, (hall_warm - 1.12) * 0.85)
            temp = round(float(-13.5 * warm_excess), 1)
            tint = round(float(min(3.0, 1.0 + 2.0 * warm_excess)), 1)
            hsl_hue[1] = round(1.2 * warm_excess, 1)
            hsl_sat[1] = round(-9.0 * warm_excess, 1)
            hsl_sat[2] = round(-11.0 * warm_excess, 1)
            hsl_lum[1] = round(7.5 * warm_excess, 1)
            hsl_lum[2] = round(2.0 * warm_excess, 1)
        if g_excess > 1.08:
            tint = round(float(np.clip(tint + (g_excess - 1.07) * 36.0, -6.0, 10.0)), 1)

    elif venue == 'gymnasium':
        # 【场馆三：体育馆】对齐 晚会 31 对 + 羽毛球 20 张终审成片：
        # ~5550K 回暖抗冷 + 强正向洋红去顶灯/塑胶场青绿气 + 强压射灯高光 + 大跨度提看台阴影并深压黑钢网架
        if dark_ratio >= 0.32:
            # 体育馆大型晚会/暗场舞美子模态：严控舞台强射灯与主副 LED 过曝，靠强负高光 + 强正阴影拉开动态范围
            ev_85 = np.log2(0.42 / max(p85, 0.10)) * 1.10
            ev_95 = np.log2(0.66 / max(p95, 0.18)) * 1.05
            raw_ev = float(np.clip(0.55 * ev_85 + 0.45 * ev_95, -0.40, 0.65))
            if p95 >= 0.72 or p98 >= 0.84 or bright_ratio > 0.03:
                raw_ev = min(raw_ev, 0.04 if bright_ratio < 0.10 else -0.08)
            highlights = float(np.clip(-42.0 - bright_ratio * 135.0 - max(0.0, p98 - 0.74) * 90.0, -64.0, -34.0))
            shadows = float(np.clip(32.0 + max(0.0, 0.46 - p85) * 28.0, 26.0, 42.0))
            blacks = -13.0 if p05 > 0.012 else -10.0
            whites = 3.0 if p98 < 0.78 else -4.0
        else:
            # 体育馆室内赛事/球场颁奖/招聘会日常顶灯子模态
            raw_ev = float(np.clip(np.log2(0.44 / max(p50, 0.09)) * 1.10, -0.45, 0.75))
            if bright_ratio > 0.06 or p98 > 0.90:
                raw_ev = min(raw_ev, 0.22)
            highlights = float(np.clip(-34.0 - bright_ratio * 110.0, -52.0, -26.0))
            shadows = float(np.clip(34.0 + dark_ratio * 30.0, 28.0, 44.0))
            blacks = -14.0 if p05 > 0.025 else -10.0
            whites = 8.0 if p98 < 0.84 else 2.0

        contrast = 6.0
        clarity = 4.0
        vibrance = 11.0
        saturation = -1.5

        # 抗冷回暖 + 去青绿补洋红（对齐体育馆 XMP 5450K~5650K & Tint +13~+37）
        if n_bg >= n_rg * 0.96:
            cool_amt = min(1.0, (n_bg / max(n_rg, 0.25) - 0.94) * 1.15)
            temp = round(float(3.0 + 7.5 * cool_amt), 1)
        elif warm_ratio > 1.45:
            # 极端全黄追光特写仅做轻度收敛，保留体育馆晚会金黄光束氛围
            temp = round(float(-6.0 * min(1.0, (warm_ratio - 1.45) * 0.7)), 1)

        green_cast = max(0.0, g_excess - 0.98) * 45.0 + (5.0 if all_rg < 0.85 else 0.0)
        tint = round(float(np.clip(7.0 + green_cast, 6.0, 18.0)), 1)

        # 体育馆强压橙/黄过饱和防射灯与肤色溢色，微收绿塑胶场荧光感（对齐 XMP OrgSat -17~-23, YelSat -16）
        hsl_sat[0] = -3.0
        hsl_sat[1] = -12.0
        hsl_sat[2] = -9.0
        hsl_sat[3] = -6.0 if all_rg < 0.88 else -2.0
        hsl_lum[1] = 4.0

    else:
        # 【户外校园 / 综合外景】对齐迎新总图包 126 张与考研外景
        target_mid = 0.47
        raw_ev = float(np.clip(np.log2(target_mid / max(p50, 0.085)) * 1.00, -0.65, 0.85))
        if bright_ratio > 0.06 or p995 > 0.95 or p95 > 0.84:
            raw_ev = min(raw_ev, 0.22 if bright_ratio < 0.16 else 0.02)

        pred_p98 = min(1.0, p98 * (2.0 ** (max(raw_ev, 0.0) * 0.42)))
        highlights = float(np.clip(lrc_params[2] * 0.36, -42.0, 4.0))
        if bright_ratio > 0.04 or pred_p98 > 0.86:
            highlights = min(highlights, -24.0 - min(20.0, bright_ratio * 95.0))

        shadows = float(np.clip(lrc_params[3] * 0.34, -4.0, 30.0))
        if dark_ratio > 0.22:
            shadows = max(shadows, min(30.0, 14.0 + dark_ratio * 32.0))
        blacks = float(np.clip(lrc_params[5] * 0.35, -12.0, 0.0))
        if shadows > 16.0 and p05 > 0.04:
            blacks = min(blacks, -5.0)
        whites = float(np.clip(lrc_params[4] * 0.28, -10.0, 12.0))
        if pred_p98 < 0.78 and raw_ev >= 0:
            whites = max(whites, 7.0)

        contrast = float(np.clip(lrc_params[1] * 0.35 + 4.0, -8.0, 10.0))
        clarity = 3.0
        vibrance = float(np.clip(lrc_params[6] * 0.48 + (sat_ratio - 1.0) * 26.0, -6.0, 13.0))
        saturation = float(np.clip(lrc_params[7] * 0.30, -5.0, 4.0))

        if warm_ratio > 1.32 and n_bg < 0.90:
            warm_excess = min(1.0, (warm_ratio - 1.30) * 0.80)
            temp = round(float(-12.0 * warm_excess), 1)
            hsl_sat[1] = round(-7.0 * warm_excess, 1)
            hsl_lum[1] = round(5.0 * warm_excess, 1)
        if g_excess > 1.10:
            tint = round(float(np.clip((g_excess - 1.09) * 35.0, 0.0, 10.0)), 1)

    # ==================== 3. 已达标 JPG 成片温和幂等护色守卫 ====================
    is_graded_jpg = False
    if source == 'JPG':
        tone_ok = (
            (venue in ('youth_theater', 'gymnasium') and 0.24 <= p85 <= 0.78 and 0.42 <= p95 <= 0.95 and p05 <= 0.12)
            or (venue in ('lecture_hall', 'outdoor') and 0.24 <= p50 <= 0.72 and 0.55 <= p95 <= 0.96 and p05 <= 0.18)
        )
        wb_ok = (0.72 <= warm_ratio <= 1.58) and (g_excess <= 1.13)
        if tone_ok and wb_ok:
            is_graded_jpg = True
            damp = 0.20
            raw_ev = float(np.clip(raw_ev * damp, -0.05, 0.05))
            contrast *= damp
            highlights *= damp
            shadows *= damp
            whites *= damp
            blacks *= damp
            vibrance *= 0.28
            saturation *= 0.28
            temp *= 0.22
            tint *= 0.22
            hsl_hue = [v * 0.22 for v in hsl_hue]
            hsl_sat = [v * 0.22 for v in hsl_sat]
            hsl_lum = [v * 0.22 for v in hsl_lum]

    exposure = round(raw_ev, 2)

    # ==================== 4. 实时中文场馆识别与质量反馈标签 ====================
    prefix_tag = f'自动识别：{scene_name}' if auto_detected else f'场馆模式：{scene_name}'
    if is_graded_jpg:
        tags.append(f'{prefix_tag}（成片已达标·微幅护色）')
    else:
        if venue == 'youth_theater':
            tags.append(f'{prefix_tag} · 去黄净肤护暗席')
        elif venue == 'lecture_hall':
            tags.append(f'{prefix_tag} · 清透净白稳西装')
        elif venue == 'gymnasium':
            tags.append(f'{prefix_tag} · 去青绿强反差')
        else:
            tags.append(prefix_tag)

        if exposure >= 0.16:
            tags.append(f'提亮 {exposure:+.2f}EV')
        elif exposure <= -0.16:
            tags.append(f'高光收敛 {exposure:+.2f}EV')
        elif highlights <= -26.0 and (bright_ratio > 0.03 or p98 > 0.84):
            tags.append('大屏/射灯高光保护')

    lnr, cnr = iso_default_denoise(iso_val)
    if iso_val >= 3200:
        tags.append(f'ISO {iso_val} 高感净噪')

    px = np.r_[0.0, x_feat[:9], 1.0].astype(np.float32)
    py = np.r_[0.0, tone, 1.0].astype(np.float32)
    keep = np.r_[True, (np.diff(px)[:9] > 0.005) & (px[1:-1] < 0.995), True]

    return {
        'matched_scene': matched_scene,
        'venue': venue,
        'scene_name': scene_name,
        'is_theater_stage': venue in ('youth_theater', 'gymnasium'),
        'x_feat': x_feat,
        'lrc_params': lrc_params,
        'temp': round(temp, 1),
        'tint': round(tint, 1),
        'exposure': exposure,
        'contrast': round(contrast, 1),
        'highlights': round(highlights, 1),
        'shadows': round(shadows, 1),
        'whites': round(whites, 1),
        'blacks': round(blacks, 1),
        'clarity': round(clarity, 1),
        'dehaze': 0.0,
        'vibrance': round(vibrance, 1),
        'saturation': round(saturation, 1),
        'luma_nr': lnr,
        'color_nr': cnr,
        'hsl_hue': tuple(round(v, 1) for v in hsl_hue),
        'hsl_sat': tuple(round(v, 1) for v in hsl_sat),
        'hsl_lum': tuple(round(v, 1) for v in hsl_lum),
        'tone_blend': 0.0,
        'tone_px': px[keep],
        'tone_py': py[keep],
        'tags': tags,
    }
