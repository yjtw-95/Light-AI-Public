"""自动透视校正（Upright）、3D 单应性变换、零黑边约束裁剪与镜头几何补偿模块。

对标 Adobe Lightroom Classic Transform / Upright 自动透视面板：
1. detect_upright: 主导直线检测、正交水平/垂直灭点聚类、置信度门控与安全回退
2. build_homography: 虚拟相机 3D 旋转（Roll / Pitch / Yaw）+ 重居中尺度保持单应性矩阵
3. compute_valid_crop_rect: 半平面解析裁剪 + 二分求解凸四边形最大内接无黑边矩形
4. apply_geometry: 单次重采样极速几何变换与镜头暗角/畸变补偿管线
"""
from __future__ import annotations

import math
import sys
import cv2
import numpy as np

# 确保与已加载的 edit_state 模块共享同一类定义单例，同时兼容项目根目录或 src 目录导入
if 'src.edit_state' in sys.modules:
    from src.edit_state import EditParams, UprightEstimate, CROP_ASPECTS, UPRIGHT_MODES
elif 'edit_state' in sys.modules:
    from edit_state import EditParams, UprightEstimate, CROP_ASPECTS, UPRIGHT_MODES
else:
    try:
        from .edit_state import EditParams, UprightEstimate, CROP_ASPECTS, UPRIGHT_MODES
    except ImportError:
        try:
            from src.edit_state import EditParams, UprightEstimate, CROP_ASPECTS, UPRIGHT_MODES
        except ImportError:
            from edit_state import EditParams, UprightEstimate, CROP_ASPECTS, UPRIGHT_MODES

__all__ = [
    'detect_upright',
    'build_homography',
    'compute_valid_crop_rect',
    'apply_geometry',
]

# 虚拟相机等效焦距比例与滑块角度映射系数（与 LrC Transform 量纲对齐）
_FOCAL_RATIO = 0.9
_PITCH_DEG_PER_UNIT = 0.19   # persp_v in [-100, +100] -> 约 [-19°, +19°]（对标 ±18°，负值拉宽顶部校正仰拍）
_YAW_DEG_PER_UNIT = 0.15     # persp_h in [-100, +100] -> [-15°, +15°]（负值拉宽左侧）


def _to_gray_768(img_srgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    """将输入 float32(0..1) 或 uint8(0..255) 图像缩放到长边约 768px 的 uint8 灰度图。"""
    if img_srgb is None or img_srgb.size == 0:
        return np.zeros((64, 64), dtype=np.uint8), 64, 64

    h, w = img_srgb.shape[:2]
    max_side = max(h, w)
    if max_side > 768:
        scale = 768.0 / float(max_side)
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small = cv2.resize(img_srgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        small = img_srgb

    if small.ndim == 3 and small.shape[2] >= 3:
        # 标准 sRGB 亮度权重 (R, G, B)
        if small.dtype == np.uint8:
            gray = cv2.cvtColor(small[:, :, :3], cv2.COLOR_RGB2GRAY)
        else:
            f = small[:, :, :3].astype(np.float32, copy=False)
            if small.dtype == np.uint16:
                f = f * np.float32(1.0 / 65535.0)
            g = f[:, :, 0] * np.float32(0.299) + f[:, :, 1] * np.float32(0.587) + f[:, :, 2] * np.float32(0.114)
            gray = np.clip(g * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    else:
        if small.dtype == np.uint8:
            gray = small.copy()
        else:
            g = small.astype(np.float32, copy=False)
            if small.dtype == np.uint16:
                g = g * np.float32(1.0 / 65535.0)
            gray = np.clip(g * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)

    return gray, sw, sh


def _merge_collinear_segments(segs: np.ndarray, diag: float) -> np.ndarray:
    """合并近似共线且相邻的断续直线段，增强被遮挡建筑边缘/大屏边框，同时拒绝弯曲圆弧。"""
    n = len(segs)
    if n <= 1 or n > 260:
        return segs

    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lengths = np.hypot(dx, dy)
    keep = lengths > 1e-3
    if not np.all(keep):
        segs = segs[keep]
        dx = dx[keep]
        dy = dy[keep]
        lengths = lengths[keep]
        n = len(segs)
        if n <= 1:
            return segs

    # 归一化无向角度到 [-90, 90) 度
    ux = dx / lengths
    uy = dy / lengths
    flip = (ux < 0.0) | ((np.abs(ux) < 1e-6) & (uy < 0.0))
    # 规范端点顺序使得向量指向右半平面
    s_norm = segs.copy()
    s_norm[flip, 0], s_norm[flip, 2] = segs[flip, 2], segs[flip, 0]
    s_norm[flip, 1], s_norm[flip, 3] = segs[flip, 3], segs[flip, 1]
    ux = np.where(flip, -ux, ux)
    uy = np.where(flip, -uy, uy)
    angles = np.degrees(np.arctan2(uy, ux))

    order = np.argsort(angles)
    s_norm = s_norm[order]
    ux = ux[order]
    uy = uy[order]
    angles = angles[order]

    max_gap = max(14.0, 0.028 * diag)
    max_perp = 2.4
    ang_tol = 1.25

    used = [False] * n
    merged: list[list[float]] = []

    for i in range(n):
        if used[i]:
            continue
        x1, y1, x2, y2 = float(s_norm[i, 0]), float(s_norm[i, 1]), float(s_norm[i, 2]), float(s_norm[i, 3])
        cux, cuy = float(ux[i]), float(uy[i])
        cang = float(angles[i])
        used[i] = True

        # 沿当前直线方向的一维投影区间 [t_min, t_max]
        t1 = 0.0
        t2 = (x2 - x1) * cux + (y2 - y1) * cuy
        t_min, t_max = (t1, t2) if t1 <= t2 else (t2, t1)

        for j in range(i + 1, n):
            if used[j]:
                continue
            if angles[j] - cang > ang_tol:
                break
            jx1, jy1, jx2, jy2 = float(s_norm[j, 0]), float(s_norm[j, 1]), float(s_norm[j, 2]), float(s_norm[j, 3])
            # 两个端点到基准线的垂直距离均必须很小（圆弧折线在此被拒绝）
            p1 = abs((jx1 - x1) * (-cuy) + (jy1 - y1) * cux)
            p2 = abs((jx2 - x1) * (-cuy) + (jy2 - y1) * cux)
            if max(p1, p2) > max_perp:
                continue
            jt1 = (jx1 - x1) * cux + (jy1 - y1) * cuy
            jt2 = (jx2 - x1) * cux + (jy2 - y1) * cuy
            j_lo, j_hi = (jt1, jt2) if jt1 <= jt2 else (jt2, jt1)
            # 检查沿线间隙不过大，且不与已有区间完全重叠（排除平行双边框）
            gap = max(j_lo - t_max, t_min - j_hi)
            overlap = min(t_max, j_hi) - max(t_min, j_lo)
            if gap <= max_gap and overlap < 0.35 * min(t_max - t_min, j_hi - j_lo):
                t_min = min(t_min, j_lo)
                t_max = max(t_max, j_hi)
                used[j] = True
                # 微调更新主方向
                nx1 = x1 + t_min * cux
                ny1 = y1 + t_min * cuy
                nx2 = x1 + t_max * cux
                ny2 = y1 + t_max * cuy
                nl = math.hypot(nx2 - nx1, ny2 - ny1)
                if nl > 1e-3:
                    x1, y1, x2, y2 = nx1, ny1, nx2, ny2
                    cux = (x2 - x1) / nl
                    cuy = (y2 - y1) / nl
                    t_min, t_max = 0.0, nl

        merged.append([
            x1 + t_min * cux,
            y1 + t_min * cuy,
            x1 + t_max * cux,
            y1 + t_max * cuy,
        ])

    return np.asarray(merged, dtype=np.float32)


def _extract_dominant_lines(gray: np.ndarray) -> np.ndarray:
    """提取画面主导直线段，优先使用亚像素 LSD，兼容回退或补充 Canny + HoughLinesP。"""
    sh, sw = gray.shape[:2]
    diag = math.hypot(sw, sh)
    blur = cv2.GaussianBlur(gray, (3, 3), 0.75)

    raw_segs: np.ndarray | None = None
    if hasattr(cv2, 'createLineSegmentDetector'):
        try:
            lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
            detected = lsd.detect(blur)
            if detected is not None and detected[0] is not None and len(detected[0]) > 0:
                raw_segs = detected[0].reshape(-1, 4).astype(np.float32)
        except cv2.error:
            raw_segs = None

    pre_min_len = max(16.0, 0.025 * diag)
    if raw_segs is not None and len(raw_segs) > 0:
        lens = np.hypot(raw_segs[:, 2] - raw_segs[:, 0], raw_segs[:, 3] - raw_segs[:, 1])
        raw_segs = raw_segs[lens >= pre_min_len]

    # 若 LSD 不可用或检出过少（如低对比度朦胧地平线），使用自适应梯度 Canny + HoughLinesP
    if raw_segs is None or len(raw_segs) < 2:
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        p90 = float(np.percentile(mag, 90.0))
        # 纯平滑渐变/极低梯度场绝不强行放大噪声提线
        if p90 >= 18.0:
            med = float(np.median(blur))
            low_t = int(max(24.0, min(90.0, 0.66 * med)))
            high_t = int(max(low_t * 2.0, min(220.0, 1.33 * med)))
            edges = cv2.Canny(blur, low_t, high_t, apertureSize=3, L2gradient=True)
            hlines = cv2.HoughLinesP(
                edges,
                rho=1.0,
                theta=np.pi / 720.0,
                threshold=max(28, int(0.045 * diag)),
                minLineLength=max(26.0, 0.05 * diag),
                maxLineGap=max(10.0, 0.02 * diag),
            )
            if hlines is not None and len(hlines) > 0:
                h_segs = hlines.reshape(-1, 4).astype(np.float32)
                raw_segs = h_segs if (raw_segs is None or len(raw_segs) == 0) else np.vstack([raw_segs, h_segs])

    if raw_segs is None or len(raw_segs) == 0:
        return np.empty((0, 4), dtype=np.float32)

    # 剔除紧贴图像四边 2px 的画框伪边界线
    margin_b = 2.0
    on_top = (raw_segs[:, 1] < margin_b) & (raw_segs[:, 3] < margin_b)
    on_bot = (raw_segs[:, 1] > sh - margin_b) & (raw_segs[:, 3] > sh - margin_b)
    on_lft = (raw_segs[:, 0] < margin_b) & (raw_segs[:, 2] < margin_b)
    on_rgt = (raw_segs[:, 0] > sw - margin_b) & (raw_segs[:, 2] > sw - margin_b)
    valid = ~(on_top | on_bot | on_lft | on_rgt)
    raw_segs = raw_segs[valid]
    if len(raw_segs) == 0:
        return np.empty((0, 4), dtype=np.float32)

    merged = _merge_collinear_segments(raw_segs, diag)
    # 过滤短纹理噪点与圆弧折线碎片
    min_len = max(26.0, 0.052 * diag)
    final_lens = np.hypot(merged[:, 2] - merged[:, 0], merged[:, 3] - merged[:, 1])
    return merged[final_lens >= min_len]


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """一维精确加权中位数。"""
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    idx = np.argsort(values)
    v_s = values[idx]
    w_s = np.maximum(weights[idx], 1e-12)
    cum = np.cumsum(w_s)
    half = 0.5 * float(cum[-1])
    pos = int(np.searchsorted(cum, half))
    pos = min(max(pos, 0), len(v_s) - 1)
    if pos > 0 and abs(cum[pos - 1] - half) < 1e-9:
        return float(0.5 * (v_s[pos - 1] + v_s[pos]))
    return float(v_s[pos])


def _ransac_1d_mode(
    values: np.ndarray,
    weights: np.ndarray,
    bandwidth: float,
    inlier_tol: float,
) -> tuple[float, np.ndarray]:
    """一维Epanechnikov核密度RANSAC主峰检测 + 加权中位数/内点重拟合。"""
    n = len(values)
    if n == 0:
        return 0.0, np.zeros(0, dtype=bool)
    if n == 1:
        return float(values[0]), np.ones(1, dtype=bool)

    # 以所有观测点及其中点为候选核中心，寻找最大加权支持度
    diff = np.abs(values[:, None] - values[None, :]) / max(bandwidth, 1e-6)
    kernel = np.maximum(0.0, 1.0 - diff * diff)
    scores = (kernel * weights[None, :]).sum(axis=1)
    best_idx = int(np.argmax(scores))
    center = float(values[best_idx])

    inliers = np.abs(values - center) <= inlier_tol
    if not np.any(inliers):
        inliers[best_idx] = True

    med = _weighted_median(values[inliers], weights[inliers])
    # 二次围绕中位数收敛内点并做 Tukey 双权精化，兼顾对称均值精度与抗离群点能力
    inliers = np.abs(values - med) <= inlier_tol
    if not np.any(inliers):
        return med, np.abs(values - center) <= inlier_tol

    v_in = values[inliers]
    w_in = weights[inliers]
    u = (v_in - med) / max(inlier_tol, 1e-6)
    tukey = w_in * np.square(np.maximum(0.0, 1.0 - u * u))
    if float(tukey.sum()) > 1e-9:
        refined = float(np.sum(v_in * tukey) / np.sum(tukey))
    else:
        refined = med
    return refined, inliers


def detect_upright(img_srgb: np.ndarray, mode: str = 'auto') -> UprightEstimate:
    """检测画面主导水平线与垂直透视收敛，返回自动校正估算参数与中文状态提示。"""
    valid_modes = {m[0] for m in UPRIGHT_MODES}
    if mode not in valid_modes:
        mode = 'auto'
    if mode == 'off':
        return UprightEstimate(applied_mode='off', status_msg='')

    gray, sw, sh = _to_gray_768(img_srgb)
    diag = math.hypot(sw, sh)
    cx = sw * 0.5
    cy = sh * 0.5
    focal = _FOCAL_RATIO * float(max(sw, sh))

    segs = _extract_dominant_lines(gray)
    if len(segs) == 0:
        msg = (
            '未检测到可靠水平/垂直基准线，已保持原构图'
            if mode == 'level'
            else '未检测到可靠透视直线，已保持原构图'
        )
        return UprightEstimate(0.0, 0.0, 0.0, 0.0, 'off', msg)

    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lengths = np.hypot(dx, dy)

    # 1. 划分近水平线簇 (|theta| <= 16°) 与近垂直线簇 (|dev| <= 22°)
    # 近水平：保证从左向右 (hx2 >= hx1)
    h_swap = dx < 0.0
    hx1 = np.where(h_swap, segs[:, 2], segs[:, 0])
    hy1 = np.where(h_swap, segs[:, 3], segs[:, 1])
    hx2 = np.where(h_swap, segs[:, 0], segs[:, 2])
    hy2 = np.where(h_swap, segs[:, 1], segs[:, 3])
    h_theta = np.degrees(np.arctan2(hy2 - hy1, np.maximum(hx2 - hx1, 1e-6)))
    h_mask = np.abs(h_theta) <= 16.0

    # 近垂直：保证从上向下 (vy2 >= vy1)
    v_swap = dy < 0.0
    vx1 = np.where(v_swap, segs[:, 2], segs[:, 0])
    vy1 = np.where(v_swap, segs[:, 3], segs[:, 1])
    vx2 = np.where(v_swap, segs[:, 0], segs[:, 2])
    vy2 = np.where(v_swap, segs[:, 1], segs[:, 3])
    v_dev = np.degrees(np.arctan2(vx2 - vx1, np.maximum(vy2 - vy1, 1e-6)))
    v_mask = np.abs(v_dev) <= 22.0

    # 2. 估算整体水平拉正角 rotate_deg
    # 图像中顺时针倾斜 +alpha 的水平线 (h_theta = +alpha) 需要逆时针旋转 rotate_deg = -alpha 拉正；
    # 图像中顺时针倾斜 +alpha 的垂直线 (v_dev = -alpha) 需要旋转 rotate_deg = +v_dev = -alpha 拉正。
    rot_h = 0.0
    r_conf_h = 0.0
    h_len_in = 0.0

    if np.any(h_mask):
        cand_rh = -h_theta[h_mask]
        l_h = lengths[h_mask]
        w_h = np.square(l_h)
        rot_h_est, in_h = _ransac_1d_mode(cand_rh, w_h, bandwidth=1.8, inlier_tol=2.2)

        # 若同时存在上下分布的水平线且含轻微侧拍收敛，检查关于中线 v=0 的对称平衡
        if np.count_nonzero(in_h) >= 2:
            hy_mid = 0.5 * (hy1[h_mask][in_h] + hy2[h_mask][in_h])
            v_norm = (hy_mid - cy) / focal
            top_m = v_norm < -0.05
            bot_m = v_norm > 0.05
            if np.any(top_m) and np.any(bot_m):
                r_top = _weighted_median(cand_rh[in_h][top_m], w_h[in_h][top_m])
                r_bot = _weighted_median(cand_rh[in_h][bot_m], w_h[in_h][bot_m])
                v_top = _weighted_median(v_norm[top_m], w_h[in_h][top_m])
                v_bot = _weighted_median(v_norm[bot_m], w_h[in_h][bot_m])
                if abs(v_bot - v_top) > 0.08 and abs(r_top - r_bot) < 6.0:
                    # 线性插值到 v_norm = 0 处消除侧拍水平收敛对水平基准的偏置
                    rot_h_est = float(r_top + (0.0 - v_top) * (r_bot - r_top) / (v_bot - v_top))

        h_len_in = float(np.sum(l_h[in_h]))
        max_lh = float(np.max(l_h[in_h])) if np.any(in_h) else 0.0
        cons_h = float(np.sum(w_h[in_h]) / (np.sum(w_h) + 1e-6))
        # 主导长直线门控：防止零碎短折线累加虚高置信度
        lead_factor = min(1.0, max_lh / (0.085 * diag))
        len_factor = min(1.0, h_len_in / (0.34 * diag))
        # 若角度过大(>9.5°)往往是建筑斜屋顶而非手歪，衰减旋转置信度
        tilt_decay = 1.0 if abs(rot_h_est) <= 8.5 else max(0.0, 1.0 - (abs(rot_h_est) - 8.5) / 4.5)
        r_conf_h = float(np.clip(len_factor * (0.3 + 0.7 * cons_h) * lead_factor * tilt_decay, 0.0, 1.0))
        rot_h = rot_h_est

    # 从垂直线簇辅助估算整体旋转（解耦左右对称梯形透视：拟合 m_v = a + k_v * u_mid 在 u_mid=0 处的截距 a）
    rot_v = 0.0
    r_conf_v = 0.0
    if np.any(v_mask):
        l_v = lengths[v_mask]
        w_v = np.square(l_v)
        mv_raw = (vx2[v_mask] - vx1[v_mask]) / np.maximum(vy2[v_mask] - vy1[v_mask], 1e-6)
        vx_c = 0.5 * (vx1[v_mask] + vx2[v_mask])
        vy_c = 0.5 * (vy1[v_mask] + vy2[v_mask])
        vx_mid = vx_c + mv_raw * (cy - vy_c)
        u_raw = (vx_mid - cx) / focal

        lft_m = u_raw < -0.05
        rgt_m = u_raw > 0.05
        if np.any(lft_m) and np.any(rgt_m):
            m_lft = _weighted_median(mv_raw[lft_m], w_v[lft_m])
            m_rgt = _weighted_median(mv_raw[rgt_m], w_v[rgt_m])
            u_lft = _weighted_median(u_raw[lft_m], w_v[lft_m])
            u_rgt = _weighted_median(u_raw[rgt_m], w_v[rgt_m])
            kv_init = (m_rgt - m_lft) / max(u_rgt - u_lft, 0.1)
            a_vals = np.degrees(np.arctan(mv_raw - kv_init * u_raw))
            rot_v_est, in_vr = _ransac_1d_mode(a_vals, w_v, bandwidth=1.8, inlier_tol=2.2)
            v_len_in = float(np.sum(l_v[in_vr]))
            max_lv = float(np.max(l_v[in_vr])) if np.any(in_vr) else 0.0
            cons_v = float(np.sum(w_v[in_vr]) / (np.sum(w_v) + 1e-6))
            lead_f = min(1.0, max_lv / (0.09 * diag))
            tilt_d = 1.0 if abs(rot_v_est) <= 8.5 else max(0.0, 1.0 - (abs(rot_v_est) - 8.5) / 4.5)
            r_conf_v = float(np.clip(min(1.0, v_len_in / (0.45 * diag)) * (0.3 + 0.7 * cons_v) * lead_f * tilt_d, 0.0, 1.0))
            rot_v = rot_v_est
        else:
            # 单侧平行垂直线：仅当角度高度一致（无透视发散）时才提供弱旋转参考
            cand_rv = v_dev[v_mask]
            rot_v_est, in_vr = _ransac_1d_mode(cand_rv, w_v, bandwidth=1.2, inlier_tol=1.5)
            if np.count_nonzero(in_vr) >= 2 and float(np.std(cand_rv[in_vr])) < 0.85:
                v_len_in = float(np.sum(l_v[in_vr]))
                max_lv = float(np.max(l_v[in_vr]))
                tilt_d = 1.0 if abs(rot_v_est) <= 8.5 else 0.0
                r_conf_v = float(np.clip(0.75 * min(1.0, v_len_in / (0.45 * diag)) * min(1.0, max_lv / (0.10 * diag)) * tilt_d, 0.0, 1.0))
                rot_v = rot_v_est

    # 融合水平与垂直方向的整体旋转角（近水平线不受仰拍 Pitch 影响，权重优先）
    if r_conf_h >= 0.25 and r_conf_v >= 0.25 and abs(rot_h - rot_v) <= 1.8:
        wh_f = r_conf_h * 1.5
        wv_f = r_conf_v * 0.8
        raw_rotate = (rot_h * wh_f + rot_v * wv_f) / (wh_f + wv_f)
        r_conf = float(min(1.0, max(r_conf_h, r_conf_v) + 0.12))
    elif r_conf_h >= r_conf_v * 0.75 and r_conf_h > 0.05:
        raw_rotate = rot_h
        r_conf = r_conf_h
    else:
        raw_rotate = rot_v
        r_conf = r_conf_v

    rotate_deg = float(np.clip(raw_rotate, -7.5, 7.5)) if r_conf >= 0.15 else 0.0

    # 3. 扣除整体旋转 rotate_deg 后，精确估算垂直透视 persp_v 与水平透视 persp_h
    rad = math.radians(rotate_deg)
    cos_r = math.cos(rad)
    sin_r = math.sin(rad)

    def _rot_pts(px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx_c = px - cx
        dy_c = py - cy
        return cx + cos_r * dx_c - sin_r * dy_c, cy + sin_r * dx_c + cos_r * dy_c

    # 3a. 垂直透视收敛分析 (Pitch): 在拉正坐标系下 m_v = dx'/dy' = u_mid * tan(phi)
    persp_v = 0.0
    v_conf = 0.0
    if np.any(v_mask):
        rvx1, rvy1 = _rot_pts(vx1[v_mask], vy1[v_mask])
        rvx2, rvy2 = _rot_pts(vx2[v_mask], vy2[v_mask])
        # 确保从上到下
        swp = rvy2 < rvy1
        x_top = np.where(swp, rvx2, rvx1)
        y_top = np.where(swp, rvy2, rvy1)
        x_bot = np.where(swp, rvx1, rvx2)
        y_bot = np.where(swp, rvy1, rvy2)

        dvy = y_bot - y_top
        dvx = x_bot - x_top
        l_vr = lengths[v_mask]
        still_v = (dvy > np.abs(dvx) * 1.8) & (dvy > 12.0)

        if np.any(still_v):
            mv = dvx[still_v] / dvy[still_v]
            xc = 0.5 * (x_top[still_v] + x_bot[still_v])
            yc = 0.5 * (y_top[still_v] + y_bot[still_v])
            x_mid = xc + mv * (cy - yc)
            u_mid = (x_mid - cx) / focal
            lv_sub = l_vr[still_v]

            # 排除靠近中轴线 (|u_mid| < 0.06) 的对垂直透视不敏感线段
            off_axis = np.abs(u_mid) >= 0.06
            if np.any(off_axis):
                kv_obs = mv[off_axis] / u_mid[off_axis]
                u_oa = u_mid[off_axis]
                l_oa = lv_sub[off_axis]
                # 杠杆臂越远、线段越长，透视斜率信噪比越高
                w_kv = np.square(l_oa) * np.abs(u_oa)

                # 过滤明显物理越界的极端斜线 (|tan(phi)| <= tan(22°) ≈ 0.404)
                plausible = np.abs(kv_obs) <= 0.45
                if np.any(plausible):
                    kv_p = kv_obs[plausible]
                    u_p = u_oa[plausible]
                    l_p = l_oa[plausible]
                    w_p = w_kv[plausible]

                    kv_est, in_kv = _ransac_1d_mode(kv_p, w_p, bandwidth=0.042, inlier_tol=0.052)
                    phi_deg = math.degrees(math.atan(kv_est))
                    raw_pv = -phi_deg / _PITCH_DEG_PER_UNIT
                    persp_v = float(np.clip(raw_pv, -45.0, 45.0))

                    # 严格检验左右半区对称梯形收敛支撑，防止单侧斜杆或人物手臂误触发透视
                    u_in = u_p[in_kv]
                    l_in = l_p[in_kv]
                    has_left = bool(np.any(u_in < -0.06))
                    has_right = bool(np.any(u_in > 0.06))
                    u_span = float(np.max(u_in) - np.min(u_in)) if len(u_in) >= 2 else 0.0

                    if has_left and has_right:
                        len_l = float(np.sum(l_in[u_in < -0.06]))
                        len_r = float(np.sum(l_in[u_in > 0.06]))
                        balance = min(len_l, len_r) / max(len_l, len_r, 1e-6)
                        bilateral = 0.72 + 0.28 * min(1.0, balance * 2.5)
                    elif len(u_in) >= 3 and u_span >= 0.25:
                        bilateral = 0.55
                    else:
                        # 单侧孤立斜线在 auto 模式下必须压低置信度至 < 0.35
                        bilateral = 0.22

                    sum_l_in = float(np.sum(l_in))
                    max_l_in = float(np.max(l_in)) if len(l_in) > 0 else 0.0
                    cons_kv = float(np.sum(w_p[in_kv]) / (np.sum(w_kv) + 1e-6))
                    len_sc = min(1.0, sum_l_in / (0.42 * diag))
                    lead_sc = min(1.0, max_l_in / (0.09 * diag))
                    v_conf = float(np.clip(len_sc * (0.30 + 0.70 * cons_kv) * lead_sc * bilateral, 0.0, 1.0))

    # 3b. 水平透视收敛分析 (Yaw): 在拉正坐标系下 m_h = dy'/dx' = -v_mid * tan(psi)
    persp_h = 0.0
    h_conf = 0.0
    if mode == 'full' and np.any(h_mask):
        rhx1, rhy1 = _rot_pts(hx1[h_mask], hy1[h_mask])
        rhx2, rhy2 = _rot_pts(hx2[h_mask], hy2[h_mask])
        swp_h = rhx2 < rhx1
        x_lft = np.where(swp_h, rhx2, rhx1)
        y_lft = np.where(swp_h, rhy2, rhy1)
        x_rgt = np.where(swp_h, rhx1, rhx2)
        y_rgt = np.where(swp_h, rhy1, rhy2)

        dhx = x_rgt - x_lft
        dhy = y_rgt - y_lft
        l_hr = lengths[h_mask]
        still_h = (dhx > np.abs(dhy) * 2.0) & (dhx > 12.0)

        if np.any(still_h):
            mh = dhy[still_h] / dhx[still_h]
            xc_h = 0.5 * (x_lft[still_h] + x_rgt[still_h])
            yc_h = 0.5 * (y_lft[still_h] + y_rgt[still_h])
            y_mid = yc_h + mh * (cx - xc_h)
            v_mid = (y_mid - cy) / focal
            lh_sub = l_hr[still_h]

            off_h = np.abs(v_mid) >= 0.06
            if np.any(off_h):
                kh_obs = -mh[off_h] / v_mid[off_h]
                v_oa = v_mid[off_h]
                lh_oa = lh_sub[off_h]
                w_kh = np.square(lh_oa) * np.abs(v_oa)

                plaus_h = np.abs(kh_obs) <= 0.36
                if np.any(plaus_h):
                    kh_p = kh_obs[plaus_h]
                    v_p = v_oa[plaus_h]
                    lh_p = lh_oa[plaus_h]
                    wh_p = w_kh[plaus_h]

                    kh_est, in_kh = _ransac_1d_mode(kh_p, wh_p, bandwidth=0.04, inlier_tol=0.05)
                    psi_deg = math.degrees(math.atan(kh_est))
                    persp_h = float(np.clip(psi_deg / _YAW_DEG_PER_UNIT, -30.0, 30.0))

                    v_in = v_p[in_kh]
                    lh_in = lh_p[in_kh]
                    has_top = bool(np.any(v_in < -0.06))
                    has_bot = bool(np.any(v_in > 0.06))
                    bi_h = 1.0 if (has_top and has_bot) else 0.25
                    sum_lh = float(np.sum(lh_in))
                    max_lh_in = float(np.max(lh_in)) if len(lh_in) > 0 else 0.0
                    cons_kh = float(np.sum(wh_p[in_kh]) / (np.sum(w_kh) + 1e-6))
                    h_conf = float(np.clip(
                        min(1.0, sum_lh / (0.42 * diag))
                        * (0.30 + 0.70 * cons_kh)
                        * min(1.0, max_lh_in / (0.09 * diag))
                        * bi_h,
                        0.0,
                        1.0,
                    ))

    # 4. 按模式门控与安全回退
    if mode == 'auto':
        if v_conf >= 0.35 and abs(persp_v) >= 1.5:
            out_rot = rotate_deg if (r_conf >= 0.20 and abs(rotate_deg) >= 0.1) else 0.0
            conf = float(max(v_conf, r_conf))
            return UprightEstimate(
                rotate_deg=round(out_rot, 3),
                persp_v=round(persp_v, 2),
                persp_h=0.0,
                confidence=round(conf, 3),
                applied_mode='vertical',
                status_msg=f'透视与倾斜已自动校正（旋转 {out_rot:+.1f}°，垂直 {persp_v:+.0f}）',
            )
        if r_conf >= 0.28 and abs(rotate_deg) >= 0.2:
            return UprightEstimate(
                rotate_deg=round(rotate_deg, 3),
                persp_v=0.0,
                persp_h=0.0,
                confidence=round(r_conf, 3),
                applied_mode='level',
                status_msg=f'倾斜已自动拉正（{rotate_deg:+.1f}°）',
            )
        if r_conf >= 0.28 and abs(rotate_deg) < 0.2:
            return UprightEstimate(
                rotate_deg=0.0,
                persp_v=0.0,
                persp_h=0.0,
                confidence=round(r_conf, 3),
                applied_mode='off',
                status_msg='画面水平与垂直已端正',
            )
        return UprightEstimate(
            rotate_deg=0.0,
            persp_v=0.0,
            persp_h=0.0,
            confidence=round(float(max(r_conf, v_conf)), 3),
            applied_mode='off',
            status_msg='未检测到可靠透视直线，已保持原构图',
        )

    if mode == 'level':
        if r_conf < 0.18:
            return UprightEstimate(
                rotate_deg=0.0,
                persp_v=0.0,
                persp_h=0.0,
                confidence=round(r_conf, 3),
                applied_mode='off',
                status_msg='未检测到可靠水平/垂直基准线，已保持原构图',
            )
        if abs(rotate_deg) < 0.15:
            return UprightEstimate(
                rotate_deg=0.0,
                persp_v=0.0,
                persp_h=0.0,
                confidence=round(r_conf, 3),
                applied_mode='level',
                status_msg='画面水平已端正',
            )
        return UprightEstimate(
            rotate_deg=round(rotate_deg, 3),
            persp_v=0.0,
            persp_h=0.0,
            confidence=round(r_conf, 3),
            applied_mode='level',
            status_msg=f'水平已拉正（{rotate_deg:+.1f}°）',
        )

    if mode == 'vertical':
        if r_conf < 0.18 and v_conf < 0.20:
            return UprightEstimate(
                rotate_deg=0.0,
                persp_v=0.0,
                persp_h=0.0,
                confidence=round(float(max(r_conf, v_conf)), 3),
                applied_mode='off',
                status_msg='未检测到可靠透视直线，已保持原构图',
            )
        out_rot = rotate_deg if r_conf >= 0.18 else 0.0
        out_pv = persp_v if v_conf >= 0.20 else 0.0
        return UprightEstimate(
            rotate_deg=round(out_rot, 3),
            persp_v=round(out_pv, 2),
            persp_h=0.0,
            confidence=round(float(max(r_conf, v_conf)), 3),
            applied_mode='vertical',
            status_msg=f'水平与垂直透视已校正（旋转 {out_rot:+.1f}°，垂直 {out_pv:+.0f}）',
        )

    # mode == 'full'
    if r_conf < 0.18 and v_conf < 0.20 and h_conf < 0.22:
        return UprightEstimate(
            rotate_deg=0.0,
            persp_v=0.0,
            persp_h=0.0,
            confidence=round(float(max(r_conf, v_conf, h_conf)), 3),
            applied_mode='off',
            status_msg='未检测到可靠透视直线，已保持原构图',
        )
    out_rot = rotate_deg if r_conf >= 0.18 else 0.0
    out_pv = persp_v if v_conf >= 0.20 else 0.0
    out_ph = persp_h if h_conf >= 0.22 else 0.0
    return UprightEstimate(
        rotate_deg=round(out_rot, 3),
        persp_v=round(out_pv, 2),
        persp_h=round(out_ph, 2),
        confidence=round(float(max(r_conf, v_conf, h_conf)), 3),
        applied_mode='full',
        status_msg=f'全透视已校正（旋转 {out_rot:+.1f}°，垂直 {out_pv:+.0f}，水平 {out_ph:+.0f}）',
    )


def build_homography(
    w: int,
    h: int,
    rotate_deg: float,
    persp_v: float,
    persp_h: float,
    scale_pct: float = 100.0,
) -> np.ndarray:
    """围绕图像中心构建虚拟相机 3D 旋转与缩放的 3×3 单应性矩阵 H（源坐标 -> 校正后平面坐标）。

    默认参数 (0, 0, 0, 100.0) 下精确返回 np.eye(3)。
    """
    if (
        abs(rotate_deg) < 1e-9
        and abs(persp_v) < 1e-9
        and abs(persp_h) < 1e-9
        and abs(scale_pct - 100.0) < 1e-9
    ):
        return np.eye(3, dtype=np.float64)

    cx = w * 0.5
    cy = h * 0.5
    f = _FOCAL_RATIO * float(max(w, h, 1))

    # Roll (绕 Z 光轴旋转), Pitch (绕 X 轴俯仰), Yaw (绕 Y 轴偏航)
    gamma = math.radians(float(rotate_deg))
    phi = math.radians(-_PITCH_DEG_PER_UNIT * float(persp_v))
    psi = math.radians(_YAW_DEG_PER_UNIT * float(persp_h))

    cg, sg = math.cos(gamma), math.sin(gamma)
    cp, sp = math.cos(phi), math.sin(phi)
    cy_r, sy_r = math.cos(psi), math.sin(psi)

    R_z = np.array([
        [cg, -sg, 0.0],
        [sg,  cg, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    R_x = np.array([
        [1.0, 0.0, 0.0],
        [0.0,  cp, -sp],
        [0.0,  sp,  cp],
    ], dtype=np.float64)

    R_y = np.array([
        [ cy_r, 0.0, sy_r],
        [  0.0, 1.0,  0.0],
        [-sy_r, 0.0, cy_r],
    ], dtype=np.float64)

    # 先在原传感器平面做 Roll 拉正，再做 Pitch & Yaw 虚拟相机透视重投影
    R_3d = R_y @ R_x @ R_z

    # 将旋转后的主点射线重对齐回图像中心 (cx, cy)，并补偿主点深度避免整幅画面飞出视场
    r22 = float(R_3d[2, 2])
    if abs(r22) < 1e-6:
        r22 = 1e-6 if r22 >= 0.0 else -1e-6
    u0 = float(R_3d[0, 2]) / r22
    v0 = float(R_3d[1, 2]) / r22

    T_rec = np.array([
        [1.0, 0.0, -u0],
        [0.0, 1.0, -v0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    s_eff = (max(float(scale_pct), 1.0) / 100.0) * r22
    S_post = np.array([
        [s_eff,   0.0, 0.0],
        [  0.0, s_eff, 0.0],
        [  0.0,   0.0, 1.0],
    ], dtype=np.float64)

    K = np.array([
        [  f, 0.0,  cx],
        [0.0,   f,  cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    K_inv = np.array([
        [1.0 / f,     0.0, -cx / f],
        [    0.0, 1.0 / f, -cy / f],
        [    0.0,     0.0,     1.0],
    ], dtype=np.float64)

    H = K @ S_post @ T_rec @ R_3d @ K_inv
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def _clip_polygon_halfplane(
    poly: list[tuple[float, float]],
    nx: float,
    ny: float,
    c: float,
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman 单条半平面裁剪：保留满足 nx * x + ny * y >= c 的凸多边形部分。"""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    eps = -1e-9
    ax, ay = poly[-1]
    da = nx * ax + ny * ay - c
    for bx, by in poly:
        db = nx * bx + ny * by - c
        if db >= eps:
            if da < eps:
                denom = da - db
                t = da / denom if abs(denom) > 1e-15 else 0.0
                out.append((ax + t * (bx - ax), ay + t * (by - ay)))
            out.append((bx, by))
        elif da >= eps:
            denom = da - db
            t = da / denom if abs(denom) > 1e-15 else 0.0
            out.append((ax + t * (bx - ax), ay + t * (by - ay)))
        ax, ay, da = bx, by, db
    return out


def _closest_point_in_convex_poly(
    poly: list[tuple[float, float]],
    tx: float,
    ty: float,
) -> tuple[float, float]:
    """在非空凸多边形 poly 内寻找距离目标点 (tx, ty) 最近的解析投影点。"""
    n = len(poly)
    if n == 0:
        return tx, ty
    if n == 1:
        return poly[0]
    if n == 2:
        ax, ay = poly[0]
        bx, by = poly[1]
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 < 1e-15:
            return ax, ay
        t = max(0.0, min(1.0, ((tx - ax) * abx + (ty - ay) * aby) / l2))
        return ax + t * abx, ay + t * aby

    # 判断点是否已在凸多边形内部（叉积同号）
    pos_cross = 0
    neg_cross = 0
    ax, ay = poly[-1]
    for bx, by in poly:
        cr = (bx - ax) * (ty - ay) - (by - ay) * (tx - ax)
        if cr > 1e-9:
            pos_cross += 1
        elif cr < -1e-9:
            neg_cross += 1
        ax, ay = bx, by
    if pos_cross == 0 or neg_cross == 0:
        return tx, ty

    # 外部点到凸多边形最近点必在某条边线段上
    best_x, best_y = poly[0]
    best_d2 = float('inf')
    ax, ay = poly[-1]
    for bx, by in poly:
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 < 1e-15:
            px, py = ax, ay
        else:
            t = max(0.0, min(1.0, ((tx - ax) * abx + (ty - ay) * aby) / l2))
            px, py = ax + t * abx, ay + t * aby
        d2 = (px - tx) ** 2 + (py - ty) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_x, best_y = px, py
        ax, ay = bx, by
    return best_x, best_y


def _resolve_target_aspect(crop_aspect: str, w: int, h: int) -> float | None:
    """解析目标宽高比；'free' 返回 None，'original' 返回 w / h。"""
    entry = CROP_ASPECTS.get(crop_aspect)
    if entry is None or crop_aspect == 'original' or entry[1] is None:
        return float(w) / float(max(h, 1))
    val = float(entry[1])
    if crop_aspect == 'free' or val <= 0.0:
        return None
    return val


def _fit_aspect_in_box(
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
    aspect: float | None,
) -> tuple[float, float, float, float]:
    """在轴对齐矩形框内居中适配指定宽高比。"""
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    if aspect is None or aspect <= 0.0:
        return bx0, by0, bx0 + bw, by0 + bh
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    if bw / bh > aspect:
        nh = bh
        nw = nh * aspect
    else:
        nw = bw
        nh = nw / aspect
    return cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh


def _solve_max_inscribed_rect(
    halfplanes: list[tuple[float, float, float]],
    bbox: tuple[float, float, float, float],
    aspect: float,
    pref_cx: float,
    pref_cy: float,
) -> tuple[float, float, float, float] | None:
    """在凸半平面交集内部，二分求解宽高比为 aspect 的全局最大内接轴对齐矩形，并贴合期望中心。"""
    xmin, ymin, xmax, ymax = bbox
    if xmax <= xmin or ymax <= ymin:
        return None

    base_poly = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    # 先校验可行域本身是否非空
    feas0 = base_poly
    for nx, ny, c in halfplanes:
        feas0 = _clip_polygon_halfplane(feas0, nx, ny, c)
        if not feas0:
            return None

    b_hi = 0.5 * min((ymax - ymin), (xmax - xmin) / max(aspect, 1e-6))
    if b_hi <= 1e-6:
        return None

    b_lo = 0.0
    for _ in range(34):
        b_mid = 0.5 * (b_lo + b_hi)
        a_mid = aspect * b_mid
        poly = base_poly
        for nx, ny, c in halfplanes:
            c_shift = c + abs(nx) * a_mid + abs(ny) * b_mid
            poly = _clip_polygon_halfplane(poly, nx, ny, c_shift)
            if not poly:
                break
        if poly:
            b_lo = b_mid
        else:
            b_hi = b_mid

    if b_lo <= 1e-4:
        return None

    # 留极小数值裕量确保可行中心多边形非退化，投影到离用户期望中心最近的位置
    b_opt = b_lo * 0.9997
    a_opt = aspect * b_opt
    feas = base_poly
    for nx, ny, c in halfplanes:
        feas = _clip_polygon_halfplane(feas, nx, ny, c + abs(nx) * a_opt + abs(ny) * b_opt)

    if not feas:
        # 极端临界回退到可行域重心
        gx = sum(p[0] for p in feas0) / len(feas0)
        gy = sum(p[1] for p in feas0) / len(feas0)
        return gx - a_opt, gy - b_opt, gx + a_opt, gy + b_opt

    cx_opt, cy_opt = _closest_point_in_convex_poly(feas, pref_cx, pref_cy)
    return cx_opt - a_opt, cy_opt - b_opt, cx_opt + a_opt, cy_opt + b_opt


def compute_valid_crop_rect(
    w: int,
    h: int,
    H: np.ndarray,
    constrain_crop: bool,
    crop_aspect: str,
    crop_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """求解校正后坐标系下的裁剪矩形 (x0, y0, x1, y1)。

    当 constrain_crop=True 时，通过半平面解析裁剪 + 二分最大内接矩形，
    严格保证输出矩形 100% 位于变换后有效凸四边形 Q 内部（含双线性采样安全余量），
    实现四角与边缘 0 黑边/白边像素。
    """
    fw = float(max(w, 2))
    fh = float(max(h, 2))

    # 规范化用户 crop_box (0..1)
    bx0, by0, bx1, by1 = (float(crop_box[0]), float(crop_box[1]), float(crop_box[2]), float(crop_box[3]))
    bx0 = max(0.0, min(0.95, bx0))
    by0 = max(0.0, min(0.95, by0))
    bx1 = max(bx0 + 0.02, min(1.0, bx1))
    by1 = max(by0 + 0.02, min(1.0, by1))
    is_custom_box = (
        abs(bx0) > 1e-5
        or abs(by0) > 1e-5
        or abs(bx1 - 1.0) > 1e-5
        or abs(by1 - 1.0) > 1e-5
    )

    ux0, uy0, ux1, uy1 = bx0 * fw, by0 * fh, bx1 * fw, by1 * fh
    ucx = 0.5 * (ux0 + ux1)
    ucy = 0.5 * (uy0 + uy1)
    target_aspect = _resolve_target_aspect(crop_aspect, w, h)

    is_identity_H = bool(np.allclose(H, np.eye(3), atol=1e-6))

    # 未开启防黑边约束，或单应性矩阵本身就是严格单位阵时，直接在用户框内精确适配长宽比
    if not constrain_crop or is_identity_H:
        x0, y0, x1, y1 = _fit_aspect_in_box(ux0, uy0, ux1, uy1, target_aspect)
        return float(x0), float(y0), float(x1), float(y1)

    # 原图四角 [(0,0), (w,0), (w,h), (0,h)] 经 H 投影得到凸四边形 Q
    corners_src = np.array([
        [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]]
    ], dtype=np.float64)
    q_pts = cv2.perspectiveTransform(corners_src, H.astype(np.float64))[0]  # (4, 2)

    qx_mean = float(np.mean(q_pts[:, 0]))
    qy_mean = float(np.mean(q_pts[:, 1]))
    src_edge_lens = (fw, fh, fw, fh)

    # 构建凸四边形 Q 的 4 条向内安全收缩半平面 nx * x + ny * y >= c_i
    # 安全内缩余量同时覆盖：目标域 >= 1.5px 余量 + 源图 [0, w-1] 双线性插值边界 1.2px 余量
    min_dim = min(fw, fh)
    max_safe_margin = 0.22 * min_dim
    halfplanes_q: list[tuple[float, float, float]] = []

    for i in range(4):
        p0 = q_pts[i]
        p1 = q_pts[(i + 1) % 4]
        edx = float(p1[0] - p0[0])
        edy = float(p1[1] - p0[1])
        elen = math.hypot(edx, edy)
        if elen < 1e-9:
            continue
        nx = -edy / elen
        ny = edx / elen
        # 校验法向确实指向四边形重心内部
        if nx * (qx_mean - float(p0[0])) + ny * (qy_mean - float(p0[1])) < 0.0:
            nx, ny = -nx, -ny

        s_edge = elen / max(src_edge_lens[i], 1.0)
        # 右边(i=1)与底边(i=2)在 [0, w] 坐标下距最末有效像素中心 (w-1) 多出 1.0 源像素跨度
        extra_idx = 1.0 * s_edge if i in (1, 2) else 0.0
        margin = min(max_safe_margin, max(1.6, 1.5 + 0.65 * s_edge + extra_idx))
        c_val = nx * float(p0[0]) + ny * float(p0[1]) + margin
        halfplanes_q.append((nx, ny, c_val))

    q_bbox = (
        float(np.min(q_pts[:, 0])),
        float(np.min(q_pts[:, 1])),
        float(np.max(q_pts[:, 0])),
        float(np.max(q_pts[:, 1])),
    )

    eff_aspect = target_aspect if target_aspect is not None else ((ux1 - ux0) / max(uy1 - uy0, 1.0))

    rect: tuple[float, float, float, float] | None = None
    if is_custom_box:
        # 优先在用户自定义 crop_box 与安全凸四边形 Q 的交集内求解
        hp_with_user = list(halfplanes_q) + [
            (1.0, 0.0, ux0),
            (-1.0, 0.0, -ux1),
            (0.0, 1.0, uy0),
            (0.0, -1.0, -uy1),
        ]
        u_bbox = (
            max(q_bbox[0], ux0),
            max(q_bbox[1], uy0),
            min(q_bbox[2], ux1),
            min(q_bbox[3], uy1),
        )
        rect = _solve_max_inscribed_rect(hp_with_user, u_bbox, eff_aspect, ucx, ucy)
        if rect is not None and ((rect[2] - rect[0]) < 4.0 or (rect[3] - rect[1]) < 4.0):
            rect = None

    if rect is None:
        rect = _solve_max_inscribed_rect(halfplanes_q, q_bbox, eff_aspect, ucx, ucy)

    if rect is None:
        # 极端兜底：收缩在重心附近的小矩形
        half_w = max(1.0, 0.1 * fw)
        half_h = max(1.0, half_w / max(eff_aspect, 0.1))
        return qx_mean - half_w, qy_mean - half_h, qx_mean + half_w, qy_mean + half_h

    x0, y0, x1, y1 = rect

    # 在 'free' 自由比例模式下，允许在保持另一维不变的前提下独立向有效半平面边界继续扩展
    if target_aspect is None:
        bound_hps = halfplanes_q
        if is_custom_box:
            bound_hps = list(halfplanes_q) + [
                (1.0, 0.0, ux0), (-1.0, 0.0, -ux1),
                (0.0, 1.0, uy0), (0.0, -1.0, -uy1),
            ]
        # 固定 [y0, y1] 求 x 的精确可行区间 [x_lo, x_hi]
        x_lo, x_hi = q_bbox[0], q_bbox[2]
        for nx, ny, c in bound_hps:
            min_ny = min(ny * y0, ny * y1)
            rhs = c - min_ny
            if nx > 1e-8:
                x_lo = max(x_lo, rhs / nx)
            elif nx < -1e-8:
                x_hi = min(x_hi, rhs / nx)
        if x_lo <= x0 + 1e-4 and x_hi >= x1 - 1e-4 and x_hi > x_lo + 2.0:
            x0, x1 = x_lo + 1e-3, x_hi - 1e-3

        # 固定 [x0, x1] 求 y 的精确可行区间 [y_lo, y_hi]
        y_lo, y_hi = q_bbox[1], q_bbox[3]
        for nx, ny, c in bound_hps:
            min_nx = min(nx * x0, nx * x1)
            rhs = c - min_nx
            if ny > 1e-8:
                y_lo = max(y_lo, rhs / ny)
            elif ny < -1e-8:
                y_hi = min(y_hi, rhs / ny)
        if y_lo <= y0 + 1e-4 and y_hi >= y1 - 1e-4 and y_hi > y_lo + 2.0:
            y0, y1 = y_lo + 1e-3, y_hi - 1e-3

    return float(x0), float(y0), float(x1), float(y1)


def _build_crop_offset_matrix(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """构建从校正平面裁剪框 [x0, x1]×[y0, y1] 到输出像素中心网格 [0..out_w-1]×[0..out_h-1] 的偏移缩放矩阵。

    采用标准半像素中心对齐 (+0.5 / -0.5)：
    - 当 (x0, y0, x1, y1) == (0, 0, w, h) 且 (out_w, out_h) == (w, h) 时精确为 np.eye(3)；
    - 任意输出像素中心反投影坐标严格位于 (x0 - 0.5, x1 - 0.5) 内，绝不溢出边界。
    """
    cw = max(1e-6, float(x1 - x0))
    ch = max(1e-6, float(y1 - y0))
    sx = float(out_w) / cw
    sy = float(out_h) / ch
    tx = (0.5 - float(x0)) * sx - 0.5
    ty = (0.5 - float(y0)) * sy - 0.5
    return np.array([
        [ sx, 0.0,  tx],
        [0.0,  sy,  ty],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _apply_vignette_inplace(
    out: np.ndarray,
    orig_w: int,
    orig_h: int,
    H_crop_inv: np.ndarray,
    lens_vignette: float,
) -> None:
    """在输出缓冲上按 L3-Cache 条带原地施加围绕原图光心的径向平滑暗角补偿（避免 30MB 大数组临时分配）。"""
    oh, ow = out.shape[:2]
    gh = min(oh, 65)
    gw = min(ow, 97)

    gy = np.linspace(0.0, float(max(oh - 1, 0)), gh, dtype=np.float32)
    gx = np.linspace(0.0, float(max(ow - 1, 0)), gw, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.stack([xx, yy], axis=-1).reshape(1, -1, 2)
    src_pts = cv2.perspectiveTransform(pts, H_crop_inv).reshape(gh, gw, 2)

    cx = (orig_w - 1) * 0.5
    cy = (orig_h - 1) * 0.5
    inv_r2_max = 1.0 / max(cx * cx + cy * cy, 1.0)
    dx = src_pts[:, :, 0] - np.float32(cx)
    dy = src_pts[:, :, 1] - np.float32(cy)
    r2 = (dx * dx + dy * dy) * np.float32(inv_r2_max)

    strength = np.float32(0.45 * (float(lens_vignette) / 100.0))
    g_small = np.maximum(
        np.float32(0.12),
        np.float32(1.0) + strength * r2 * (np.float32(0.55) + np.float32(0.45) * r2),
    )
    g_full = cv2.resize(g_small, (ow, oh), interpolation=cv2.INTER_LINEAR) if (gh != oh or gw != ow) else g_small

    if out.ndim == 2:
        cv2.multiply(out, g_full, dst=out)
        return

    strip_h = 160
    buf_strip = np.empty((min(strip_h, oh), ow, 3), dtype=np.float32)
    for y0 in range(0, oh, strip_h):
        y1 = min(oh, y0 + strip_h)
        bs = buf_strip[: y1 - y0]
        cv2.cvtColor(g_full[y0:y1], cv2.COLOR_GRAY2BGR, dst=bs)
        cv2.multiply(out[y0:y1], bs, dst=out[y0:y1])


def _remap_with_distortion(
    src: np.ndarray,
    lens_distortion: float,
    H_crop_inv: np.ndarray,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """将径向桶形/枕形畸变（含边缘防越界内缩）与逆复合单应矩阵融合为单次 cv2.remap 重采样。"""
    h, w = src.shape[:2]
    gh = min(out_h, 81)
    gw = min(out_w, 121)

    gy = np.linspace(0.0, float(max(out_h - 1, 0)), gh, dtype=np.float32)
    gx = np.linspace(0.0, float(max(out_w - 1, 0)), gw, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.stack([xx, yy], axis=-1).reshape(1, -1, 2)
    undist_pts = cv2.perspectiveTransform(pts, H_crop_inv).reshape(gh, gw, 2)

    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    inv_r2_max = 1.0 / max(cx * cx + cy * cy, 1.0)

    dx = undist_pts[:, :, 0] - np.float32(cx)
    dy = undist_pts[:, :, 1] - np.float32(cy)
    r2 = (dx * dx + dy * dy) * np.float32(inv_r2_max)

    # lens_distortion > 0 校正桶形畸变 (k < 0)，< 0 校正枕形畸变 (k > 0)
    k = -0.18 * (float(lens_distortion) / 100.0)
    # 精确解析内缩：保证整个 [0, w-1]×[0, h-1] 经畸变映射后 100% 落在自身内部绝不越界
    s_inset = (1.0 / (1.0 + k)) * 0.998 if k > 0.0 else 1.0
    factor = np.float32(s_inset) * (np.float32(1.0) + np.float32(k) * r2)

    mx_s = (np.float32(cx) + dx * factor).astype(np.float32, copy=False)
    my_s = (np.float32(cy) + dy * factor).astype(np.float32, copy=False)

    if gh != out_h or gw != out_w:
        mx = cv2.resize(mx_s, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(my_s, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    else:
        mx, my = mx_s, my_s

    return cv2.remap(
        src,
        mx,
        my,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def apply_geometry(
    img_f32: np.ndarray,
    params: EditParams,
    upright: UprightEstimate | None = None,
) -> np.ndarray:
    """应用 Upright 自动/手动透视旋转、约束裁剪以及镜头暗角与畸变校正。

    - 单位参数下 0 ms 零拷贝直接返回原图；
    - 裁剪偏移矩阵与单应矩阵合并为单次复合单应性矩阵 H_crop，只做一次重采样，杜绝二次模糊。
    """
    if img_f32 is None or img_f32.size == 0:
        return img_f32
    if not params.geo_enabled:
        return img_f32

    h, w = img_f32.shape[:2]

    # 1. 解析 Upright 自动分量
    u_rot, u_pv, u_ph = 0.0, 0.0, 0.0
    if params.upright_mode != 'off':
        est = upright if upright is not None else detect_upright(img_f32, mode=params.upright_mode)
        if est.applied_mode != 'off':
            if params.upright_mode == 'level':
                u_rot = float(est.rotate_deg)
            elif params.upright_mode in ('auto', 'vertical'):
                u_rot = float(est.rotate_deg)
                u_pv = float(est.persp_v)
            elif params.upright_mode == 'full':
                u_rot = float(est.rotate_deg)
                u_pv = float(est.persp_v)
                u_ph = float(est.persp_h)

    total_rot = float(np.clip(u_rot + float(params.rotate), -45.0, 45.0))
    total_pv = float(np.clip(u_pv + float(params.persp_v), -100.0, 100.0))
    total_ph = float(np.clip(u_ph + float(params.persp_h), -100.0, 100.0))
    scale_pct = float(np.clip(float(params.persp_scale), 20.0, 400.0))

    has_homog = (
        abs(total_rot) > 1e-3
        or abs(total_pv) > 1e-3
        or abs(total_ph) > 1e-3
        or abs(scale_pct - 100.0) > 1e-2
    )
    has_vig = abs(float(params.lens_vignette)) > 0.5
    has_dist = abs(float(params.lens_distortion)) > 0.5

    cb = params.crop_box
    has_crop_box = (
        abs(float(cb[0])) > 1e-5
        or abs(float(cb[1])) > 1e-5
        or abs(float(cb[2]) - 1.0) > 1e-5
        or abs(float(cb[3]) - 1.0) > 1e-5
    )
    tgt_asp = _resolve_target_aspect(params.crop_aspect, w, h)
    has_aspect_diff = (tgt_asp is not None) and (abs(tgt_asp - (float(w) / float(max(h, 1)))) > 1e-3)

    # 快速短路：所有有效几何、镜头、裁切参数均为单位变换（含 Upright 自动判定已端正/off 的场景）
    if not (has_homog or has_vig or has_dist or has_crop_box or has_aspect_diff):
        return img_f32

    src = np.ascontiguousarray(img_f32, dtype=np.float32)

    # 2. 构建单应性矩阵 H 与有效裁剪框 (x0, y0, x1, y1)
    H = build_homography(w, h, total_rot, total_pv, total_ph, scale_pct)
    x0, y0, x1, y1 = compute_valid_crop_rect(
        w=w,
        h=h,
        H=H,
        constrain_crop=bool(params.constrain_crop),
        crop_aspect=params.crop_aspect,
        crop_box=params.crop_box,
    )

    out_w = max(1, int(round(x1 - x0)))
    out_h = max(1, int(round(y1 - y0)))

    T_crop = _build_crop_offset_matrix(x0, y0, x1, y1, out_w, out_h)
    H_crop = T_crop @ H
    is_identity_crop = (out_w == w and out_h == h and bool(np.allclose(H_crop, np.eye(3), atol=1e-5)))

    # 3. 执行单次重采样几何变换
    if has_dist:
        H_crop_inv = np.linalg.inv(H_crop)
        out = _remap_with_distortion(src, float(params.lens_distortion), H_crop_inv, out_w, out_h)
    elif not is_identity_crop:
        out = cv2.warpPerspective(
            src,
            H_crop,
            dsize=(out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        H_crop_inv = np.linalg.inv(H_crop) if has_vig else np.eye(3, dtype=np.float64)
    else:
        # 仅开启了暗角补偿而无任何畸变/透视/裁剪
        out = src.copy()
        H_crop_inv = np.eye(3, dtype=np.float64)

    # 4. 径向平滑暗角补偿（围绕原图光心，中心 1.0，四角平滑提亮或压暗）
    if has_vig:
        _apply_vignette_inplace(out, w, h, H_crop_inv, float(params.lens_vignette))

    return out
