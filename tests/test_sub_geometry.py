"""自动透视校正（Upright）与几何裁切子智能体完整单元测试与性能基准。"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.edit_state import CROP_ASPECTS, UPRIGHT_MODES, EditParams, UprightEstimate
from src.geometry import (
    apply_geometry,
    build_homography,
    compute_valid_crop_rect,
    detect_upright,
)


def _make_tilted_hall_image(w: int = 1200, h: int = 800, tilt_deg: float = 3.5) -> np.ndarray:
    """构造倾斜 +3.5° 的合成高校报告厅投影大屏 + 舞台台口地平线图 (float32 0..1)。"""
    # 先在更大画布上绘制水平端正的报告厅，再顺时针旋转 +tilt_deg 并裁出中心 w x h，避免外框伪边
    pad = 240
    cw, ch = w + 2 * pad, h + 2 * pad
    yy = np.linspace(0.18, 0.32, ch, dtype=np.float32)[:, None]
    xx = np.linspace(0.95, 1.05, cw, dtype=np.float32)[None, :]
    canvas = np.empty((ch, cw, 3), dtype=np.float32)
    canvas[:, :, 0] = yy * xx * 0.9
    canvas[:, :, 1] = yy * xx * 0.95
    canvas[:, :, 2] = yy * xx * 1.05

    # 舞台地平线与木地板区域
    stage_y = pad + int(0.74 * h)
    canvas[stage_y:, :, 0] = 0.42
    canvas[stage_y:, :, 1] = 0.30
    canvas[stage_y:, :, 2] = 0.20
    cv2.line(canvas, (80, stage_y), (cw - 80, stage_y), (0.82, 0.76, 0.65), 3, lineType=cv2.LINE_AA)

    # 报告厅中央 LED 投影大屏矩形框 + 标题横幅线
    sx0, sy0 = pad + int(0.20 * w), pad + int(0.18 * h)
    sx1, sy1 = pad + int(0.80 * w), pad + int(0.62 * h)
    cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (0.88, 0.91, 0.96), -1)
    cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (0.10, 0.12, 0.15), 4, lineType=cv2.LINE_AA)
    cv2.line(canvas, (sx0 + 40, sy0 + 70), (sx1 - 40, sy0 + 70), (0.18, 0.35, 0.72), 3, lineType=cv2.LINE_AA)
    cv2.line(canvas, (sx0 + 40, sy1 - 55), (sx1 - 40, sy1 - 55), (0.25, 0.28, 0.34), 2, lineType=cv2.LINE_AA)

    # 顺时针旋转 +tilt_deg（OpenCV getRotationMatrix2D 正角度为逆时针，故传 -tilt_deg 即顺时针 +tilt_deg）
    M = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), -tilt_deg, 1.0)
    rotated = cv2.warpAffine(canvas, M, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = rotated[pad : pad + h, pad : pad + w].copy()
    return np.clip(img, 0.0, 1.0)


def _make_upward_building_image(w: int = 1200, h: int = 900, cam_pitch_deg: float = 7.2) -> np.ndarray:
    """构造真实 3D 仰拍上窄下宽梯形校园教学楼/幕布合成图。"""
    # 先绘制正面端正的教学楼立面与多根垂直立柱、窗框，再施加仰拍逆单应矩阵生成真实上窄下宽梯形照片
    pad = 220
    cw, ch = w + 2 * pad, h + 2 * pad
    sky_y = np.linspace(0.52, 0.75, ch, dtype=np.float32)[:, None]
    canvas = np.zeros((ch, cw, 3), dtype=np.float32)
    canvas[:, :, 0] = sky_y * 0.72
    canvas[:, :, 1] = sky_y * 0.84
    canvas[:, :, 2] = np.clip(sky_y * 1.15, 0.0, 1.0)

    bx0, by0 = pad + int(0.16 * w), pad + int(0.10 * h)
    bx1, by1 = pad + int(0.84 * w), pad + int(0.92 * h)
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (0.78, 0.75, 0.70), -1)
    cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (0.22, 0.21, 0.20), 4, lineType=cv2.LINE_AA)

    # 教学楼 6 根垂直立柱与 4 层水平楼板线
    for frac in (0.12, 0.28, 0.44, 0.56, 0.72, 0.88):
        px = int(bx0 + frac * (bx1 - bx0))
        cv2.line(canvas, (px, by0 + 15), (px, by1 - 10), (0.26, 0.25, 0.24), 4, lineType=cv2.LINE_AA)
    for rfrac in (0.22, 0.45, 0.68, 0.88):
        py = int(by0 + rfrac * (by1 - by0))
        cv2.line(canvas, (bx0 + 10, py), (bx1 - 10, py), (0.35, 0.34, 0.32), 2, lineType=cv2.LINE_AA)

    # 我们的 build_homography(..., persp_v < 0) 会拉伸顶部、压缩底部来校正仰拍；
    # 因此用相反符号 persp_v_sim = +cam_pitch_deg / 0.18 即可精确模拟真实相机仰拍产生的上窄下宽图像！
    persp_v_sim = cam_pitch_deg / 0.18
    H_sim = build_homography(cw, ch, rotate_deg=1.8, persp_v=persp_v_sim, persp_h=0.0, scale_pct=100.0)
    warped = cv2.warpPerspective(canvas, H_sim, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(warped[pad : pad + h, pad : pad + w].copy(), 0.0, 1.0)


def _measure_vertical_deviation_deg(img: np.ndarray) -> float:
    """测量图像中左右两侧主导近垂直线偏离 90° 理想垂直方向的平均绝对误差（度）。"""
    h, w = img.shape[:2]
    gray = np.clip(img.mean(axis=2) * 255.0, 0, 255).astype(np.uint8)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    res = lsd.detect(gray)
    assert res is not None and res[0] is not None
    segs = res[0].reshape(-1, 4)
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lens = np.hypot(dx, dy)
    # 选取远离中心轴的长近垂直线
    xc = 0.5 * (segs[:, 0] + segs[:, 2])
    mask = (lens >= 0.12 * h) & (np.abs(dy) > np.abs(dx) * 2.2) & (np.abs(xc - w * 0.5) > 0.10 * w)
    assert np.any(mask), '未检出用于评估的垂直立柱线段'
    devs = np.degrees(np.arctan2(np.abs(dx[mask]), np.abs(dy[mask])))
    return float(np.average(devs, weights=lens[mask]))


def test_1_tilted_hall_level_correction() -> None:
    """测试 ①：倾斜 3.5° 的合成报告厅大屏/地平线图，验证 detect_upright 拉正误差 < 0.6°。"""
    target_tilt = 3.5
    img = _make_tilted_hall_image(1200, 800, tilt_deg=target_tilt)

    est = detect_upright(img, mode='auto')
    # 顺时针倾斜 +3.5° 需要约 -3.5° 拉正
    err = abs(est.rotate_deg - (-target_tilt))
    print(f'[Test 1] 3.5°倾斜报告厅: detect={est.rotate_deg:+.3f}°, err={err:.3f}°, mode={est.applied_mode}, msg={est.status_msg}')
    assert err < 0.6, f'拉正角度误差过大: {err:.3f}° >= 0.6° (got {est.rotate_deg})'
    assert est.applied_mode in ('level', 'vertical')
    assert abs(est.persp_v) < 2.0, f'纯旋转画面不应误判强垂直透视: persp_v={est.persp_v}'

    # 同时验证 uint8 输入以及校正后残余倾斜 < 0.6°
    img_u8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    est_u8 = detect_upright(img_u8, mode='level')
    assert abs(est_u8.rotate_deg - (-target_tilt)) < 0.6

    corrected = apply_geometry(img, EditParams(upright_mode='auto', constrain_crop=True), upright=est)
    est_after = detect_upright(corrected, mode='level')
    print(f'[Test 1] 校正后复测残余倾斜: {est_after.rotate_deg:+.3f}° ({est_after.status_msg})')
    assert abs(est_after.rotate_deg) < 0.6


def test_2_upward_trapezoid_vertical_perspective() -> None:
    """测试 ②：仰拍上窄下宽梯形建筑/幕布图，验证 persp_v 方向正确且拉正后垂直线更接近 90°。"""
    img = _make_upward_building_image(1200, 900, cam_pitch_deg=7.2)
    dev_before = _measure_vertical_deviation_deg(img)

    est = detect_upright(img, mode='auto')
    print(
        f'[Test 2] 仰拍梯形教学楼: rot={est.rotate_deg:+.2f}°, persp_v={est.persp_v:+.2f}, '
        f'conf={est.confidence:.2f}, mode={est.applied_mode}, msg={est.status_msg}'
    )
    assert est.applied_mode == 'vertical', f'仰拍建筑应激活 vertical 模式，实际为 {est.applied_mode}'
    # 仰拍上窄下宽需拉伸顶部（LrC 标准负向 Vertical 修正）
    assert est.persp_v < -15.0, f'仰拍上窄下宽 persp_v 符号或幅度不正确: {est.persp_v}'
    assert est.confidence >= 0.35

    corrected = apply_geometry(img, EditParams(upright_mode='auto', constrain_crop=True), upright=est)
    dev_after = _measure_vertical_deviation_deg(corrected)
    print(f'[Test 2] 垂直立柱偏离 90° 均值: 校正前 {dev_before:.2f}° -> 校正后 {dev_after:.2f}°')
    assert dev_after < dev_before * 0.25 and dev_after < 1.0, (
        f'校正后垂直线未显著接近 90°: before={dev_before:.2f}°, after={dev_after:.2f}°'
    )

    # 2b. 直接用多边形绘制上窄下宽梯形舞台幕布（独立于 build_homography 构造），验证通用性与 full 模式
    curtain = np.full((800, 1200, 3), 0.22, dtype=np.float32)
    pts_trap = np.array([[265, 120], [935, 120], [968, 700], [232, 700]], dtype=np.int32)
    cv2.fillPoly(curtain, [pts_trap], (0.82, 0.78, 0.74))
    cv2.polylines(curtain, [pts_trap], True, (0.10, 0.10, 0.12), 4, lineType=cv2.LINE_AA)
    # 内部对称垂幕折线
    cv2.line(curtain, (430, 130), (413, 690), (0.35, 0.32, 0.30), 3, lineType=cv2.LINE_AA)
    cv2.line(curtain, (770, 130), (787, 690), (0.35, 0.32, 0.30), 3, lineType=cv2.LINE_AA)

    dev_c_before = _measure_vertical_deviation_deg(curtain)
    est_c = detect_upright(curtain, mode='auto')
    assert est_c.applied_mode == 'vertical' and est_c.persp_v < -5.0
    corr_c = apply_geometry(curtain, EditParams(upright_mode='auto', constrain_crop=True), upright=est_c)
    dev_c_after = _measure_vertical_deviation_deg(corr_c)
    print(f'[Test 2b] 直接绘制仰拍梯形幕布: persp_v={est_c.persp_v:+.2f}, 偏离90°: {dev_c_before:.2f}° -> {dev_c_after:.2f}°')
    assert dev_c_after < dev_c_before * 0.35 and dev_c_after < 0.8

    # 2c. 验证 full 模式下水平透视 persp_h + 垂直透视 persp_v 联合检测
    H_full_sim = build_homography(1200, 900, rotate_deg=-2.0, persp_v=22.0, persp_h=-18.0, scale_pct=115.0)
    full_img = cv2.warpPerspective(corr_c, H_full_sim, (1200, 800), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    est_full = detect_upright(full_img, mode='full')
    print(f'[Test 2c] Full 模式联合估算: {est_full.status_msg}')
    assert est_full.applied_mode == 'full'
    assert est_full.persp_v < -5.0 and est_full.persp_h > 4.0


def test_3_low_confidence_fallback_no_lines() -> None:
    """测试 ③：纯渐变/随机斑点/柔和椭圆无直线图，验证低置信度安全回退为 off 绝不乱拉变形。"""
    rng = np.random.default_rng(42)

    # 3a. 纯平滑天空晚霞渐变图
    yy = np.linspace(0.1, 0.9, 800, dtype=np.float32)[:, None]
    xx = np.linspace(0.2, 0.8, 1200, dtype=np.float32)[None, :]
    ones = np.ones((800, 1200), dtype=np.float32)
    grad_img = np.stack([
        yy * ones * 0.9,
        (0.5 * yy + 0.5 * xx) * 0.7,
        (1.0 - yy) * ones * 0.85,
    ], axis=-1).astype(np.float32)

    est_grad = detect_upright(grad_img, mode='auto')
    print(f'[Test 3a] 纯渐变图: mode={est_grad.applied_mode}, conf={est_grad.confidence:.3f}, msg={est_grad.status_msg}')
    assert est_grad.applied_mode == 'off'
    assert est_grad.rotate_deg == 0.0 and est_grad.persp_v == 0.0 and est_grad.persp_h == 0.0

    # 3b. 随机高斯斑点（散景虚化背景）+ 传感器颗粒噪点
    noise_low = rng.uniform(0.15, 0.85, size=(32, 48, 3)).astype(np.float32)
    blobs = cv2.resize(noise_low, (1200, 800), interpolation=cv2.INTER_CUBIC)
    blobs = cv2.GaussianBlur(blobs, (31, 31), 9.0)
    blobs += rng.normal(0.0, 0.015, size=blobs.shape).astype(np.float32)
    blobs = np.clip(blobs, 0.0, 1.0)

    est_blobs = detect_upright(blobs, mode='auto')
    print(f'[Test 3b] 随机散景斑点图: mode={est_blobs.applied_mode}, conf={est_blobs.confidence:.3f}, msg={est_blobs.status_msg}')
    assert est_blobs.applied_mode == 'off'
    assert est_blobs.rotate_deg == 0.0 and est_blobs.persp_v == 0.0 and est_blobs.persp_h == 0.0

    # 3c. 模拟人像柔和椭圆轮廓（无建筑直线），确保不发生变形且 apply_geometry 快速短路原样返回
    portrait = blobs.copy()
    cv2.ellipse(portrait, (600, 360), (110, 145), 6.0, 0, 360, (0.82, 0.67, 0.58), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(portrait, (600, 720), (240, 180), -4.0, 0, 360, (0.25, 0.32, 0.48), -1, lineType=cv2.LINE_AA)
    portrait = cv2.GaussianBlur(portrait, (9, 9), 2.2)

    est_port = detect_upright(portrait, mode='auto')
    print(f'[Test 3c] 模拟无直线人像图: mode={est_port.applied_mode}, conf={est_port.confidence:.3f}, msg={est_port.status_msg}')
    assert est_port.applied_mode == 'off'
    assert est_port.rotate_deg == 0.0 and est_port.persp_v == 0.0

    out_port = apply_geometry(portrait, EditParams(upright_mode='auto'), upright=est_port)
    assert out_port is portrait, '自动回退 off 且无手动几何调整时应 0ms 零拷贝原引用返回'


def test_4_constrain_crop_zero_black_border_all_aspects() -> None:
    """测试 ④：开启 constrain_crop=True + 各种旋转/透视 + 全部 7 种 crop_aspect，纯黑哨兵验证 0 个越界像素。"""
    w, h = 960, 640
    # 构造全图最小亮度 >= 0.35 的彩色棋盘明亮图案，并将原图最外圈 1px 涂成纯黑 (0,0,0) 作为内部越界哨兵
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bright = np.empty((h, w, 3), dtype=np.float32)
    bright[:, :, 0] = 0.55 + 0.25 * np.sin(xx * 0.04)
    bright[:, :, 1] = 0.60 + 0.25 * np.cos(yy * 0.04)
    bright[:, :, 2] = 0.65 + 0.20 * np.sin((xx + yy) * 0.03)
    # 最外圈 1px 设为纯黑哨兵 (0,0,0)：即使 BORDER_REPLICATE，若裁剪框越界碰到原图边缘也会复制出纯黑像素！
    img_guarded = bright.copy()
    img_guarded[0, :] = 0.0
    img_guarded[-1, :] = 0.0
    img_guarded[:, 0] = 0.0
    img_guarded[:, -1] = 0.0

    # 验证默认参数 build_homography 精确等于单位阵
    H_ident = build_homography(w, h, 0.0, 0.0, 0.0, 100.0)
    assert np.array_equal(H_ident, np.eye(3)), '默认参数 build_homography 必须为精确 np.eye(3)'

    transform_cases = [
        (0.0, 0.0, 0.0, 100.0, (0.0, 0.0, 1.0, 1.0)),
        (4.5, 0.0, 0.0, 100.0, (0.0, 0.0, 1.0, 1.0)),
        (-6.8, -32.0, 0.0, 100.0, (0.0, 0.0, 1.0, 1.0)),
        (3.2, 28.0, -22.0, 92.0, (0.0, 0.0, 1.0, 1.0)),
        (-5.0, -40.0, 25.0, 108.0, (0.0, 0.0, 1.0, 1.0)),
        (4.0, -25.0, 15.0, 100.0, (0.08, 0.06, 0.90, 0.92)),
    ]

    assert len(CROP_ASPECTS) == 7, f'预期 7 种裁切比例，实际 {len(CROP_ASPECTS)}'

    total_checked = 0
    for aspect_key, (_, aspect_ratio) in CROP_ASPECTS.items():
        for rot, pv, ph, sc, cbox in transform_cases:
            H = build_homography(w, h, rot, pv, ph, sc)
            x0, y0, x1, y1 = compute_valid_crop_rect(
                w=w, h=h, H=H, constrain_crop=True, crop_aspect=aspect_key, crop_box=cbox
            )
            out_w = max(1, int(round(x1 - x0)))
            out_h = max(1, int(round(y1 - y0)))
            assert out_w >= 32 and out_h >= 32, f'异常过小裁剪尺寸: {(out_w, out_h)} for {aspect_key}'

            # 哨兵检验 A：直接用 BORDER_CONSTANT 纯黑背景 (0,0,0) 执行单应性裁剪，验证 0 个越界或边缘混合黑像素
            sx = float(out_w) / (x1 - x0)
            sy = float(out_h) / (y1 - y0)
            T_crop = np.array([
                [sx, 0.0, (0.5 - x0) * sx - 0.5],
                [0.0, sy, (0.5 - y0) * sy - 0.5],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            warped_const = cv2.warpPerspective(
                bright,
                T_crop @ H,
                dsize=(out_w, out_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0.0, 0.0, 0.0),
            )
            black_cnt_a = int(np.count_nonzero(warped_const.min(axis=2) < 0.25))
            assert black_cnt_a == 0, (
                f'BORDER_CONSTANT 检出 {black_cnt_a} 个越界黑边像素! '
                f'aspect={aspect_key}, rot={rot}, pv={pv}, ph={ph}, scale={sc}, box={cbox}'
            )

            # 哨兵检验 B：通过 apply_geometry 完整管线（对非单位变换输入带 1px 黑边的 img_guarded）验证 0 黑边
            src_test = img_guarded if not np.allclose(H, np.eye(3)) else bright
            params = EditParams(
                geo_enabled=True,
                upright_mode='off',
                rotate=rot,
                persp_v=pv,
                persp_h=ph,
                persp_scale=sc,
                constrain_crop=True,
                crop_aspect=aspect_key,
                crop_box=cbox,
            )
            out_img = apply_geometry(src_test, params)
            black_cnt_b = int(np.count_nonzero(out_img.min(axis=2) < 0.25))
            assert black_cnt_b == 0, (
                f'apply_geometry 检出 {black_cnt_b} 个黑边像素! aspect={aspect_key}, rot={rot}, pv={pv}, ph={ph}'
            )

            # 校验输出长宽比精确度（含 2.35:1 与 3:4）
            if aspect_key != 'free':
                expected_r = (w / h) if aspect_key == 'original' else float(aspect_ratio)
                actual_r = out_img.shape[1] / float(out_img.shape[0])
                assert abs(actual_r - expected_r) / expected_r < 0.015, (
                    f'比例不匹配 {aspect_key}: expected={expected_r:.4f}, actual={actual_r:.4f}'
                )
            total_checked += 1

    # 额外验证镜头暗角与桶形/枕形畸变同样 0 越界
    for dist_val, vig_val in ((-35.0, 40.0), (45.0, -30.0)):
        p_lens = EditParams(
            rotate=3.0,
            persp_v=-20.0,
            constrain_crop=True,
            crop_aspect='2.35:1',
            lens_distortion=dist_val,
            lens_vignette=vig_val,
        )
        out_lens = apply_geometry(bright, p_lens)
        assert int(np.count_nonzero(out_lens.min(axis=2) < 0.10)) == 0
        assert out_lens.dtype == np.float32

    print(f'[Test 4] 全部 7 种比例 × {len(transform_cases)} 组剧烈旋转/透视组合 ({total_checked} 项) 均实现 0 黑边像素！')


def test_5_performance_1920x1280_float32() -> None:
    """测试 ⑤：测试 1920×1280 float32 代理图 apply_geometry 耗时（目标 < 15 ms）。"""
    rng = np.random.default_rng(7)
    proxy = rng.uniform(0.1, 0.9, size=(1280, 1920, 3)).astype(np.float32)

    # 5a. 单位变换快速短路耗时
    p_noop = EditParams()
    t0 = time.perf_counter()
    for _ in range(100):
        res_noop = apply_geometry(proxy, p_noop)
    noop_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert res_noop is proxy

    # 5b. Upright + 手动旋转 + 垂直/水平透视 + 2.35:1 约束裁切（单次复合 H_crop 重采样）
    cached_est = UprightEstimate(
        rotate_deg=-2.4,
        persp_v=-22.0,
        persp_h=0.0,
        confidence=0.86,
        applied_mode='vertical',
        status_msg='透视与倾斜已自动校正（旋转 -2.4°，垂直 -22）',
    )
    p_active = EditParams(
        geo_enabled=True,
        upright_mode='auto',
        rotate=0.5,
        persp_v=-3.0,
        persp_h=5.0,
        constrain_crop=True,
        crop_aspect='16:9',
    )
    # 预热一次
    out_warm = apply_geometry(proxy, p_active, upright=cached_est)
    assert out_warm.dtype == np.float32 and out_warm.ndim == 3

    iters = 25
    t1 = time.perf_counter()
    for _ in range(iters):
        _ = apply_geometry(proxy, p_active, upright=cached_est)
    avg_ms = (time.perf_counter() - t1) * 1000.0 / iters

    print(
        f'[Test 5] 1920×1280 float32 性能: 单位短路={noop_ms:.4f} ms, '
        f'透视+旋转+16:9约束裁切={avg_ms:.2f} ms (目标 < 15.0 ms)'
    )
    assert avg_ms < 15.0, f'apply_geometry 耗时超出 15ms 目标: {avg_ms:.2f} ms'


def test_6_modes_and_pipeline_contracts() -> None:
    """测试 ⑥：校验 off/level/vertical/full 模式状态文案、upright=None 自动检测、geo_enabled 短路与非约束裁切。"""
    # 6a. mode='off' 契约
    est_off = detect_upright(np.zeros((120, 160, 3), dtype=np.uint8), mode='off')
    assert est_off == UprightEstimate(applied_mode='off', status_msg='')

    # 6b. 原本已完全端正的报告厅画面 -> 自动提示端正且不乱拉
    level_hall = _make_tilted_hall_image(900, 600, tilt_deg=0.0)
    est_lvl = detect_upright(level_hall, mode='auto')
    assert est_lvl.applied_mode == 'off'
    assert est_lvl.rotate_deg == 0.0 and est_lvl.persp_v == 0.0
    assert '端正' in est_lvl.status_msg

    # 6c. geo_enabled=False 快速短路
    p_disabled = EditParams(geo_enabled=False, rotate=8.0, persp_v=-30.0, crop_aspect='3:4')
    assert apply_geometry(level_hall, p_disabled) is level_hall

    # 6d. upright=None 且 upright_mode='auto' 时，apply_geometry 内部自动触发一次 detect_upright
    tilted_hall = _make_tilted_hall_image(900, 600, tilt_deg=-3.2)
    auto_fixed = apply_geometry(tilted_hall, EditParams(upright_mode='auto', constrain_crop=True), upright=None)
    recheck = detect_upright(auto_fixed, mode='level')
    assert abs(recheck.rotate_deg) < 0.5

    # 6e. constrain_crop=False 按原框比例精确输出
    unconstrained = apply_geometry(level_hall, EditParams(rotate=4.0, constrain_crop=False, crop_aspect='2.35:1'))
    assert unconstrained.shape[1] == 900
    assert abs(unconstrained.shape[1] / unconstrained.shape[0] - 2.35) < 0.02
    print('[Test 6] 模式契约、端正识别、内部自动检测与短路分支全部验证通过！')


def run_all() -> None:
    test_1_tilted_hall_level_correction()
    test_2_upward_trapezoid_vertical_perspective()
    test_3_low_confidence_fallback_no_lines()
    test_4_constrain_crop_zero_black_border_all_aspects()
    test_5_performance_1920x1280_float32()
    test_6_modes_and_pipeline_contracts()
    print('\nALL GEOMETRY TESTS PASSED SUCCESSFULLY!')


if __name__ == '__main__':
    run_all()
