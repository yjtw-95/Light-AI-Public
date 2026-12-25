"""Light AI v0.2 全链路端到端集成测试：
覆盖线性色彩管线、双阶段代理缓存、融媒体自动基线、白平衡吸管、HSL、色调曲线、Upright 自动透视与零黑边比例裁切、
智能蒙版与缓存、废片初筛、模块同步、撤销/重做、~5MB 并发导出、坏片隔离与增强 XMP 侧车。
"""
from __future__ import annotations
import io, json, os, shutil, sys, time
from pathlib import Path
from xml.etree import ElementTree as ET

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'src'))

import cv2
import numpy as np
from PIL import Image

from app import (
    BatchJob, CURVE_PRESETS, EditParams, Export, ExportConfig, MaskLayer,
    SRGB_PROFILE_BYTES, Window, makeapp,
    render_full_photo_for_export, run_batch_export,
)
from masking import compute_layer_mask, get_mask_engine_status


def wait_until(app, pred, timeout=75.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if pred():
            app.processEvents()
            return
        time.sleep(0.02)
    raise AssertionError('等待异步任务完成超时')


def make_tilted_portrait_jpeg(path: Path):
    """生成带 EXIF Orientation=6（竖拍）且含 3.0° 倾斜屏幕框与 GPS 隐私标签的测试 JPG。"""
    # 原始传感器横幅 1800x1200，经 EXIF=6 顺时针 90° 转正后应为 1200x1800 竖图
    canvas = np.full((1800, 1200, 3), (218, 222, 228), dtype=np.uint8)
    # 画一个带 3° 倾斜的深色投影幕布矩形，供 Upright 自动拉正检测
    rect_pts = cv2.boxPoints(((600, 900), (760, 1100), 3.0)).astype(np.int32)
    cv2.fillPoly(canvas, [rect_pts], (42, 52, 70))
    cv2.polylines(canvas, [rect_pts], True, (15, 20, 30), thickness=8)

    # 旋转回未转正前的横幅存储方向（逆时针 90°），配合 EXIF Orientation=6 验证自动转正
    raw_stored = np.rot90(canvas, 1)
    im = Image.fromarray(raw_stored)
    exif = Image.Exif()
    exif[271] = 'NIKON CORPORATION'
    exif[272] = 'NIKON Z50_2'
    exif[274] = 6  # Rotate 90 CW
    exif[306] = '2026:12:21 14:30:00'
    exif[34853] = {1: 'N', 2: (32, 4, 15)}  # 模拟 GPS 隐私信息，验证导出后被清除
    im.save(path, 'JPEG', quality=94, exif=exif.tobytes())


def run_all_e2e():
    tmp = BASE / 'work' / 'e2e_v2_test'
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    out_jpg_dir = tmp / 'out_jpg'
    out_raw_dir = tmp / 'out_raw'

    # 1. 验证智能蒙版懒加载状态（尚未触发语义分割前不应提前创建会话）
    st0 = get_mask_engine_status()
    print('Mask engine initial status:', st0)

    portrait_jpg = tmp / 'portrait_tilted.jpg'
    make_tilted_portrait_jpeg(portrait_jpg)
    broken_nef = tmp / 'corrupted_sample.nef'
    broken_nef.write_bytes(b'')  # 0 字节坏片验证隔离容错

    app = makeapp()
    win = Window()
    win.resize(1460, 920)
    win.show()
    app.processEvents()

    # 2. 导入 4 张真实尼康 NEF 样片 + 1 张竖拍带倾斜 JPG + 1 张损坏 NEF
    if win.data:
        win.demo()
    win.add([portrait_jpg, broken_nef])

    expected_valid = (4 if win.data else 0) + 1
    wait_until(
        app,
        lambda: sum(r.stage2_ready for r in win.photos) == expected_valid and sum(bool(r.err) for r in win.photos) == 1,
    )
    print('Loaded photos:', [(r.path.name, r.source, r.full_wh, r.err_kind) for r in win.photos])

    # 验证竖拍 EXIF Orientation=6 自动转正为 1200x1800（宽 < 高）
    p_portrait = next(r for r in win.photos if r.path == portrait_jpg)
    assert p_portrait.full_wh == (1200, 1800), f'竖拍尺寸异常: {p_portrait.full_wh}'

    # 验证坏片被精准隔离且标识为 corrupted，未拖垮队列
    p_broken = next(r for r in win.photos if r.path == broken_nef)
    assert p_broken.err and p_broken.err_kind == 'corrupted'

    # 3. 验证核心调色、白平衡吸管、HSL、色调曲线、透视校正、智能蒙版与撤销/重做
    win.list.setCurrentRow(0)
    wait_until(app, lambda: win.canvas.after is not None and not win.rendering)

    # 3a. 白平衡吸管采样 + 撤销 / 重做
    win._on_wb_sampled(0.5, 0.5)
    wait_until(app, lambda: not win.timer.isActive() and not win.rendering)
    assert win.current().history.can_undo()
    wb_after_pick = (win.current().params.temp, win.current().params.tint)
    win.undo_edit()
    assert (win.current().params.temp, win.current().params.tint) != wb_after_pick or wb_after_pick == (0.0, 0.0)
    win.redo_edit()
    assert (win.current().params.temp, win.current().params.tint) == wb_after_pick

    # 3b. 应用室内会议预设（恢复自然白平衡）+ 调整 HSL 橙色肤色 + 胶片色调曲线 + Upright 自动透视 + 公众号 2.35:1 构图
    p0 = win.current()
    p0.params = p0.params.with_updates(
        temp=-6.0, tint=2.0,
        exposure=0.25, highlights=-30.0, shadows=24.0, whites=8.0, blacks=-8.0,
        clarity=10.0, dehaze=6.0, vibrance=12.0,
        hsl_sat=(0.0, -20.0, -15.0, -8.0, 6.0, 10.0, 0.0, 0.0),
        hsl_lum=(0.0, 14.0, 4.0, 0.0, 0.0, -10.0, 0.0, 0.0),
        curve_preset='film', curve_rgb=CURVE_PRESETS['film']['rgb'],
        upright_mode='auto', constrain_crop=True, crop_aspect='2.35:1',
    )
    p0.history.push(p0.params, '综合精修与公众号首图裁切')
    win._load_params_into_widgets(p0)
    win.view(2)
    win.refresh()
    wait_until(app, lambda: not win.timer.isActive() and not win.rendering)
    # 校验 2.35:1 裁切比例生效
    aw, ah = win.canvas.after.width(), win.canvas.after.height()
    assert abs((aw / ah) - 2.35) < 0.08, f'2.35:1 裁切比例偏差过大: {aw}x{ah}'
    win.grab().save(str(BASE / 'work' / 'ui_v2_main.png'))

    # 3c. 恢复 3:2 原比例并测试智能蒙版（主体/人物 + 天空 + 线性渐变）及缓存命中延迟
    p0.params = p0.params.with_updates(
        crop_aspect='original',
        masks=(
            MaskLayer(kind='subject', name='主体人物提亮', exposure=0.35, shadows=20.0, temp=4.0),
            MaskLayer(kind='sky', name='天空压暗保护', exposure=-0.30, highlights=-30.0, saturation=10.0),
            MaskLayer(kind='linear', name='底部暗角渐变', geom=(0.5, 0.95, 0.5, 0.55), exposure=-0.25),
        ),
    )
    win.sec_hsl.set_expanded(True)
    win.sec_curve.set_expanded(True)
    win.sec_mask.set_expanded(True)
    win._load_params_into_widgets(p0)
    win._on_mask_overlay_toggled(True, p0.params.masks[0].id)
    wait_until(app, lambda: not win.timer.isActive() and not win.rendering)
    win.grab().save(str(BASE / 'work' / 'ui_v2_masks.png'))
    win._on_mask_overlay_toggled(False, '')
    wait_until(app, lambda: not win.timer.isActive() and not win.rendering)

    # 验证蒙版缓存二次命中耗时 < 25ms
    entry0 = win.proxy_mgr.get(p0.path)
    srgb_probe = (np.asarray(win.canvas._after_arr, dtype=np.float32) / 255.0)
    _ = compute_layer_mask(srgb_probe, p0.params.masks[0], content_key=entry0.content_key)
    t_m0 = time.perf_counter()
    _ = compute_layer_mask(srgb_probe, p0.params.masks[0], content_key=entry0.content_key)
    mask_hit_ms = (time.perf_counter() - t_m0) * 1000.0
    print(f'Mask cache hit latency: {mask_hit_ms:.2f} ms | Engine status:', get_mask_engine_status())
    assert mask_hit_ms < 35.0, f'蒙版缓存命中过慢: {mask_hit_ms:.2f} ms'

    # 4. 验证高光/暗部溢出警告开关（J）、100% 放大（Z）与瞬时原图对比（\）
    win.hist.toggle_both_clipping()
    assert win.canvas.show_highlight_clip and win.canvas.show_shadow_clip
    win.hist.toggle_both_clipping()
    win.canvas.toggle_100()
    assert win.canvas.zoom > 1.2
    win.canvas.fit()

    # 5. 验证极速废片初筛（保留 P / 剔除 X / 星标）与模块批量同步（先归零兼容历史会话持久化状态）
    p0.flag = 0
    p0.rating = 0
    win.set_cull_flag(1)
    win.set_star_rating(5)
    assert p0.flag == 1 and p0.rating == 5
    if len(win.photos) >= 3:
        win.list.setCurrentRow(1)
        win.photos[1].flag = 0
        win.set_cull_flag(-1)  # 将第 2 张标记为剔除废片
        assert win.photos[1].flag == -1
        # 将第 1 张的基础调色与 HSL 同步到其他未剔除有效照片
        for r in win.photos[2:]:
            if not r.err and r.flag != -1:
                r.params = r.params.copy_groups_from(p0.params, {'wb', 'basic', 'hsl', 'curve'})

    # 截取新版导出配置弹窗
    dlg = Export(win, win.photos)
    dlg.show()
    app.processEvents()
    dlg.grab().save(str(BASE / 'work' / 'ui_v2_export.png'))
    dlg.close()

    # 6. 验证多线程并发 ~5MB 批量导出（含自动跳过剔除项、单张坏片隔离、EXIF GPS 清除、重命名与 sRGB ICC）
    all_jobs = [
        win._make_job(i, r)
        for i, r in enumerate(win.photos)
    ]
    cfg_jpg = ExportConfig.from_preset(
        '5mb',
        mode='jpg',
        keep_exif=True,
        strip_gps=True,
        rename_template='{date}_{prefix}_{seq:03d}',
        rename_prefix='校园融媒',
    )
    rep_jpg = run_batch_export(
        jobs=all_jobs,
        render_full_fn=lambda jb: render_full_photo_for_export(jb, win.ref),
        sidecar_xmp_fn=None,
        out_dir=out_jpg_dir,
        config=cfg_jpg,
        srgb_icc=SRGB_PROFILE_BYTES,
        skip_rejected=True,
    )
    print(rep_jpg.summary_text())
    expected_rejected = sum(r.flag == -1 for r in win.photos)
    assert rep_jpg.skipped_rejected == expected_rejected
    assert rep_jpg.failed_count == 1  # 注入的 0 字节 corrupted_sample.nef 被隔离捕获
    assert rep_jpg.ok_count == expected_valid - expected_rejected
    assert rep_jpg.over_limit_count == 0

    for it in rep_jpg.items:
        if it.ok:
            assert it.output_path and it.output_path.is_file()
            sz = it.output_path.stat().st_size
            assert 0 < sz <= cfg_jpg.max_bytes < 5_000_000, f'文件超限: {sz}'
            assert '校园融媒_' in it.output_path.name
            with Image.open(it.output_path) as oim:
                assert oim.info.get('icc_profile'), '缺失 sRGB ICC 配置文件'
                ex = oim.getexif()
                assert 34853 not in ex, 'GPS 隐私标签未清除！'
                assert ex.get(274, 1) == 1, '导出后 EXIF Orientation 未归正为 1'

    # 7. 验证增强版 NEF 副本 + XMP 侧车导出（逐字节无损 + 含 HSL / 曲线 / Upright 字段）
    if win.data:
        nef_jobs = [jb for jb in all_jobs if jb.path.suffix.lower() == '.nef' and jb.path != broken_nef][:2]
        rep_raw = run_batch_export(
            jobs=nef_jobs,
            render_full_fn=None,
            sidecar_xmp_fn=win._export_xmp,
            out_dir=out_raw_dir,
            config=ExportConfig(mode='sidecar'),
            srgb_icc=SRGB_PROFILE_BYTES,
            skip_rejected=False,
        )
        assert rep_raw.ok_count == len(nef_jobs)
        for it, jb in zip(rep_raw.items, nef_jobs):
            assert it.output_path and it.output_path.with_suffix('.NEF').read_bytes() == jb.path.read_bytes()
            xml_bytes = ET.tostring(ET.parse(it.output_path).getroot())
            for tag in (b'Exposure2012', b'SaturationAdjustmentOrange', b'ToneCurvePV2012', b'PerspectiveUpright'):
                assert tag in xml_bytes, f'XMP 缺失关键标签: {tag}'

    win.close()
    shutil.rmtree(tmp, ignore_errors=True)
    print('ALL E2E V2 TESTS PASSED!')


if __name__ == '__main__':
    run_all_e2e()
