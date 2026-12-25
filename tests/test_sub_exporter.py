"""~5MB 智能二分并发导出引擎专项单元测试（覆盖 6 大核心指标与边界防护）。"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest

PROJECT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT / 'src'
WORK_TMP = PROJECT / 'work' / 'tmp_export'
WORK_TMP.mkdir(parents=True, exist_ok=True)
os.environ['TEMP'] = str(WORK_TMP)
os.environ['TMP'] = str(WORK_TMP)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import numpy as np
from PIL import Image, ImageCms

from edit_state import EditParams, PhotoMeta
from exporter import (
    LONG_EDGE_OPTIONS,
    SHARPEN_OPTIONS,
    TARGET_PRESETS,
    BatchJob,
    ExportConfig,
    ExportItemResult,
    ExportReport,
    allocate_unique_target,
    apply_output_sharpening,
    apply_watermark,
    build_sanitized_exif,
    encode_target_jpeg,
    estimate_export_mb,
    format_export_stem,
    retry_failed_items,
    run_batch_export,
)

SRGB_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
# 标准 20.67 MP 全画幅/APS-C 3:2 尺寸 (5568 x 3712 = 20,668,416 px)
W_20MP, H_20MP = 5568, 3712


def _make_natural_campus_20mp(seed: int = 2026) -> np.ndarray:
    """合成具有真实空间相关性的 20MP 校园自然纹理图像（天空渐变 + 建筑块面 + 树叶细节 + 真实微颗粒）。"""
    rng = np.random.default_rng(seed)

    # 1. 大尺度自然色彩渐变基底
    low = rng.integers(35, 215, size=(116, 174, 3), dtype=np.uint8)
    base = cv2.resize(low, (W_20MP, H_20MP), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    # 2. 中尺度建筑与树冠纹理
    mid_raw = rng.integers(-45, 46, size=(580, 870, 3), dtype=np.int16).astype(np.float32)
    mid = cv2.resize(mid_raw, (W_20MP, H_20MP), interpolation=cv2.INTER_CUBIC)

    # 3. 细尺度树叶与砖墙纹理（经高斯光学点扩散函数平滑，符合真实相机 MTF 特性）
    fine_luma = rng.normal(0.0, 14.0, size=(H_20MP // 2, W_20MP // 2)).astype(np.float32)
    fine_luma = cv2.resize(fine_luma, (W_20MP, H_20MP), interpolation=cv2.INTER_LINEAR)
    fine_luma = cv2.GaussianBlur(fine_luma, (0, 0), sigmaX=0.95, sigmaY=0.95)

    # 4. 极轻微传感器光子散粒底噪（如同正常低感 ISO 200 显影后状态）
    sensor_grain = rng.normal(0.0, 1.8, size=(H_20MP, W_20MP)).astype(np.float32)

    img = base + mid * 0.65 + (fine_luma + sensor_grain)[..., None]
    # 加入模拟校媒红色横幅与金色文字高频高饱和色块，检验 4:4:4 色度优势
    img[300:520, 800:2600] = np.array([198.0, 24.0, 30.0], dtype=np.float32)
    img[360:460:12, 900:2500:16] = np.array([245.0, 212.0, 58.0], dtype=np.float32)
    return np.clip(img, 0.0, 255.0).astype(np.uint8)


class TestSubExporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.test_root = WORK_TMP / 'suite_runs'
        if cls.test_root.exists():
            shutil.rmtree(cls.test_root, ignore_errors=True)
        cls.test_root.mkdir(parents=True, exist_ok=True)
        cls.natural_20mp = _make_natural_campus_20mp()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.test_root.exists():
            shutil.rmtree(cls.test_root, ignore_errors=True)

    def test_00_constants_sharpen_watermark_and_fast_estimate(self) -> None:
        """验证预设常量、温和亮度锐化无白边（±14 灰阶内）、右下角磨砂水印与 <12ms 体积估算。"""
        self.assertIn('2mb', TARGET_PRESETS)
        self.assertIn('5mb', TARGET_PRESETS)
        self.assertIn('10mb', TARGET_PRESETS)
        self.assertIn('original', TARGET_PRESETS)
        self.assertEqual(TARGET_PRESETS['5mb'][1], 4_980_000)
        self.assertEqual(TARGET_PRESETS['5mb'][2], 4_200_000)
        self.assertEqual(len(LONG_EDGE_OPTIONS), 4)
        self.assertEqual(len(SHARPEN_OPTIONS), 4)

        # 验证锐化过冲严格受限于 ±14 灰阶以内，且高对比阶跃边缘不出现白边爆顶
        step_edge = np.zeros((256, 256, 3), dtype=np.uint8)
        step_edge[:, :128] = 40
        step_edge[:, 128:] = 215
        sharpened = apply_output_sharpening(step_edge, 'high')
        diff = np.abs(sharpened.astype(np.int16) - step_edge.astype(np.int16))
        self.assertLessEqual(int(diff.max()), 14)
        self.assertGreater(int(diff.max()), 0)
        # 关闭时原样无修改
        off_res = apply_output_sharpening(step_edge, 'off')
        np.testing.assert_array_equal(off_res, step_edge)

        # 验证角标水印：空文本 0 开销返回原对象；非空文本仅修改右下角区域
        no_wm = apply_watermark(step_edge, '   ')
        self.assertIs(no_wm, step_edge)
        with_wm = apply_watermark(step_edge, '校园融媒中心 · Light AI')
        self.assertEqual(with_wm.shape, step_edge.shape)
        # 左上角完全不受影响，右下角发生变化
        np.testing.assert_array_equal(with_wm[:120, :120], step_edge[:120, :120])
        self.assertGreater(int(np.abs(with_wm[160:, 120:].astype(np.int16) - step_edge[160:, 120:].astype(np.int16)).sum()), 1000)

        # 验证 < 12ms 实时体积估算
        preview = cv2.resize(self.natural_20mp, (1920, 1280), interpolation=cv2.INTER_AREA)
        cfg = ExportConfig(target_preset='5mb')
        # 预热一次消除首次动态库符号绑定抖动
        _ = estimate_export_mb(preview, (W_20MP, H_20MP), cfg)
        t0 = time.perf_counter()
        est_mb = estimate_export_mb(preview, (W_20MP, H_20MP), cfg)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(dt_ms, 12.0, f'实时体积估算耗时 {dt_ms:.2f}ms 超过 12ms 阈值')
        self.assertGreaterEqual(est_mb, 4.0)
        self.assertLessEqual(est_mb, 4.98)

    def test_01_natural_20mp_hits_golden_5mb_band_with_srgb_icc(self) -> None:
        """测试 ①：常规自然纹理 20MP 图像在 5mb 模式下稳定落在 4.20–4.98 MB 且嵌入 sRGB ICC。"""
        cfg = ExportConfig(target_preset='5mb', watermark_enabled=True, watermark_text='青春校园融媒')
        jpeg_bytes, info = encode_target_jpeg(self.natural_20mp, cfg, srgb_icc=SRGB_ICC)

        self.assertGreaterEqual(
            info['bytes'], 4_200_000,
            f"期望自然 20MP 成片 >= 4.20 MB，实际为 {info['mb']:.3f} MB (Q={info['quality']}, sub={info['subsampling']})",
        )
        self.assertLessEqual(
            info['bytes'], 4_980_000,
            f"期望自然 20MP 成片 <= 4.98 MB，实际为 {info['mb']:.3f} MB",
        )
        self.assertLess(len(jpeg_bytes), 5_000_000)
        self.assertTrue(info['in_target_band'])
        self.assertEqual(info['scale_steps'], 0)
        self.assertEqual((info['width'], info['height']), (W_20MP, H_20MP))

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            self.assertEqual(im.size, (W_20MP, H_20MP))
            self.assertEqual(im.info.get('icc_profile'), SRGB_ICC)

    def test_02_solid_minimal_20mp_uses_q96_plus_without_padding(self) -> None:
        """测试 ②：纯色极简 20MP 图像以 Q96+ 高画质输出而不强行注水塞入填充字节。"""
        solid_20mp = np.full((H_20MP, W_20MP, 3), (236, 240, 245), dtype=np.uint8)
        cfg = ExportConfig(target_preset='5mb')
        jpeg_bytes, info = encode_target_jpeg(solid_20mp, cfg, srgb_icc=SRGB_ICC)

        self.assertGreaterEqual(info['quality'], 96)
        self.assertEqual(info['subsampling'], 0)
        self.assertEqual(info['scale_steps'], 0)
        # 20MP 纯色 JPEG 正常仅几百 KB，绝不应被无意义字节注水到 4.2MB+
        self.assertLess(info['bytes'], 1_200_000)
        self.assertFalse(info['in_target_band'])
        # 校验 JPEG 尾部为合法 EOI (0xFFD9)，之后无任何注水垃圾填充字节
        self.assertTrue(jpeg_bytes.endswith(b'\xff\xd9'))

    def test_03_high_entropy_noise_20mp_triggers_q72_and_downscale_strictly_under_5mb(self) -> None:
        """测试 ③：超高熵随机噪点 20MP 大图触发 Q72 下限 + 渐进微缩长边，严格 < 5,000,000 字节且 over_limit_count == 0。"""
        rng = np.random.default_rng(999)
        noise_20mp = rng.integers(0, 256, size=(H_20MP, W_20MP, 3), dtype=np.uint8)

        out_dir = self.test_root / 'case3_noise'
        cfg = ExportConfig(target_preset='5mb', min_quality=72)
        jobs = [BatchJob(index=0, path=out_dir / 'src_noise.NEF', params=EditParams())]

        report = run_batch_export(
            jobs=jobs,
            render_full_fn=lambda jb: (noise_20mp, 'RAW', PhotoMeta(iso=12800)),
            sidecar_xmp_fn=None,
            out_dir=out_dir,
            config=cfg,
            srgb_icc=SRGB_ICC,
        )

        self.assertEqual(report.ok_count, 1)
        self.assertEqual(report.over_limit_count, 0)
        res = report.items[0]
        self.assertTrue(res.ok)
        self.assertLessEqual(res.bytes_written, 4_980_000)
        self.assertLess(res.bytes_written, 5_000_000)
        self.assertGreaterEqual(res.quality, 72)
        # 验证触发了 0.90 渐进微缩长边
        self.assertLess(res.size[0], W_20MP)
        self.assertLess(res.size[1], H_20MP)
        assert res.output_path is not None
        self.assertEqual(res.output_path.stat().st_size, res.bytes_written)

    def test_04_exif_capture_time_kept_and_gps_34853_stripped(self) -> None:
        """测试 ④：EXIF 拍摄时间保留、Orientation 置 1，且 GPS 34853 被彻底清除（兼测元数据合成回退）。"""
        src_exif = Image.Exif()
        src_exif[271] = 'NIKON CORPORATION'
        src_exif[272] = 'NIKON Z 6_2'
        src_exif[274] = 6  # 原始竖拍旋转标记
        src_exif[306] = '2026:05:20 14:35:18'
        src_exif[0x8769] = {
            36867: '2026:05:20 14:35:18',
            34855: 640,
        }
        src_exif[34853] = {
            1: 'N',
            2: (31.0, 59.0, 12.5),
            3: 'E',
            4: (120.0, 53.0, 45.0),
        }
        raw_with_gps = src_exif.tobytes()

        meta = PhotoMeta(
            make='NIKON CORPORATION',
            model='NIKON Z 6_2',
            iso=640,
            capture_time='2026:05:20 14:35:18',
            exif_bytes=raw_with_gps,
        )
        sanitized = build_sanitized_exif(meta, keep_exif=True, strip_gps=True)
        self.assertGreater(len(sanitized), 0)

        small_img = np.full((120, 180, 3), 128, dtype=np.uint8)
        cfg = ExportConfig(target_preset='5mb', keep_exif=True, strip_gps=True)
        jpeg_bytes, _ = encode_target_jpeg(small_img, cfg, srgb_icc=SRGB_ICC, exif_bytes=sanitized)

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            ex = im.getexif()
            self.assertEqual(ex.get(271), 'NIKON CORPORATION')
            self.assertEqual(ex.get(272), 'NIKON Z 6_2')
            self.assertEqual(ex.get(274), 1)
            self.assertEqual(ex.get(306), '2026:05:20 14:35:18')
            sub_ifd = ex.get_ifd(0x8769)
            self.assertEqual(sub_ifd.get(36867), '2026:05:20 14:35:18')
            self.assertEqual(sub_ifd.get(34855), 640)
            # GPS 34853 必须彻底不存在
            self.assertNotIn(34853, ex)
            self.assertEqual(dict(ex.get_ifd(34853)), {})

        # 同时验证无原 exif_bytes 时基于 PhotoMeta 自动合成干净 EXIF，以及 keep_exif=False 返回空字节
        meta_synth = PhotoMeta(
            make='Canon', model='EOS R6m2', iso=1600, capture_time='2026-06-01 19:20:05', exif_bytes=b''
        )
        synth_bytes = build_sanitized_exif(meta_synth, keep_exif=True, strip_gps=True)
        ex_s = Image.Exif()
        ex_s.load(synth_bytes)
        self.assertEqual(ex_s.get(271), 'Canon')
        self.assertEqual(ex_s.get(305), 'Light AI')
        self.assertEqual(ex_s.get_ifd(0x8769).get(36867), '2026:06:01 19:20:05')
        self.assertEqual(ex_s.get_ifd(0x8769).get(34855), 1600)
        self.assertEqual(build_sanitized_exif(meta, keep_exif=False), b'')

    def test_05_rename_template_and_concurrent_zero_overwrite_collision(self) -> None:
        """测试 ⑤：重命名模板 {date}_{prefix}_{seq:03d} 与同名文件多线程并发导出零覆盖冲突（含 sidecar .NEF 保护）。"""
        stem = format_export_stem(
            '{date}_{prefix}_{seq:03d}',
            Path('DSC_0088.NEF'),
            seq=7,
            prefix='毕业典礼:晚会*精选?',
            capture_time='2026:06:18 19:30:00',
        )
        self.assertEqual(stem, '20260618_毕业典礼_晚会_精选_007')

        out_dir = self.test_root / 'case5_collision'
        out_dir.mkdir(parents=True, exist_ok=True)

        # 预先放置一个已存在的同名成片和原始 .NEF 文件，确保导出绝不覆盖已有内容
        pre_existing_jpg = out_dir / '20260618_校园融媒_固定重名.jpg'
        pre_existing_jpg.write_bytes(b'PRE_EXISTING_DO_NOT_TOUCH')
        orig_nef = out_dir / 'RAW_KEEP.NEF'
        orig_nef.write_bytes(b'ORIGINAL_NIKON_NEF_PAYLOAD_BYTES')

        # 8 个并发任务全部使用无序号的相同重命名模板，制造高强度并发命名碰撞
        cfg = ExportConfig(
            mode='jpg',
            target_preset='2mb',
            rename_template='{date}_{prefix}_固定重名',
            rename_prefix='校园融媒',
        )
        sample_rgb = np.full((320, 480, 3), 150, dtype=np.uint8)
        meta = PhotoMeta(capture_time='2026:06:18 10:00:00')
        jobs = [
            BatchJob(index=i, path=out_dir / f'DSC_{i:04d}.NEF', params=EditParams(), meta=meta)
            for i in range(8)
        ]

        report = run_batch_export(
            jobs=jobs,
            render_full_fn=lambda jb: (sample_rgb, 'RAW', jb.meta),
            sidecar_xmp_fn=None,
            out_dir=out_dir,
            config=cfg,
            srgb_icc=SRGB_ICC,
            max_workers=4,
        )

        self.assertEqual(report.ok_count, 8)
        self.assertEqual(report.failed_count, 0)
        # 已有文件字节必须分毫无损
        self.assertEqual(pre_existing_jpg.read_bytes(), b'PRE_EXISTING_DO_NOT_TOUCH')

        out_paths = [it.output_path for it in report.items]
        self.assertEqual(len(set(out_paths)), 8, '并发导出产生了重复路径冲突')
        self.assertNotIn(pre_existing_jpg, out_paths)
        for p in out_paths:
            assert p is not None
            self.assertTrue(p.is_file())
            self.assertGreater(p.stat().st_size, 500)

        # 同时验证 sidecar 模式同目录导出绝不覆盖源 RAW_KEEP.NEF，而是自动避让为 RAW_KEEP_1.NEF + .xmp
        sidecar_cfg = ExportConfig(mode='sidecar', rename_template='{orig}')
        sc_report = run_batch_export(
            jobs=[BatchJob(index=0, path=orig_nef, params=EditParams(), meta=meta)],
            render_full_fn=None,
            sidecar_xmp_fn=lambda jb: b'<?xml version="1.0"?><x:xmpmeta/>',
            out_dir=out_dir,
            config=sidecar_cfg,
            srgb_icc=SRGB_ICC,
        )
        self.assertEqual(sc_report.ok_count, 1)
        self.assertEqual(orig_nef.read_bytes(), b'ORIGINAL_NIKON_NEF_PAYLOAD_BYTES')
        self.assertTrue((out_dir / 'RAW_KEEP_1.NEF').is_file())
        self.assertTrue((out_dir / 'RAW_KEEP_1.xmp').is_file())
        self.assertEqual((out_dir / 'RAW_KEEP_1.NEF').read_bytes(), b'ORIGINAL_NIKON_NEF_PAYLOAD_BYTES')

    def test_06_batch_queue_skip_rejected_isolate_corrupted_and_retry_success(self) -> None:
        """测试 ⑥：混入损坏任务与 flag=-1 剔除项，验证剔除跳过、单张报错隔离及失败项一键重试成功。"""
        out_dir = self.test_root / 'case6_batch_retry'
        cfg = ExportConfig(
            mode='jpg',
            target_preset='5mb',
            rename_template='{date}_{prefix}_{seq:03d}',
            rename_prefix='融媒快讯',
        )
        meta = PhotoMeta(make='NIKON', model='Z6_2', iso=400, capture_time='2026:09:01 08:30:00')

        jobs = [
            BatchJob(index=0, path=Path('IMG_01.NEF'), params=EditParams(), meta=meta, flag=1),
            BatchJob(index=1, path=Path('IMG_02_REJECT.NEF'), params=EditParams(), meta=meta, flag=-1),
            BatchJob(index=2, path=Path('IMG_03_FLAKY.NEF'), params=EditParams(), meta=meta, flag=0),
            BatchJob(index=3, path=Path('IMG_04_FALLBACK.NEF'), params=EditParams(), meta=meta, flag=0),
            BatchJob(index=4, path=Path('IMG_05_REJECT.NEF'), params=EditParams(), meta=meta, flag=-1),
            BatchJob(index=5, path=Path('IMG_06.NEF'), params=EditParams(), meta=meta, flag=1),
        ]

        should_fail = {'flaky': True}
        render_calls: list[str] = []
        progress_events: list[tuple[int, int, str, float]] = []
        small_canvas = np.full((360, 540, 3), 180, dtype=np.uint8)

        def mock_render(jb: BatchJob):
            render_calls.append(jb.path.name)
            if 'FLAKY' in jb.path.name and should_fail['flaky']:
                raise RuntimeError('模拟 RAW 数据流临时读取损坏')
            src = '内嵌 JPEG' if 'FALLBACK' in jb.path.name else 'RAW'
            return small_canvas, src, jb.meta

        report1 = run_batch_export(
            jobs=jobs,
            render_full_fn=mock_render,
            sidecar_xmp_fn=None,
            out_dir=out_dir,
            config=cfg,
            srgb_icc=SRGB_ICC,
            progress_cb=lambda d, t, name, eta: progress_events.append((d, t, name, eta)),
            max_workers=3,
            skip_rejected=True,
        )

        # 验证 2 张 flag=-1 被跳过，3 张成功（其中 1 张内嵌预览回退），1 张报错被严格隔离
        self.assertEqual(report1.total_requested, 6)
        self.assertEqual(report1.skipped_rejected, 2)
        self.assertEqual(report1.ok_count, 3)
        self.assertEqual(report1.failed_count, 1)
        self.assertEqual(report1.fallback_count, 1)
        self.assertEqual(report1.over_limit_count, 0)
        self.assertEqual(len(progress_events), 4)
        self.assertNotIn('IMG_02_REJECT.NEF', render_calls)
        self.assertNotIn('IMG_05_REJECT.NEF', render_calls)

        summary1 = report1.summary_text()
        self.assertIn('已自动跳过剔除废片 2 张', summary1)
        self.assertIn('IMG_03_FLAKY.NEF', summary1)
        self.assertIsNotNone(report1.report_file)
        assert report1.report_file is not None
        self.assertTrue(report1.report_file.is_file())
        saved_json = json.loads(report1.report_file.read_text(encoding='utf-8'))
        self.assertEqual(saved_json['failed_count'], 1)

        # 修复故障后一键重试失败项：验证仅重跑失败的 1 张，不重复渲染已成功的 3 张
        render_calls.clear()
        should_fail['flaky'] = False
        report2 = retry_failed_items(
            report=report1,
            jobs=jobs,
            render_full_fn=mock_render,
            sidecar_xmp_fn=None,
            out_dir=out_dir,
            config=cfg,
            srgb_icc=SRGB_ICC,
        )

        self.assertEqual(render_calls, ['IMG_03_FLAKY.NEF'])
        self.assertEqual(report2.total_requested, 6)
        self.assertEqual(report2.skipped_rejected, 2)
        self.assertEqual(report2.ok_count, 4)
        self.assertEqual(report2.failed_count, 0)
        self.assertEqual(report2.fallback_count, 1)
        for it in report2.items:
            self.assertTrue(it.ok)
            assert it.output_path is not None
            self.assertTrue(it.output_path.is_file())


if __name__ == '__main__':
    unittest.main(verbosity=2)
