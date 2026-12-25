"""v0.4.1 导出、裁切与预设回归。真实 NEF 用例仅在本地有样片时运行。"""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'src'))
import exporter
from app import Window
from auto_campus import normalize_venue_hint
from edit_state import EditParams
from exporter import BatchJob, ExportConfig, run_batch_export
from model import Reference
from presets import PresetManager
from proxy_cache import ProxyCacheManager
from render import build_rich_xmp


def fields(xml):
    element = ET.fromstring(xml).find('.//{*}Description')
    return {k.split('}')[-1]: v for k, v in element.attrib.items()}


class StabilityTests(unittest.TestCase):
    def setUp(self):
        (BASE / 'work').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=BASE / 'work')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        guard = patch.object(exporter, 'PROJECT', self.root)
        guard.start()
        self.addCleanup(guard.stop)

    def test_save_reload_sync_and_default(self):
        path = self.root / 'presets.json'
        store = PresetManager(path)
        for base, venue in [('indoor_meeting', 'lecture_hall'), ('stage_evening', 'gymnasium'),
                            ('youth_theater', 'youth_theater'), ('outdoor_sunny', 'outdoor')]:
            key = store.save_new_preset('风格', EditParams(preset_id=base, exposure=.25))
            loaded = PresetManager(path).get_params(key)
            self.assertEqual(loaded.preset_id, key)
            self.assertEqual(loaded.exposure, .25)
            synced = EditParams().copy_groups_from(loaded, {'basic'})
            store.set_as_default(synced)
            default = PresetManager(path).get_default_params()
            self.assertEqual(normalize_venue_hint(default.venue_hint), venue)
        legacy = EditParams.from_dict({'preset_id': 'user_9'})
        self.assertEqual(normalize_venue_hint(legacy.venue_hint), 'auto')

    def test_crop_xmp(self):
        p = EditParams(crop_box=(.1, .2, .9, .75), crop_aspect='free')
        attrs = fields(build_rich_xmp(p, full_wh=(4000, 3000)))
        self.assertEqual(attrs['HasCrop'], 'True')
        self.assertEqual(tuple(float(attrs['Crop' + k]) for k in ('Left','Top','Right','Bottom')), p.crop_box)
        self.assertEqual(fields(build_rich_xmp(p.with_updates(geo_enabled=False)))['HasCrop'], 'False')
        wide = fields(build_rich_xmp(EditParams(crop_aspect='16:9'), full_wh=(3000, 4000)))
        self.assertAlmostEqual(float(wide['CropBottom']) - float(wide['CropTop']), 3000 / 4000 * 9 / 16)

    def test_real_xmp_after_eviction(self):
        path = next((BASE / 'data/photos/第04组').glob('*.NEF'), None)
        if path is None:
            self.skipTest('无本地 NEF')
        mgr = ProxyCacheManager(Reference(), max_entries=24)
        window = SimpleNamespace(proxy_mgr=mgr)
        job = BatchJob(0, path, EditParams())
        entry = mgr.build_stage2_proxy(path)
        warm = Window._export_xmp(window, job)
        self.assertNotEqual(float(fields(warm)['Exposure2012']), 0)
        # 只模拟其余 24 个键，复用像素数组以限制测试内存。
        for i in range(24):
            mgr.put(self.root / str(i), entry)
        self.assertIsNone(mgr.get(path))
        cold = Window._export_xmp(window, job)
        self.assertEqual(warm, cold)
        self.assertIsNotNone(mgr.get(self.root / '0'))
        print('第04组缓存淘汰前后 XMP 一致，曝光', fields(cold)['Exposure2012'])

    def test_memory_recovery_and_progress(self):
        jobs = [BatchJob(i, self.root / f'photo{i}.jpg', EditParams()) for i in range(4)]
        calls = [0] * len(jobs)
        progress = []

        def render(job):
            i = job.index
            calls[i] += 1
            if i == 1 and calls[i] == 1:
                raise MemoryError()
            if i == 2:
                raise ValueError('bad photo')
            if i == 3:
                raise RuntimeError('OpenCV: Insufficient memory')
            return np.zeros((64, 96, 3), dtype=np.uint8), 'JPG', None

        with patch.object(exporter, '_available_ram_gb', return_value=1.0):
            self.assertEqual(exporter._worker_budget(jobs, 'jpg'), 1)
        report = run_batch_export(
            jobs, render, None, self.root / 'out', ExportConfig(rename_template='{seq:03d}'),
            b'', max_workers=2, progress_cb=lambda done, *_: progress.append(done)
        )
        self.assertEqual(calls, [1, 2, 1, 2])
        self.assertEqual(progress, [1, 2, 3, 4])
        self.assertEqual([r.ok for r in report.items], [True, True, False, False])
        self.assertEqual(report.items[1].output_path.stem, '002')
        self.assertTrue(report.items[1].memory_retry)
        self.assertEqual(len(list((self.root / 'out').glob('*.jpg'))), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
