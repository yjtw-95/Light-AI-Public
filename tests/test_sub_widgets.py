"""右侧精简调色交互控件离屏单元测试与组合截图渲染验证。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

ROOT_DIR = Path(__file__).resolve().parents[1]
TMP_UI_DIR = ROOT_DIR / 'work' / 'tmp_ui'
TMP_UI_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ['TEMP'] = str(TMP_UI_DIR)
os.environ['TMP'] = str(TMP_UI_DIR)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / 'src'))

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QFontDatabase, QImage, QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from src.edit_state import CURVE_PRESETS, MaskLayer
from src.curve_hsl_widgets import (
    CollapsibleSection,
    HSLMixerWidget,
    MaskPanelWidget,
    SyncModulesDialog,
    ToneCurveWidget,
    pchip_lut,
)
from src.widgets import STYLE


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        for font_file in (
            r'C:\Windows\Fonts\msyh.ttc',
            r'C:\Windows\Fonts\msyhbd.ttc',
            r'C:\Windows\Fonts\consola.ttf',
            r'C:\Windows\Fonts\seguisym.ttf',
            r'C:\Windows\Fonts\segoeui.ttf',
        ):
            if os.path.exists(font_file):
                QFontDatabase.addApplicationFont(font_file)
        app.setStyleSheet(STYLE)
    return app


def _send_mouse(widget: QWidget, etype: QEvent.Type, pos: QPointF, button: Qt.MouseButton, buttons: Qt.MouseButtons):
    gpos = widget.mapToGlobal(pos.toPoint())
    ev = QMouseEvent(etype, pos, QPointF(gpos), button, buttons, Qt.NoModifier)
    QApplication.sendEvent(widget, ev)


class TestSubWidgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _get_app()

    def test_01_pchip_lut_monotonic_and_bounds(self):
        # 1. 默认线性点集精确返回线性斜坡
        linear = pchip_lut(((0.0, 0.0), (1.0, 1.0)), n=256)
        expected = np.linspace(0, 1, 256, dtype=np.float32)
        self.assertEqual(linear.dtype, np.float32)
        self.assertEqual(linear.shape, (256,))
        np.testing.assert_array_equal(linear, expected)

        # 2. 内置预设与剧烈 S 曲线 / 提暗部台阶曲线：无越界、严格单调不发生过冲振铃
        test_curves = [
            CURVE_PRESETS['soft_contrast']['rgb'],
            CURVE_PRESETS['film']['rgb'],
            CURVE_PRESETS['bright_clear']['rgb'],
            ((0.0, 0.08), (0.15, 0.10), (0.50, 0.52), (0.85, 0.94), (1.0, 0.97)),
            # 陡峭台阶 + 平坦区测试（普通三次样条极易过冲，PCHIP 必须 0 过冲）
            ((0.0, 0.0), (0.30, 0.0), (0.38, 0.90), (0.75, 0.90), (1.0, 1.0)),
        ]
        for pts in test_curves:
            lut = pchip_lut(pts, n=256)
            self.assertEqual(lut.dtype, np.float32)
            self.assertEqual(len(lut), 256)
            self.assertTrue(np.all(np.isfinite(lut)))
            self.assertGreaterEqual(float(lut.min()), 0.0)
            self.assertLessEqual(float(lut.max()), 1.0)

        # 对单调不减控制点集，验证 PCHIP 输出严格单调不减（允许 1e-6 浮点舍入容差）
        mono_pts = ((0.0, 0.0), (0.25, 0.05), (0.5, 0.65), (0.75, 0.92), (1.0, 1.0))
        mono_lut = pchip_lut(mono_pts, n=512)
        diffs = np.diff(mono_lut)
        self.assertGreaterEqual(float(diffs.min()), -1e-6)
        # 平坦区绝不过冲超过邻点值
        step_lut = pchip_lut(((0.0, 0.2), (0.4, 0.2), (0.6, 0.8), (1.0, 0.8)), n=256)
        self.assertGreaterEqual(float(step_lut.min()), 0.2 - 1e-6)
        self.assertLessEqual(float(step_lut.max()), 0.8 + 1e-6)

    def test_02_collapsible_section(self):
        sec = CollapsibleSection('色调曲线', expanded=False, has_toggle=True)
        inner_lbl = QLabel('曲线内容')
        sec.add_widget(inner_lbl)
        sub_row = QHBoxLayout()
        sub_row.addWidget(QLabel('子布局项'))
        sec.add_layout(sub_row)
        sec.resize(300, 120)
        sec.show()
        self.app.processEvents()

        toggled_events: list[bool] = []
        sec.toggledEnabled.connect(toggled_events.append)

        self.assertFalse(sec.is_expanded())
        self.assertTrue(sec.content_widget.isHidden())
        self.assertIn('▶', sec.header_btn.text())
        self.assertTrue(sec.is_module_enabled())
        self.assertIn('● 启用', sec.toggle_btn.text())

        # 点击左侧标题展开，不触发开关信号
        sec.header_btn.click()
        self.assertTrue(sec.is_expanded())
        self.assertFalse(sec.content_widget.isHidden())
        self.assertIn('▼', sec.header_btn.text())
        self.assertEqual(toggled_events, [])

        # 点击右侧开关按钮：切换模块开闭，但不误折叠面板
        sec.toggle_btn.click()
        self.assertFalse(sec.is_module_enabled())
        self.assertIn('○ 已关', sec.toggle_btn.text())
        self.assertEqual(toggled_events, [False])
        self.assertTrue(sec.is_expanded())

        # set_module_enabled 静默更新，不循环触发信号
        sec.set_module_enabled(True)
        self.assertTrue(sec.is_module_enabled())
        self.assertIn('● 启用', sec.toggle_btn.text())
        self.assertEqual(toggled_events, [False])

        # 角标显示与清空
        sec.set_badge('已修改')
        self.assertFalse(sec.badge_label.isHidden())
        self.assertEqual(sec.badge_label.text(), '已修改')
        sec.set_badge('')
        self.assertTrue(sec.badge_label.isHidden())
        sec.close()

    def test_03_tone_curve_widget(self):
        w = ToneCurveWidget()
        w.resize(280, 270)
        w.show()
        self.app.processEvents()

        lives: list[tuple] = []
        commits: list[tuple] = []
        w.liveChanged.connect(lambda *args: lives.append(args))
        w.commitChanged.connect(lambda *args: commits.append(args))

        # 1. set_curves 静默刷新不发信号
        w.set_curves(
            'soft_contrast',
            CURVE_PRESETS['soft_contrast']['rgb'],
            ((0.0, 0.0), (1.0, 1.0)),
            ((0.0, 0.0), (1.0, 1.0)),
            ((0.0, 0.0), (1.0, 1.0)),
        )
        self.assertEqual(len(lives), 0)
        self.assertEqual(len(commits), 0)

        # 2. 切换预设触发信号
        idx_film = w.preset_combo.findData('film')
        w.preset_combo.setCurrentIndex(idx_film)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[-1][0], 'film')
        self.assertEqual(commits[-1][1], CURVE_PRESETS['film']['rgb'])

        # 3. 重置回线性
        w.reset_btn.click()
        self.assertEqual(commits[-1][0], 'linear')
        self.assertEqual(w.channel_points('rgb'), ((0.0, 0.0), (1.0, 1.0)))

        # 4. 空白处左键点击新增点并拖拽 -> 松开提交，自动切到 custom
        lives.clear()
        commits.clear()
        canvas = w.canvas
        p_add = canvas.norm_to_pixel(0.45, 0.55)
        p_drag = canvas.norm_to_pixel(0.48, 0.68)
        _send_mouse(canvas, QEvent.Type.MouseButtonPress, p_add, Qt.LeftButton, Qt.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseMove, p_drag, Qt.NoButton, Qt.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, p_drag, Qt.LeftButton, Qt.NoButton)

        self.assertGreaterEqual(len(lives), 2)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[-1][0], 'custom')
        self.assertEqual(w.preset_combo.currentData(), 'custom')
        rgb_pts = w.channel_points('rgb')
        self.assertEqual(len(rgb_pts), 3)
        self.assertAlmostEqual(rgb_pts[1][0], 0.48, delta=0.02)
        self.assertAlmostEqual(rgb_pts[1][1], 0.68, delta=0.02)

        # 5. 拖拽左端点时锁死 x=0.0，仅上下移动 y（暗部微提）
        p_left0 = canvas.norm_to_pixel(0.0, 0.0)
        p_left1 = canvas.norm_to_pixel(0.25, 0.12)  # 故意向右拉，验证 x 仍锁死 0.0
        _send_mouse(canvas, QEvent.Type.MouseButtonPress, p_left0, Qt.LeftButton, Qt.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseMove, p_left1, Qt.NoButton, Qt.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, p_left1, Qt.LeftButton, Qt.NoButton)
        self.assertEqual(w.channel_points('rgb')[0][0], 0.0)
        self.assertAlmostEqual(w.channel_points('rgb')[0][1], 0.12, delta=0.02)

        # 6. 端点右键或双击均不可删除；中间点右键点击可删除
        p_end = canvas.norm_to_pixel(*w.channel_points('rgb')[0])
        _send_mouse(canvas, QEvent.Type.MouseButtonPress, p_end, Qt.RightButton, Qt.RightButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, p_end, Qt.RightButton, Qt.NoButton)
        self.assertEqual(len(w.channel_points('rgb')), 3)

        # 相邻 dx < 0.025 处点击不会重复插点
        mid_pt = w.channel_points('rgb')[1]
        p_too_close = canvas.norm_to_pixel(mid_pt[0] + 0.01, 0.25)
        _send_mouse(canvas, QEvent.Type.MouseButtonPress, p_too_close, Qt.LeftButton, Qt.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, p_too_close, Qt.LeftButton, Qt.NoButton)
        self.assertEqual(len(w.channel_points('rgb')), 3)

        p_mid = canvas.norm_to_pixel(*mid_pt)
        commits.clear()
        _send_mouse(canvas, QEvent.Type.MouseButtonPress, p_mid, Qt.RightButton, Qt.RightButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, p_mid, Qt.RightButton, Qt.NoButton)
        self.assertEqual(len(w.channel_points('rgb')), 2)
        self.assertEqual(len(commits), 1)

        # 7. 切换到红通道新增点并测试左键双击删除 + 最多 12 点限制
        w.channel_buttons['r'].click()
        self.assertEqual(w.active_channel, 'r')
        for x_norm in np.linspace(0.06, 0.94, 15):
            pt = canvas.norm_to_pixel(float(x_norm), 0.5)
            _send_mouse(canvas, QEvent.Type.MouseButtonPress, pt, Qt.LeftButton, Qt.LeftButton)
            _send_mouse(canvas, QEvent.Type.MouseButtonRelease, pt, Qt.LeftButton, Qt.NoButton)
        self.assertLessEqual(len(w.channel_points('r')), 12)
        before_cnt = len(w.channel_points('r'))
        target_mid = canvas.norm_to_pixel(*w.channel_points('r')[2])
        _send_mouse(canvas, QEvent.Type.MouseButtonDblClick, target_mid, Qt.LeftButton, Qt.LeftButton)
        _send_mouse(canvas, QEvent.Type.MouseButtonRelease, target_mid, Qt.LeftButton, Qt.NoButton)
        self.assertEqual(len(w.channel_points('r')), before_cnt - 1)
        w.close()

    def test_04_hsl_mixer_widget(self):
        w = HSLMixerWidget()
        w.resize(280, 260)
        w.show()
        self.app.processEvents()

        lives: list[tuple] = []
        commits: list[tuple] = []
        w.liveChanged.connect(lambda h, s, l: lives.append((h, s, l)))
        w.commitChanged.connect(lambda h, s, l: commits.append((h, s, l)))

        # 静默设置 HSL
        hue_in = (10.0, -20.0, 0.0, 5.0, 0.0, -15.0, 0.0, 8.0)
        sat_in = (0.0, 25.0, 30.0, -10.0, 0.0, 12.0, 0.0, 0.0)
        lum_in = (0.0, 0.0, -12.0, 0.0, 18.0, 0.0, 0.0, -5.0)
        w.set_hsl(hue_in, sat_in, lum_in)
        self.assertEqual(len(lives), 0)
        self.assertEqual(len(commits), 0)
        self.assertEqual(w.sliders[0].value(), 10)
        self.assertEqual(w.value_labels[0].text(), '+10')
        self.assertEqual(w.value_labels[1].text(), '-20')

        # 切换饱和度维度并拖动修改
        w.mode_buttons['sat'].click()
        self.assertEqual(w.current_mode, 'sat')
        self.assertEqual(w.sliders[1].value(), 25)

        w.sliders[1].setValue(45)
        w.sliders[1].sliderReleased.emit()
        self.assertEqual(len(lives), 1)
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[-1][1][1], 45.0)
        self.assertEqual(commits[-1][0], hue_in)  # 其他维度完好保留

        # 左键双击单个滑块归零
        commits.clear()
        s1 = w.sliders[1]
        center = QPointF(s1.width() / 2.0, s1.height() / 2.0)
        _send_mouse(s1, QEvent.Type.MouseButtonDblClick, center, Qt.LeftButton, Qt.LeftButton)
        _send_mouse(s1, QEvent.Type.MouseButtonRelease, center, Qt.LeftButton, Qt.NoButton)
        self.assertEqual(s1.value(), 0)
        self.assertEqual(w.value_labels[1].text(), '+0')
        self.assertEqual(len(commits), 1)
        self.assertEqual(commits[-1][1][1], 0.0)

        # 验证滚轮事件被 ignore() 防误触
        wheel_ev = QWheelEvent(
            center,
            QPointF(s1.mapToGlobal(center.toPoint())),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(s1, wheel_ev)
        self.assertFalse(wheel_ev.isAccepted())
        self.assertEqual(s1.value(), 0)

        # 重置当前维度与全部维度
        w.reset_btn.click()  # 当前 sat 维度非零项归零
        self.assertEqual(w.current_tuples()[1], (0.0,) * 8)
        w.reset_btn.click()  # 当前维度已全零，再次点击重置全部 HSL
        self.assertEqual(w.current_tuples(), ((0.0,) * 8, (0.0,) * 8, (0.0,) * 8))
        w.close()

    def test_05_mask_panel_widget(self):
        w = MaskPanelWidget()
        w.resize(290, 420)
        w.show()
        self.app.processEvents()

        live_masks: list[tuple[MaskLayer, ...]] = []
        commit_masks: list[tuple[MaskLayer, ...]] = []
        overlays: list[tuple[bool, str]] = []
        selected_ids: list[str] = []

        w.masksLiveChanged.connect(live_masks.append)
        w.masksCommitChanged.connect(commit_masks.append)
        w.overlayToggled.connect(lambda flag, lid: overlays.append((flag, lid)))
        w.selectedMaskChanged.connect(selected_ids.append)

        self.assertIsNone(w.selected_layer())
        self.assertFalse(w.is_overlay_enabled())

        # 新建主体蒙版（skin_cb 必须可用）
        w.add_buttons['subject'].click()
        layer_subj = w.selected_layer()
        self.assertIsNotNone(layer_subj)
        self.assertEqual(layer_subj.kind, 'subject')
        self.assertTrue(w.skin_cb.isEnabled())
        self.assertEqual(len(commit_masks), 1)
        self.assertEqual(selected_ids[-1], layer_subj.id)

        # 新建天空蒙版（skin_cb 必须禁用）
        w.add_buttons['sky'].click()
        layer_sky = w.selected_layer()
        self.assertIsNotNone(layer_sky)
        self.assertEqual(layer_sky.kind, 'sky')
        self.assertFalse(w.skin_cb.isEnabled())
        self.assertEqual(len(w.current_masks()), 2)

        # 开启红色蒙版叠加预览
        w.overlay_cb.setChecked(True)
        self.assertTrue(w.is_overlay_enabled())
        self.assertEqual(overlays[-1], (True, layer_sky.id))

        # 调整局部曝光 (-200..+200 -> -2.00..+2.00 EV) 与局部阴影
        exp_slider = w.param_sliders['exposure']
        exp_slider.setValue(125)
        exp_slider.sliderReleased.emit()
        self.assertAlmostEqual(w.selected_layer().exposure, 1.25, places=3)

        sh_slider = w.param_sliders['shadows']
        sh_slider.setValue(40)
        sh_slider.sliderReleased.emit()
        self.assertEqual(w.selected_layer().shadows, 40.0)

        # 双击局部阴影滑块归零
        c_pt = QPointF(sh_slider.width() / 2.0, sh_slider.height() / 2.0)
        _send_mouse(sh_slider, QEvent.Type.MouseButtonDblClick, c_pt, Qt.LeftButton, Qt.LeftButton)
        _send_mouse(sh_slider, QEvent.Type.MouseButtonRelease, c_pt, Qt.LeftButton, Qt.NoButton)
        self.assertEqual(w.selected_layer().shadows, 0.0)

        # 反选与羽化
        w.invert_cb.setChecked(True)
        w.feather_slider.setValue(60)
        w.feather_slider.sliderReleased.emit()
        self.assertTrue(w.selected_layer().invert)
        self.assertEqual(w.selected_layer().feather, 60.0)

        # 重置本层参数（仅清零 6 项调色参数，保留图层）
        w.reset_layer_btn.click()
        self.assertEqual(w.selected_layer().exposure, 0.0)
        self.assertTrue(w.selected_layer().invert)

        # 切回第一层并删除第二层
        w.layer_rows[0].select_btn.click()
        self.assertEqual(w.selected_layer().id, layer_subj.id)
        w.layer_rows[1].delete_btn.click()
        self.assertEqual(len(w.current_masks()), 1)

        # set_masks 静默同步不发修改信号
        prev_commit_count = len(commit_masks)
        prev_live_count = len(live_masks)
        m_radial = MaskLayer(kind='radial', name='径向渐变', exposure=-0.5)
        w.set_masks((m_radial,))
        self.assertEqual(len(commit_masks), prev_commit_count)
        self.assertEqual(len(live_masks), prev_live_count)
        self.assertEqual(w.selected_layer().id, m_radial.id)
        self.assertEqual(w.param_sliders['exposure'].value(), -50)
        w.close()

    def test_06_sync_modules_dialog(self):
        # M == 0 时禁用第二项单选框
        dlg0 = SyncModulesDialog(None, total_active_count=18, starred_or_picked_count=0)
        groups0, target0 = dlg0.selected_result()
        self.assertEqual(groups0, {'wb', 'basic', 'hsl', 'curve', 'geo'})
        self.assertNotIn('crop', groups0)
        self.assertNotIn('masks', groups0)
        self.assertEqual(target0, 'active')
        self.assertFalse(dlg0.radio_flagged.isEnabled())

        # M > 0 时测试全选、清空与目标切换
        dlg1 = SyncModulesDialog(None, total_active_count=30, starred_or_picked_count=7)
        self.assertTrue(dlg1.radio_flagged.isEnabled())
        dlg1.select_all_btn.click()
        g_all, _ = dlg1.selected_result()
        self.assertEqual(g_all, {'wb', 'basic', 'hsl', 'curve', 'geo', 'crop', 'masks'})

        dlg1.clear_all_groups()
        g_empty, _ = dlg1.selected_result()
        self.assertEqual(g_empty, set())

        dlg1.group_checks['wb'].setChecked(True)
        dlg1.group_checks['masks'].setChecked(True)
        dlg1.radio_flagged.setChecked(True)
        g_sel, target_sel = dlg1.selected_result()
        self.assertEqual(g_sel, {'wb', 'masks'})
        self.assertEqual(target_sel, 'flagged')

    def test_07_offscreen_composite_screenshot(self):
        board = QWidget()
        board.setStyleSheet(STYLE + ' QWidget#boardRoot { background: #181a1e; }')
        board.setObjectName('boardRoot')
        outer = QHBoxLayout(board)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(14)

        # 左列：色调曲线 + HSL 混色器手风琴
        col1 = QVBoxLayout()
        col1.setSpacing(10)

        sec_curve = CollapsibleSection('色调曲线', expanded=True, has_toggle=True)
        sec_curve.set_badge('胶片感')
        curve_w = ToneCurveWidget()
        curve_w.set_curves(
            'film',
            CURVE_PRESETS['film']['rgb'],
            ((0.0, 0.0), (0.5, 0.54), (1.0, 1.0)),
            ((0.0, 0.0), (1.0, 1.0)),
            ((0.0, 0.02), (0.5, 0.47), (1.0, 0.98)),
        )
        sec_curve.add_widget(curve_w)
        col1.addWidget(sec_curve)

        sec_hsl = CollapsibleSection('HSL / 颜色混色器', expanded=True, has_toggle=True)
        sec_hsl.set_badge('已修改')
        hsl_w = HSLMixerWidget()
        hsl_w.set_hsl(
            (4.0, -6.0, 0.0, 8.0, 0.0, -10.0, 0.0, 0.0),
            (12.0, 18.0, -15.0, 20.0, 10.0, 25.0, -8.0, 5.0),
            (0.0, 8.0, 0.0, -5.0, 0.0, -12.0, 0.0, 0.0),
        )
        hsl_w.set_mode('sat')
        sec_hsl.add_widget(hsl_w)
        col1.addWidget(sec_hsl)
        col1.addStretch(1)
        outer.addLayout(col1, 1)

        # 右列：智能蒙版面板 + 折叠示例 + 批量同步弹窗预览
        col2 = QVBoxLayout()
        col2.setSpacing(10)

        sec_mask = CollapsibleSection('局部蒙版调色', expanded=True, has_toggle=True)
        sec_mask.set_badge('2 个蒙版')
        mask_w = MaskPanelWidget()
        mask_w.set_masks(
            (
                MaskLayer(
                    kind='subject',
                    name='主体/人物',
                    exposure=0.35,
                    shadows=22.0,
                    clarity=12.0,
                ),
                MaskLayer(
                    kind='sky',
                    name='天空',
                    exposure=-0.45,
                    highlights=-35.0,
                    temp=-14.0,
                    saturation=16.0,
                ),
            )
        )
        sec_mask.add_widget(mask_w)
        col2.addWidget(sec_mask)

        sec_folded = CollapsibleSection('透视与镜头校正', expanded=False, has_toggle=True)
        sec_folded.set_module_enabled(False)
        col2.addWidget(sec_folded)

        sync_dlg = SyncModulesDialog(board, total_active_count=42, starred_or_picked_count=12)
        sync_dlg.setWindowFlags(Qt.Widget)
        col2.addWidget(sync_dlg)
        col2.addStretch(1)
        outer.addLayout(col2, 1)

        board.resize(780, 960)
        board.show()
        self.app.processEvents()

        pix = board.grab()
        expected_w, expected_h = board.width(), board.height()
        out_path = TMP_UI_DIR / 'widgets_check.png'
        if out_path.exists():
            out_path.unlink()
        saved = pix.save(str(out_path), 'PNG')
        board.close()

        self.assertTrue(saved)
        self.assertTrue(out_path.exists())
        self.assertGreater(out_path.stat().st_size, 4096)

        img = QImage(str(out_path))
        self.assertFalse(img.isNull())
        self.assertEqual(img.width(), expected_w)
        self.assertEqual(img.height(), expected_h)


if __name__ == '__main__':
    unittest.main(verbosity=2)
