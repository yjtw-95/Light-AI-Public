r"""Light AI · 高校融媒体极速工作台 v0.2 主界面（极简通俗 · 渐进式专业精修版）：
- 极简三步上手：拖入照片 → 点选场馆大按钮（AI 自动 / 校内剧场 / 报告厅 / 体育馆）或 6 根大白话快速滑块 → 一键导出 ≤5MB 合规成片
- 随时可退回：工作台左上角常驻「← 返回首页」，彻底移除首页无价值的开发参考样片入口
- 藏而不删的专业能力：点击「展开专业精修」即可按需调用完整 15 项光影降噪、Upright 梯形透视、8 色 HSL、色调曲线、ONNX 智能局部蒙版与直方图溢出警告
- 极简导出弹窗：默认仅需确认「导出范围 + 水印（团队 / 个人  / 双文件夹同出）+ 姓名重命名」，高级体积/令牌/侧车选项按需展开
"""
from __future__ import annotations
import json, os, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from render import *
from widgets import *
from edit_state import (
    CROP_ASPECTS, CURVE_PRESETS, EditParams, MaskLayer, PhotoMeta,
    UPRIGHT_MODES, UndoRedoStack, UprightEstimate,
)
from color_pipeline import (
    SRGB_PROFILE_BYTES, apply_color_pipeline, decode_linear_photo,
    extract_quick_preview, fast_content_key, get_opencl_status,
    linear_to_srgb_u8, match_reference_look, sample_wb_neutral, srgb_u8_to_linear,
)
from face_strip import FaceCloseUpStrip, extract_face_closeups
from geometry import apply_geometry, detect_upright
from preset_learner import learn_preset_from_folder
from presets import PresetManager
from project_store import ProjectStore
import nikon
from proxy_cache import ProxyCacheManager, ProxyEntry
from smart_cull import CullItemInput, CullSummary, run_smart_cull
from exporter import (
    BatchJob, ExportConfig, ExportReport, LONG_EDGE_OPTIONS, LR_NAMING_PRESETS,
    SHARPEN_OPTIONS, TARGET_PRESETS, WATERMARK_ANCHORS,
    _find_watermark_file, WATERMARK_MODES, estimate_export_mb, format_export_stem, retry_failed_items,
    run_batch_export,
)
from curve_hsl_widgets import (
    CollapsibleSection, HSLMixerWidget, MaskPanelWidget, SyncModulesDialog, ToneCurveWidget,
)

from PySide6.QtCore import QObject, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QFileDialog, QGridLayout, QInputDialog, QLineEdit, QListView, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar, QRadioButton,
    QScrollArea, QSpinBox, QStackedWidget,
)

from event_ui import EventTools, matches, recipe_for, adjusted
from event_grade import measure, LEVELS
from auto_campus import normalize_venue_hint

APP_VERSION = 'v0.5.3'
DIM = 'color:#989ca7;font-size:12px'
BOLD = 'font-weight:600;font-size:13px'
SUPPORTED = SUPPORTED_EXTS

QUICK_VENUE_BUTTONS: list[tuple[str, str, str]] = [
    ('campus_auto', 'AI 自动识别', '自动分辨校内剧场、报告厅、体育馆与户外场景并匹配最佳光影肤色'),
    ('youth_theater', '校内剧场', '校内剧场专调：清爽去黄净肤、红绒暗席稳黑、主屏与两侧蓝屏护字'),
    ('indoor_meeting', '报告厅', '图书馆/学院报告厅专调：剥离木墙黄气、白椅套净白、黑西装提亮并自动拉正'),
    ('stage_evening', '体育馆', '室内体育馆专调：抗冷补洋红去球场顶灯青绿气、强压射灯高光、提亮看台阴影'),
]


@dataclass(eq=False)
class Photo:
    path: Path
    params: EditParams = field(default_factory=EditParams)
    history: UndoRedoStack = field(default_factory=UndoRedoStack)
    flag: int = 0                  # 1: 保留, 0: 未标, -1: 剔除
    rating: int = 0                # 0..5 星标
    scene: int = 0                 # 兼容 v0.1 场景索引
    x: object = None               # 兼容 v0.1 18 维特征向量
    source: str = ''
    err: str = ''
    err_kind: str = ''
    diag: object = None
    full_diag: object = None
    meta: PhotoMeta | None = None
    full_wh: tuple[int, int] | None = None
    content_key: str = ''
    thumb_im: object = None
    quick_im: object = None
    upright_est: UprightEstimate | None = None
    auto_tags: list[str] = field(default_factory=list)
    est_mb: float = 0.0
    cull_group_id: int = 0
    cull_reason: str = ''
    stage2_ready: bool = False
    item: object = None
    reading: object = None
    baseline: dict | None = None
    decision: object = None
    review: int = -1

    @property
    def level(self):
        return self.review if self.review >= 0 else self.decision.level if self.decision else -1

    @property
    def values(self) -> tuple:
        """兼容 v0.1 smoke 测试的 7 元组视图 (strength, ev_hundredths, contrast, highlights, shadows, temp, sat)。"""
        p = self.params
        return (
            round(p.strength),
            round(p.exposure * 100),
            round(p.contrast),
            round(p.highlights),
            round(p.shadows),
            round(p.temp),
            round(p.saturation),
        )

    @values.setter
    def values(self, v: tuple):
        if len(v) >= 7:
            self.params = self.params.with_updates(
                strength=float(v[0]),
                exposure=float(v[1]) / 100.0,
                contrast=float(v[2]),
                highlights=float(v[3]),
                shadows=float(v[4]),
                temp=float(v[5]),
                saturation=float(v[6]),
            )


class Bus(QObject):
    stage1 = Signal(object, object)        # (Photo, result_or_exc)
    stage2 = Signal(object, object)        # (Photo, ProxyEntry_or_exc)
    rendered = Signal(int, object)         # (seq, payload_or_err)
    full1to1_ready = Signal(int, object, object)  # (seq, Photo, full_rgb_u8_or_err)
    progress = Signal(int, int, str)       # (done, total, text)
    export_done = Signal(object, object, object)  # (ExportReport, list[BatchJob], ExportConfig)
    learned = Signal(object)
    learn_progress = Signal(int, int)
    cull_done = Signal(object)             # CullSummary or str error


class Export(QDialog):
    """极简三步导出弹窗：默认只看「导出哪些 + 水印 + 姓名重命名」，复杂参数折叠至高级选项。"""

    def __init__(self, parent, photos: list[Photo], saved_prefs: dict | None = None):
        super().__init__(parent)
        self.setWindowTitle('导出成片')
        self.setFixedWidth(576)
        self.photos = photos
        self.chosen: list[Photo] = []
        prefs = saved_prefs or {}

        v = box(self, True, 18, 10)
        v.addWidget(label('导出照片', 'font-size:18px;font-weight:600'))

        # 1. 导出哪些照片
        active_all = [r for r in photos if not r.err and r.flag != -1]
        picked_all = [r for r in photos if not r.err and r.flag != -1 and (r.flag == 1 or r.rating > 0)]
        rejected_n = sum(r.flag == -1 for r in photos)

        c1 = frame('card')
        c1_lay = box(c1, True, (12, 9, 12, 9), 6)
        r_scope = box(gap=8)
        r_scope.addWidget(label('1. 导出范围：', BOLD))
        self.range = QComboBox()
        self.range.setMinimumContentsLength(10)
        self.range.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.range.addItems([
            '仅当前这一张',
            f'全部未筛掉的照片  ·  {len(active_all)} 张' + (f'（已自动跳过废片 {rejected_n} 张）' if rejected_n else ''),
            f'仅标记“留下”与星标的照片  ·  {len(picked_all)} 张',
        ])
        for i,name in enumerate((*LEVELS,'内嵌 JPEG','已统一'),1):
            self.range.addItem(f'{name} · {sum(matches(r,i) for r in active_all)} 张')
        if hasattr(parent,'scope') and parent.scope.currentIndex():
            self.range.setCurrentIndex(parent.scope.currentIndex()+2)
        elif len(active_all) > 1:
            self.range.setCurrentIndex(1)
        r_scope.addWidget(self.range, 1)
        c1_lay.addLayout(r_scope)
        v.addWidget(c1)

        # 2. 水印设置（团队 / 我的  / 双文件夹同出）
        self.jpg_panel = frame('card')
        jp = box(self.jpg_panel, True, (12, 9, 12, 9), 7)
        w1 = box(gap=8)
        w1.addWidget(label('2. 添加水印：', BOLD))
        self.wm_mode_cb = QComboBox()
        self.wm_mode_cb.setMinimumContentsLength(10)
        self.wm_mode_cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        saved_wm_mode = str(prefs.get('watermark_mode', 'none'))
        if saved_wm_mode == 'none' and prefs.get('watermark_enabled'):
            saved_wm_mode = 'text_badge'
        wm_sel_idx = 0
        for wk, wtitle in WATERMARK_MODES:
            if wk in ('brand','brand_both') and not _find_watermark_file('brand'):
                continue
            if wk in ('personal_white','personal_dark') and not _find_watermark_file(wk):
                continue
            if wk == 'personal_auto' and not all(_find_watermark_file(k) for k in ('personal_white','personal_dark')):
                continue
            idx = self.wm_mode_cb.count()
            self.wm_mode_cb.addItem(wtitle, wk)
            if wk == saved_wm_mode:
                wm_sel_idx = idx
        self.wm_mode_cb.setCurrentIndex(wm_sel_idx)
        w1.addWidget(self.wm_mode_cb, 1)
        jp.addLayout(w1)

        self.brand_hint_lbl = label(
            '已自动按团队规范锁定：左下角 · 比例 17 · 不透明度 100% · 零边距（无需手动调位置）',
            'color:#ffbe7d;font-size:12px',
        )
        self.brand_hint_lbl.setWordWrap(True)
        jp.addWidget(self.brand_hint_lbl)

        # 个人  / 自定义 PNG 微调行（仅在选个人或自定义图形水印时才出现）
        self.graphic_wm_box = QWidget()
        gw = box(self.graphic_wm_box, True, 0, 5)
        self.custom_png_row = QWidget()
        cpr = box(self.custom_png_row, False, 0, 6)
        cpr.addWidget(label('PNG 文件：'))
        self.custom_png_edit = QLineEdit(str(prefs.get('watermark_custom_path', '')))
        self.custom_png_edit.setPlaceholderText('选择透明背景 PNG 水印…')
        cpr.addWidget(self.custom_png_edit, 1)
        cpr.addWidget(button('浏览…', self._pick_custom_png))
        gw.addWidget(self.custom_png_row)

        g_ctrl = box(gap=6)
        g_ctrl.addWidget(label('位置：'))
        self.wm_anchor_cb = QComboBox()
        saved_anc = str(prefs.get('watermark_anchor', 'bottom_right'))
        for idx, (ak, at) in enumerate(WATERMARK_ANCHORS):
            self.wm_anchor_cb.addItem(at.split('（')[0], ak)
            if ak == saved_anc:
                self.wm_anchor_cb.setCurrentIndex(idx)
        g_ctrl.addWidget(self.wm_anchor_cb)
        g_ctrl.addWidget(label('大小：'))
        self.wm_scale_spin = QSpinBox()
        self.wm_scale_spin.setRange(3, 50)
        self.wm_scale_spin.setValue(int(prefs.get('watermark_scale', 12) or 12))
        g_ctrl.addWidget(self.wm_scale_spin)
        g_ctrl.addWidget(label('透明度%：'))
        self.wm_op_spin = QSpinBox()
        self.wm_op_spin.setRange(10, 100)
        self.wm_op_spin.setValue(int(prefs.get('watermark_opacity', 90) or 90))
        g_ctrl.addWidget(self.wm_op_spin)
        self.wm_inh_spin = QSpinBox()
        self.wm_inh_spin.setRange(0, 25)
        self.wm_inh_spin.setValue(int(prefs.get('watermark_inset_h', 3)))
        self.wm_inv_spin = QSpinBox()
        self.wm_inv_spin.setRange(0, 25)
        self.wm_inv_spin.setValue(int(prefs.get('watermark_inset_v', 3)))
        g_ctrl.addWidget(label('边距%：'))
        g_ctrl.addWidget(self.wm_inh_spin)
        g_ctrl.addWidget(self.wm_inv_spin)
        g_ctrl.addStretch()
        gw.addLayout(g_ctrl)
        jp.addWidget(self.graphic_wm_box)

        self.text_wm_box = QWidget()
        twb = box(self.text_wm_box, False, 0, 6)
        twb.addWidget(label('角标文字：'))
        self.wm_edit = QLineEdit(str(prefs.get('watermark_text', 'PHOTO')))
        twb.addWidget(self.wm_edit, 1)
        jp.addWidget(self.text_wm_box)
        v.addWidget(self.jpg_panel)

        # 3. 照片重命名（最直观的「姓名 + 命名格式 + 实时预览」）
        rn_panel = frame('card')
        rp = box(rn_panel, True, (12, 9, 12, 9), 7)
        rp.addWidget(label('3. 照片重命名', BOLD))

        rn_simple = box(gap=8)
        rn_simple.addWidget(label('姓名 / 前缀：'))
        self.prefix_edit = QLineEdit(str(prefs.get('rename_prefix', '摄影组')))
        self.prefix_edit.setPlaceholderText('输入摄影师姓名或活动名')
        self.prefix_edit.setFixedWidth(120)
        rn_simple.addWidget(self.prefix_edit)
        rn_simple.addWidget(label('格式：'))
        self.rename_preset_cb = QComboBox()
        self.rename_preset_cb.setMinimumContentsLength(10)
        self.rename_preset_cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        saved_rp = str(prefs.get('rename_preset', 'custom_filenum'))
        sel_rp_idx = 0
        for idx, (rk, rtitle, rtpl) in enumerate(LR_NAMING_PRESETS):
            self.rename_preset_cb.addItem(rtitle, (rk, rtpl))
            if rk == saved_rp:
                sel_rp_idx = idx
        self.rename_preset_cb.setCurrentIndex(sel_rp_idx)
        rn_simple.addWidget(self.rename_preset_cb, 1)
        rp.addLayout(rn_simple)

        self.name_preview_lbl = label('', 'color:#7ce0a3;font-size:12px;font-weight:600')
        self.name_preview_lbl.setWordWrap(True)
        rp.addWidget(self.name_preview_lbl)
        v.addWidget(rn_panel)

        # 4. 高级导出选项（默认收起，一句话讲清省心默认配置）
        self.default_hint_lbl = label(
            '默认自动配置：融媒合规 JPG（≤ 5.0 MB 高画质） · 保持原尺寸 · 标准清晰锐化 · 自动剥离 GPS 位置隐私',
            DIM,
        )
        self.default_hint_lbl.setWordWrap(True)
        v.addWidget(self.default_hint_lbl)

        self.adv_btn = QPushButton('＋  展开更多高级选项（体积档位 / 尺寸缩放 / 自定义命名模板 / LrC 原片侧车）')
        self.adv_btn.setObjectName('pro_toggle')
        self.adv_btn.setCheckable(True)
        self.adv_btn.setCursor(Qt.PointingHandCursor)
        self.adv_btn.toggled.connect(self._toggle_adv_export)
        v.addWidget(self.adv_btn)

        self.adv_box = frame('card')
        ab = box(self.adv_box, True, (12, 9, 12, 9), 7)

        fmt_row = box(gap=14)
        fmt_row.addWidget(label('导出类型：'))
        self.jpg = QRadioButton('融媒成片 JPG（推荐）')
        self.jpg.setChecked(prefs.get('mode', 'jpg') != 'sidecar')
        self.raw = QRadioButton('回 LrC 继续精修（复制 NEF + XMP 参数文件）')
        self.raw.setToolTip('保留 NEF 原始数据。XMP 传递基础调色、曲线、HSL、透视和裁切框。局部蒙版等效果需在 LrC 里继续调整。')
        self.raw.setChecked(prefs.get('mode', 'jpg') == 'sidecar')
        fmt_row.addWidget(self.jpg)
        fmt_row.addWidget(self.raw)
        fmt_row.addStretch()
        ab.addLayout(fmt_row)

        r1 = box(gap=6)
        r1.addWidget(label('体积上限：'))
        self.preset_cb = QComboBox()
        self._preset_keys = list(TARGET_PRESETS.keys())
        for k in self._preset_keys:
            self.preset_cb.addItem(TARGET_PRESETS[k][0], k)
        def_pk = prefs.get('target_preset', '5mb')
        if def_pk in self._preset_keys:
            self.preset_cb.setCurrentIndex(self._preset_keys.index(def_pk))
        r1.addWidget(self.preset_cb, 1)
        ab.addLayout(r1)

        r2 = box(gap=6)
        r2.addWidget(label('尺寸限制：'))
        self.edge_cb = QComboBox()
        for px_val, title in LONG_EDGE_OPTIONS:
            self.edge_cb.addItem(title, px_val)
        saved_edge = int(prefs.get('max_long_edge', 0))
        for idx, (px_val, _) in enumerate(LONG_EDGE_OPTIONS):
            if px_val == saved_edge:
                self.edge_cb.setCurrentIndex(idx)
        r2.addWidget(self.edge_cb, 1)
        r2.addWidget(label('输出锐化：'))
        self.sharp_cb = QComboBox()
        for sk, st in SHARPEN_OPTIONS:
            self.sharp_cb.addItem(st, sk)
        saved_sh = prefs.get('output_sharpen', 'standard')
        for idx, (sk, _) in enumerate(SHARPEN_OPTIONS):
            if sk == saved_sh:
                self.sharp_cb.setCurrentIndex(idx)
        r2.addWidget(self.sharp_cb)
        ab.addLayout(r2)

        rn_adv1 = box(gap=6)
        rn_adv1.addWidget(label('起始序号：'))
        self.start_seq_spin = QSpinBox()
        self.start_seq_spin.setRange(1, 99999)
        self.start_seq_spin.setValue(int(prefs.get('start_sequence', 1) or 1))
        self.start_seq_spin.setFixedWidth(70)
        rn_adv1.addWidget(self.start_seq_spin)
        rn_adv1.addWidget(label('扩展名：'))
        self.ext_case_cb = QComboBox()
        self.ext_case_cb.addItem('.jpg（小写）', 'lower')
        self.ext_case_cb.addItem('.JPG（大写）', 'upper')
        if prefs.get('ext_case') == 'upper':
            self.ext_case_cb.setCurrentIndex(1)
        rn_adv1.addWidget(self.ext_case_cb)
        rn_adv1.addWidget(label('自定义模板：'))
        init_tpl = str(prefs.get('rename_template', LR_NAMING_PRESETS[sel_rp_idx][2]))
        if not init_tpl and saved_rp != 'orig':
            init_tpl = LR_NAMING_PRESETS[sel_rp_idx][2]
        self.tpl_edit = QLineEdit(init_tpl or '{orig}')
        rn_adv1.addWidget(self.tpl_edit, 1)
        ab.addLayout(rn_adv1)

        tok_row = box(gap=4)
        tok_row.addWidget(label('点击插入：', DIM))
        for tok, tip in [
            ('{custom}', '姓名/前缀'),
            ('{filenum}', '相机原编号'),
            ('{seq}', '序号 1,2'),
            ('{seq:03d}', '三位序号 001'),
            ('{date}', '拍摄日期'),
            ('{shoot}', '原文件夹名'),
        ]:
            tb = button(tok, lambda t=tok: self._insert_token(t), 'flat')
            tb.setToolTip(f'插入 {tip} ({tok})')
            tb.setStyleSheet('font-size:11px;padding:2px 5px;background:#26282e;border:1px solid #383b43;border-radius:4px')
            tok_row.addWidget(tb)
        tok_row.addStretch()
        ab.addLayout(tok_row)

        r3 = box()
        self.keep_exif_chk = QCheckBox('保留拍摄时间与相机信息')
        self.keep_exif_chk.setChecked(bool(prefs.get('keep_exif', True)))
        self.strip_gps_chk = QCheckBox('自动清除 GPS 位置隐私')
        self.strip_gps_chk.setChecked(bool(prefs.get('strip_gps', True)))
        r3.addWidget(self.keep_exif_chk)
        r3.addWidget(self.strip_gps_chk)
        r3.addStretch()
        ab.addLayout(r3)

        self.adv_box.setVisible(False)
        v.addWidget(self.adv_box)

        self.count = label('', 'color:#ffbd84;font-size:12px')
        self.count.setWordWrap(True)
        v.addWidget(self.count)

        row = box()
        v.addLayout(row)
        row.addStretch()
        row.addWidget(button('取消', self.reject))
        self.confirm = button('选择保存文件夹并导出…', self.accept, 'hot')
        row.addWidget(self.confirm)

        self.range.currentIndexChanged.connect(self.sync)
        self.raw.toggled.connect(self.sync)
        self.jpg.toggled.connect(self.sync)
        self.rename_preset_cb.activated.connect(self._on_rename_preset_changed)
        self.tpl_edit.textEdited.connect(self._on_tpl_manually_edited)
        self.prefix_edit.textChanged.connect(self._update_filename_preview)
        self.start_seq_spin.valueChanged.connect(self._update_filename_preview)
        self.ext_case_cb.currentIndexChanged.connect(self._update_filename_preview)
        self.wm_mode_cb.currentIndexChanged.connect(self._sync_wm_controls)
        if prefs.get('mode') == 'sidecar':
            self.adv_btn.setChecked(True)
        self._sync_wm_controls()
        self.sync()
        self.analysis_timer = QTimer(self)
        self.analysis_timer.timeout.connect(self._check_analysis)
        if any(not r.err and not getattr(r,'stage2_ready',True) for r in self.photos):
            self.analysis_timer.start(600)

    def _check_analysis(self):
        for i,name in enumerate((*LEVELS,'内嵌 JPEG','已统一'),1):
            n=sum(matches(r,i) and r.flag!=-1 for r in self.photos)
            self.range.setItemText(i+2,f'{name} · {n} 张')
        self.sync()
        if all(r.err or getattr(r,'stage2_ready',True) for r in self.photos):
            self.analysis_timer.stop()

    def _toggle_adv_export(self, on: bool):
        self.adv_box.setVisible(bool(on))
        self.adv_btn.setText(
            '▼  收起高级导出选项' if on else '＋  展开更多高级选项（体积档位 / 尺寸缩放 / 自定义命名模板 / LrC 原片侧车）'
        )
        self.adjustSize()

    def _pick_custom_png(self):
        p, _ = QFileDialog.getOpenFileName(self, '选择透明 PNG 水印图片', '', 'PNG 水印 (*.png *.PNG)')
        if p:
            self.custom_png_edit.setText(p)

    def _insert_token(self, tok: str):
        cur_txt = self.tpl_edit.text()
        if cur_txt.strip() == '{orig}':
            self.tpl_edit.setText(tok)
        else:
            pos = self.tpl_edit.cursorPosition()
            self.tpl_edit.setText(cur_txt[:pos] + tok + cur_txt[pos:])
        self._on_tpl_manually_edited()

    def _on_rename_preset_changed(self, idx: int):
        data = self.rename_preset_cb.itemData(idx)
        if isinstance(data, tuple) and len(data) == 2:
            rk, rtpl = data
            if rk != 'custom_tpl':
                self.tpl_edit.setText(rtpl)
            else:
                self.adv_btn.setChecked(True)
        self._update_filename_preview()

    def _on_tpl_manually_edited(self, *_args):
        cur_tpl = self.tpl_edit.text().strip()
        matched_idx = -1
        for i in range(self.rename_preset_cb.count()):
            rk, rtpl = self.rename_preset_cb.itemData(i)
            if rk != 'custom_tpl' and rtpl == cur_tpl:
                matched_idx = i
                break
        if matched_idx >= 0:
            self.rename_preset_cb.setCurrentIndex(matched_idx)
        else:
            self.rename_preset_cb.setCurrentIndex(self.rename_preset_cb.count() - 1)
        self._update_filename_preview()

    def _sync_wm_controls(self):
        wmode = str(self.wm_mode_cb.currentData() or 'none')
        self.brand_hint_lbl.setVisible(wmode in ('brand', 'brand_both'))
        self.graphic_wm_box.setVisible(wmode in ('personal_auto', 'personal_white', 'personal_dark', 'custom_image'))
        self.custom_png_row.setVisible(wmode == 'custom_image')
        self.text_wm_box.setVisible(wmode == 'text_badge')
        self.adjustSize()
        self._update_filename_preview()

    def _update_filename_preview(self):
        sample_photo = self.chosen[0] if self.chosen else (self.photos[0] if self.photos else None)
        sample_path = sample_photo.path if sample_photo else Path('CAM_5907.NEF')
        sample_meta = sample_photo.meta if sample_photo else None
        cap_t = sample_meta.capture_time if sample_meta else '2026:12:21 14:30:00'
        tpl = self.tpl_edit.text().strip()
        if tpl == '{orig}':
            tpl = ''
        stem = format_export_stem(
            template=tpl,
            path=sample_path,
            seq=self.start_seq_spin.value(),
            prefix=self.prefix_edit.text().strip(),
            capture_time=cap_t,
            total=max(1, len(self.chosen)),
            meta=sample_meta,
        )
        is_sidecar = self.raw.isChecked()
        upper = self.ext_case_cb.currentData() == 'upper'
        if is_sidecar:
            ext = '.XMP + .NEF' if upper else '.xmp + .NEF'
            self.name_preview_lbl.setText(f'导出文件名预览：{stem}{ext}')
        else:
            ext = '.JPG' if upper else '.jpg'
            wmode = str(self.wm_mode_cb.currentData() or 'none')
            if wmode == 'brand_both':
                self.name_preview_lbl.setText(f'双文件夹自动分装预览：无水印/{stem}{ext}   +   有水印/{stem}{ext}')
            else:
                self.name_preview_lbl.setText(f'导出文件名预览：{stem}{ext}')

    def sync(self):
        idx = self.range.currentIndex()
        cur = self.parent().current() if self.parent() else None
        if idx == 0:
            group = [cur] if cur else []
        elif idx >= 3:
            group = [r for r in self.photos if r.flag != -1 and matches(r,idx-2)]
        elif idx == 2:
            group = [r for r in self.photos if r.flag != -1 and (r.flag == 1 or r.rating > 0)]
        else:
            group = [r for r in self.photos if r.flag != -1]

        is_sidecar = self.raw.isChecked()
        self.jpg_panel.setVisible(not is_sidecar)
        self.chosen = [
            r for r in group
            if r is not None and not r.err and (not is_sidecar or r.path.suffix.lower() == '.nef')
        ]
        skipped = len(group) - len(self.chosen)
        skip_txt = f'（自动跳过不可用/废片 {skipped} 张）' if skipped else ''
        self.count.setText(f'本次将导出 {len(self.chosen)} 张照片{skip_txt}，绝不改动或覆盖您的原始照片。')
        embedded = sum(getattr(r, 'stage2_ready', False) and r.source == '内嵌 JPEG' for r in self.chosen)
        if embedded and not is_sidecar:
            self.count.setText(self.count.text() + f'\n已知 {embedded} 张使用内嵌 JPEG，强逆光或舞台照建议回 LrC 精修。')
        waiting = sum(isinstance(r, Photo) and not r.stage2_ready for r in self.chosen)
        if waiting:
            self.count.setText(self.count.text()+f' 正在分析 {waiting} 张，请稍候。')
        self.confirm.setEnabled(bool(self.chosen) and not waiting)
        self.adjustSize()
        self._update_filename_preview()

    def accept(self):
        # 在对话框仍有效时读取控件。取消选目录或出错时保留用户的设置。
        if not self.confirm.isEnabled():
            return
        try:
            config = self.build_config()
            folder = QFileDialog.getExistingDirectory(self, '选择成片保存文件夹（同名自动避让，绝不覆盖原片）')
        except Exception as exc:
            QMessageBox.warning(self, '无法准备导出', f'请检查导出设置后重试。\n{exc}')
            return
        if not folder:
            return
        self.export_config = config
        self.output_folder = Path(folder)
        super().accept()

    def build_config(self) -> ExportConfig:
        pk = self._preset_keys[max(0, self.preset_cb.currentIndex())]
        _, max_b, min_b = TARGET_PRESETS[pk]
        rp_data = self.rename_preset_cb.currentData()
        rp_key = rp_data[0] if isinstance(rp_data, tuple) else 'custom_tpl'
        tpl_text = self.tpl_edit.text().strip()
        if tpl_text == '{orig}':
            tpl_text = ''
        wmode = str(self.wm_mode_cb.currentData() or 'none')
        if wmode in ('brand', 'brand_both'):
            w_scale, w_op, w_anc, w_ih, w_iv = 17.0, 100.0, 'bottom_left', 0.0, 0.0
        else:
            w_scale = float(self.wm_scale_spin.value())
            w_op = float(self.wm_op_spin.value())
            w_anc = str(self.wm_anchor_cb.currentData() or 'bottom_right')
            w_ih = float(self.wm_inh_spin.value())
            w_iv = float(self.wm_inv_spin.value())
        return ExportConfig(
            mode='sidecar' if self.raw.isChecked() else 'jpg',
            target_preset=pk,
            max_bytes=max_b,
            min_target_bytes=min_b,
            min_quality=72,
            max_long_edge=int(self.edge_cb.currentData() or 0),
            output_sharpen=str(self.sharp_cb.currentData() or 'standard'),
            keep_exif=self.keep_exif_chk.isChecked(),
            strip_gps=self.strip_gps_chk.isChecked(),
            rename_preset=rp_key,
            rename_template=tpl_text,
            rename_prefix=self.prefix_edit.text().strip(),
            start_sequence=int(self.start_seq_spin.value()),
            ext_case=str(self.ext_case_cb.currentData() or 'lower'),
            watermark_mode=wmode,
            watermark_scale=w_scale,
            watermark_opacity=w_op,
            watermark_anchor=w_anc,
            watermark_inset_h=w_ih,
            watermark_inset_v=w_iv,
            watermark_custom_path=self.custom_png_edit.text().strip(),
            watermark_enabled=(wmode == 'text_badge'),
            watermark_text=self.wm_edit.text().strip(),
        )


class Window(EventTools, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'Light AI  ·  高校融媒体极速出图工具 {APP_VERSION}')
        self.setWindowIcon(QIcon(logo()))
        self.setAcceptDrops(True)
        self.resize(1440, 900)
        self.setMinimumSize(1020, 660)

        self.ref = Reference()
        self.presets = PresetManager()
        self.store = ProjectStore()
        self.proxy_mgr = ProxyCacheManager(self.ref, max_entries=24, proxy_edge=1600)

        project = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent.parent
        # 仅保留 self.data 供内部 --check 与自动化回归测试调用，不在界面展示“参考样片”入口
        self.data = next(
            (p / 'data/photos' for p in [project] if (p / 'data/samples.json').is_file() and (p / 'data/photos').is_dir()),
            None,
        )

        self._event_pending = False
        self.photos: list[Photo] = []
        self.paths: set[Path] = set()
        self.clipboard_params: EditParams | None = None
        self.export_target_preset: str = str(self.store.export_prefs.get('target_preset', '5mb'))

        self.bus = Bus()
        self.bus.stage1.connect(self._on_stage1)
        self.bus.stage2.connect(self._on_stage2)
        self.bus.rendered.connect(self._on_rendered)
        self.bus.full1to1_ready.connect(self._on_full1to1_ready)
        self.bus.progress.connect(self._on_export_progress)
        self.bus.export_done.connect(self._on_export_done)
        self.bus.cull_done.connect(self._on_cull_done)

        self.quick_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix='stage1')
        self.proxy_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='stage2')
        self.retouch = ThreadPoolExecutor(max_workers=1, thread_name_prefix='preview')
        self.full1to1_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='full1to1')
        self.export_runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix='batch_ctrl')
        self.cull_runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix='smart_cull')

        self.pending_s1: set[Photo] = set()
        self.pending_s2: set[Photo] = set()
        self.active = False
        self.culling_active = False
        self._pre_cull_backup: list[tuple[Photo, int, str]] = []
        self._cached_full_lin: tuple[Path, np.ndarray, PhotoMeta | None] | None = None
        self._full1to1_seq: int = 0
        self._last_full_u8: tuple[Photo, int, np.ndarray] | None = None
        self._compare_ref_photo: Photo | None = None
        self._compare_ref_pm: QPixmap | None = None
        self.stop = threading.Event()
        self.seq = 0
        self.rendering = False
        self.dirty = False
        self.loading = False
        self.closing = False
        self._show_mask_overlay = False
        self._selected_mask_id = ''

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh)

        self.full1to1_timer = QTimer(self)
        self.full1to1_timer.setSingleShot(True)
        self.full1to1_timer.timeout.connect(self._trigger_full1to1_if_needed)

        self._build_ui()
        self._bind_shortcuts()
        self.status()

    def _build_ui(self):
        self.root = QWidget()
        self.setCentralWidget(self.root)
        main = box(self.root, True, 0, 0)

        # ==================== 1. 顶部极简导航栏（随时可返回首页） ====================
        top = frame('top')
        main.addWidget(top)
        t = box(top, False, (16, 9, 16, 9), 8)

        self.btn_back_home = button('← 返回首页', self.go_home, 'navback')
        self.btn_back_home.setToolTip('清空当前工作台列表并退回起始拖入页面（原片与历史调色记忆不会丢失）')
        self.btn_back_home.hide()
        t.addWidget(self.btn_back_home)

        icon = label('')
        icon.setPixmap(logo(28))
        t.addWidget(icon)
        t.addWidget(label('Light AI', 'font: bold 18px "Segoe UI";color:#fff'))
        t.addSpacing(8)

        t.addWidget(button('＋ 添加照片', self.add_files))
        t.addWidget(button('添加文件夹', self.add_dir))

        self.btn_undo = button('撤销', self.undo_edit, 'flat')
        self.btn_redo = button('重做', self.redo_edit, 'flat')
        self.btn_reset_top = button('恢复原样', self.reset, 'flat')
        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)
        t.addSpacing(6)
        t.addWidget(self.btn_undo)
        t.addWidget(self.btn_redo)
        t.addWidget(self.btn_reset_top)

        t.addStretch()

        self.btn_match_look = button('统一归色', self._open_match_look_menu, 'flat')
        self.btn_match_look.setToolTip('纯本机离线追色：以当前照片或外部标准样片为基准，一键对齐多机位或特殊光线照片的色调与肤色')
        t.addWidget(self.btn_match_look)

        self.btn_sync_top = button('同步到整场', self.open_sync_dialog)
        self.btn_sync_top.setToolTip('把当前这张照片调好的风格一键套用到整场其他照片')
        t.addWidget(self.btn_sync_top)

        self.save = button('导出成片', self.export, 'hot')
        self.save.setMinimumWidth(156)
        self.save.setToolTip('一键批量导出 ≤5MB 合规 JPG 成片（可选加团队水印与 LrC 重命名）')
        t.addWidget(self.save)

        # ==================== 2. 页面堆栈：清爽起始页 vs 极简工作台 ====================
        self.stack = QStackedWidget()
        main.addWidget(self.stack, 1)

        # --- 页面 0：纯净欢迎导入页（无任何测试/参考样片干扰） ---
        intro = frame('stage')
        self.stack.addWidget(intro)
        v = box(intro, True, 32, 16)
        v.addStretch()

        mark = label('')
        mark.setPixmap(logo(80))
        v.addWidget(mark, 0, Qt.AlignCenter)
        v.addSpacing(4)
        v.addWidget(
            label('把照片或文件夹拖进来，AI 自动修好直接出图', 'font-size:24px;font-weight:600;color:#ffffff'),
            0, Qt.AlignCenter,
        )
        v.addWidget(
            label('自动识别校内剧场 / 报告厅 / 体育馆  ·  稳定控体积 ≤ 5MB  ·  支持团队水印与批量命名', 'color:#9ea2ad;font-size:14px'),
            0, Qt.AlignCenter,
        )

        # 直观三步提示胶囊
        steps_row = box(gap=12)
        steps_row.addStretch()
        for s_num, s_txt in [
            ('第 1 步', '拖入 NEF 原片或 JPG'),
            ('第 2 步', '点选场馆风格或快速微调'),
            ('第 3 步', '一键导出成片与水印'),
        ]:
            sc = frame('stepcard')
            slay = box(sc, False, (14, 9, 14, 9), 8)
            slay.addWidget(label(s_num, 'color:#ffae69;font-weight:600;font-size:12px'))
            slay.addWidget(label(s_txt, 'color:#dcdfe6;font-size:13px'))
            steps_row.addWidget(sc)
        steps_row.addStretch()
        v.addSpacing(4)
        v.addLayout(steps_row)
        v.addSpacing(6)

        line = box(gap=12)
        v.addLayout(line)
        line.addStretch()
        btn_pick_files = button('   ＋ 选择照片   ', self.add_files, 'hot')
        btn_pick_files.setMinimumHeight(36)
        btn_pick_dir = button('   打开照片文件夹   ', self.add_dir)
        btn_pick_dir.setMinimumHeight(36)
        line.addWidget(btn_pick_files)
        line.addWidget(btn_pick_dir)
        line.addStretch()

        self.dng_option = QCheckBox('高效压缩 NEF 优先用本机 Adobe DNG Converter 解码（较慢）')
        installed = nikon.converter_path() is not None
        self.dng_option.setEnabled(installed)
        if not installed:
            self.dng_option.setText('高效压缩 NEF 增强解码 · 未检测到 Adobe DNG Converter（可选）')
        self.dng_option.setToolTip('直接显影失败时，用本机 Adobe DNG Converter 将副本临时转成 DNG。仍失败则尝试系统解码或内嵌 JPEG。')
        self.dng_option.toggled.connect(nikon.enable_converter)
        v.addWidget(self.dng_option, 0, Qt.AlignCenter)
        v.addWidget(
            label('全程本机离线处理  ·  绝不修改或覆盖您的原始照片文件', DIM),
            0, Qt.AlignCenter,
        )
        v.addStretch()

        # --- 页面 1：极简一体化修图工作台 ---
        editor = frame()
        self.stack.addWidget(editor)
        body = box(editor, True, 0, 0)
        mid = box(gap=0)
        body.addLayout(mid, 1)

        # 左中：纯净大画布区（合并原本上下两条信息栏为顶部单条轻薄状态栏）
        stage = frame('stage')
        mid.addWidget(stage, 1)
        sv = box(stage, True, 0, 0)

        self.canvas = Canvas()

        toolbar = frame('substrip')
        sv.addWidget(toolbar)
        trow = box(toolbar, False, (12, 6, 10, 6), 5)
        self.file = label('', BOLD)
        trow.addWidget(self.file)
        self.src = label('', DIM)
        trow.addWidget(self.src)
        self.exif_badge = label('', 'color:#7e828d;font-size:12px')
        trow.addWidget(self.exif_badge)

        self.quality_tip = label('', '')
        self.quality_tip.setObjectName('ai_pill')
        self.quality_tip.hide()
        trow.addWidget(self.quality_tip)
        trow.addStretch()

        self.wb_btn = button('点白处校色', self._toggle_wb_picker, 'tool')
        self.wb_btn.setCheckable(True)
        self.wb_btn.setToolTip('快捷键 W：如果画面偏黄或偏色，点一下此按钮再去点照片里的白衬衫/白纸/灰墙即可自动校色')
        trow.addWidget(self.wb_btn)

        self.views = []
        for i, s in enumerate(['原图', '修后', '分屏对比']):
            b = button(s, lambda k=i: self.view(k), 'view')
            b.setCheckable(True)
            self.views.append(b)
            trow.addWidget(b)

        self.btn_100 = button('放大看细节', lambda: self.canvas.toggle_100(), 'view')
        self.btn_100.setCheckable(True)
        self.btn_100.setToolTip('快捷键 Z 或双击照片：加载 5568x3712 原片真 1:1 像素检查人物眼神与对焦清晰度')
        trow.addWidget(self.btn_100)

        self.btn_faces = button('人脸特写', self._toggle_face_strip, 'view')
        self.btn_faces.setCheckable(True)
        self.btn_faces.setToolTip('快捷键 F：把合照中所有人物面部按 100% 特写一字排开，按 ←/→ 切连拍半秒抓出眨眼与脱焦')
        trow.addWidget(self.btn_faces)

        self.btn_compare = button('双图比选', self._toggle_compare_view, 'view')
        self.btn_compare.setCheckable(True)
        self.btn_compare.setToolTip('快捷键 C：将当前这张照片锁定在左半屏，按 ←/→ 在右半屏同步放大平移对比连拍候选图')
        trow.addWidget(self.btn_compare)

        self.btn_fit = button('适应窗口', self.canvas.fit, 'flat')
        self.btn_fit.hide()
        trow.addWidget(self.btn_fit)

        self.canvas.wbSampled.connect(self._on_wb_sampled)
        self.canvas.zoomChanged.connect(self._on_canvas_zoom_changed)
        self.canvas.maskGeomLive.connect(lambda g: self._on_canvas_mask_geom(g, commit=False))
        self.canvas.maskGeomCommit.connect(lambda g: self._on_canvas_mask_geom(g, commit=True))
        self.canvas.cropBoxLive.connect(lambda cb: self._on_canvas_crop_box(cb, commit=False))
        self.canvas.cropBoxCommit.connect(lambda cb: self._on_canvas_crop_box(cb, commit=True))
        self.canvas.spotAdded.connect(self._on_spot_added)
        self.canvas.spotRemoved.connect(self._on_spot_removed)
        sv.addWidget(self.canvas, 1)

        self.face_strip = FaceCloseUpStrip(stage)
        self.face_strip.hide()
        self.face_strip.faceClicked.connect(self._on_face_card_clicked)
        self.face_strip.closedClicked.connect(lambda: self.btn_faces.click() if self.btn_faces.isChecked() else None)
        sv.addWidget(self.face_strip)
        self.view(1)

        # 右侧：极简三步卡片 + 专业精修按需展开
        side = frame()
        side.setFixedWidth(382)
        mid.addWidget(side)
        right = box(side, True, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right.addWidget(scroll, 1)

        panel = frame()
        scroll.setWidget(panel)
        self.right_scroll = scroll
        self.right_panel = panel
        pv = box(panel, True, (11, 10, 11, 12), 9)

        # ---------- 卡片 1：拍摄场景（2x2 大按钮一键直达） ----------
        card_scene = frame('card')
        cs = box(card_scene, True, (11, 9, 11, 10), 7)
        cs_head = box()
        cs_head.addWidget(label('1. 选择拍摄场景', BOLD))
        cs_head.addStretch()
        self.match = label('', 'color:#ffb575;font-size:12px')
        cs_head.addWidget(self.match)
        self.type = label('', DIM)
        self.type.hide()
        cs.addLayout(cs_head)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(7)
        self.venue_btn_group = QButtonGroup(self)
        self.venue_btn_group.setExclusive(False)
        self._venue_btns: dict[str, QPushButton] = {}
        for idx, (v_pid, v_title, v_tip) in enumerate(QUICK_VENUE_BUTTONS):
            vb = QPushButton(v_title)
            vb.setObjectName('venue')
            vb.setCheckable(True)
            vb.setCursor(Qt.PointingHandCursor)
            vb.setToolTip(v_tip)
            vb.clicked.connect(lambda _chk=False, pid=v_pid: self._apply_preset_by_id(pid))
            self._venue_btns[v_pid] = vb
            self.venue_btn_group.addButton(vb)
            grid.addWidget(vb, idx // 2, idx % 2)
        cs.addLayout(grid)

        more_row = box(gap=5)
        more_row.addWidget(label('更多预设：', DIM))
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumContentsLength(5)
        self.preset_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._refresh_preset_combo()
        self.preset_combo.activated.connect(self._on_preset_picked)
        more_row.addWidget(self.preset_combo, 1)
        btn_save_pre = button('存预设', self._save_custom_preset, 'flat')
        btn_save_pre.setToolTip('将当前调好的效果保存为自己的专属预设')
        btn_def_pre = button('设为默认', self._set_current_as_default, 'flat')
        btn_def_pre.setToolTip('以后新拖入照片默认自动套用此预设')
        more_row.addWidget(btn_save_pre)
        more_row.addWidget(btn_def_pre)
        cs.addLayout(more_row)
        pv.addWidget(card_scene)

        # ---------- 卡片 2：快速微调（3 个一键智能增强开关 + 6 根大白话高频滑块，双击归零） ----------
        card_quick = frame('card')
        cq = box(card_quick, True, (11, 9, 11, 10), 6)
        cq_head = box()
        cq_head.addWidget(label('2. 快速微调', BOLD))
        cq_head.addStretch()
        cq_head.addWidget(label('双击滑块恢复默认', DIM))
        cq.addLayout(cq_head)

        ai_quick_row = box(gap=6)
        self.btn_smart_denoise = button('一键净噪', self._toggle_smart_denoise, 'tool')
        self.btn_smart_denoise.setCheckable(True)
        self.btn_smart_denoise.setToolTip('按 ISO 智能磨掉人脸皮肤与暗部背景的粗糙颗粒及红绿彩斑，同时锁住眉眼、发丝与大屏文字锐度')

        self.btn_color_harmonize = button('色彩和谐', self._toggle_color_harmonize, 'tool')
        self.btn_color_harmonize.setCheckable(True)
        self.btn_color_harmonize.setToolTip('空间感知匀色：单独消除人脸/白衣上的舞台染光色溢并收敛局部刺眼荧光块，不拉偏正常的党旗/聘书正红（严守新闻真实性）')

        self.btn_anti_moire = button('去摩尔纹', self._toggle_anti_moire, 'tool')
        self.btn_anti_moire.setCheckable(True)
        self.btn_anti_moire.setToolTip('自动定位画面中的发光 LED 大屏与细密织物，定向消除彩虹水波干涉摩尔纹，不伤台前人物清晰度')

        for qb in (self.btn_smart_denoise, self.btn_color_harmonize, self.btn_anti_moire):
            ai_quick_row.addWidget(qb, 1)
        cq.addLayout(ai_quick_row)

        self.sliders: list[Slider] = []
        self.vals: list[QLabel] = []
        compat_map: dict[str, tuple[Slider, QLabel]] = {}

        def _make_basic_slider(key: str, title: str, lo: int, hi: int, df: int, fmt: str, tip: str = ''):
            z = box(gap=1, vertical=True)
            r_lbl = box()
            r_lbl.addWidget(label(title, 'font-size:12px'))
            r_lbl.addStretch()
            v_lbl = label('0', 'color:#c8cbd3;font:12px Consolas')
            r_lbl.addWidget(v_lbl)
            z.addLayout(r_lbl)
            sl = Slider(Qt.Horizontal)
            sl.setRange(lo, hi)
            sl.setProperty('default', df)
            sl.setProperty('key', key)
            sl.setProperty('fmt', fmt)
            sl.setFixedHeight(18)
            sl.setToolTip(tip or '双击滑块恢复默认值')
            sl.setValue(df)
            if key == 'strength':
                sl.setObjectName('amount')
            sl.valueChanged.connect(lambda _v, k=key, s=sl, l=v_lbl: self._on_basic_slider_live(k, s, l))
            sl.commitValue.connect(lambda _v, t=title: self._push_undo_snapshot(f'调整{t}'))
            z.addWidget(sl)
            compat_map[key] = (sl, v_lbl)
            return z

        quick_slider_specs = [
            ('strength', 'AI 修图力度', 0, 125, 100, 'pct', '向右增强 AI 修图效果，向左减弱；双击恢复 100%'),
            ('exposure', '画面明暗', -300, 300, 0, 'ev', '照片整体太暗往右拉，太亮往左拉'),
            ('highlights', '压高光（看清过曝大屏）', -100, 100, 0, 'int', '投影屏幕、LED 或天空发白看不清字时，往左拉即可恢复细节'),
            ('shadows', '提暗部（看清暗处人脸）', -100, 100, 0, 'int', '背光人脸或黑色西装太暗时，往右拉柔和提亮'),
            ('temp', '冷暖去黄（左清爽 / 右偏暖）', -100, 100, 0, 'int', '室内灯光发黄往左拉变干净净白，画面偏冷往右拉变温暖'),
            ('vibrance', '色彩鲜艳度（自然护肤色）', -100, 100, 0, 'int', '让画面色彩更通透鲜活，同时自动保护人物肤色不过艳'),
        ]
        for spec in quick_slider_specs:
            cq.addLayout(_make_basic_slider(*spec))
        pv.addWidget(card_quick)

        # ---------- 卡片 3：画面拉正与裁切（极简一键操作） ----------
        card_crop = frame('card')
        cc = box(card_crop, True, (11, 9, 11, 10), 7)
        cc.addWidget(label('3. 画面拉正与裁切', BOLD))

        crop_r1 = box(gap=6)
        self.btn_quick_upright = button('一键自动拉正', self._toggle_quick_upright, 'tool')
        self.btn_quick_upright.setCheckable(True)
        self.btn_quick_upright.setToolTip('自动检测歪斜的屏幕、建筑与地平线并拉平拉正，自动裁掉黑边')
        crop_r1.addWidget(self.btn_quick_upright)

        self.aspect_cb = QComboBox()
        self.aspect_cb.setMinimumContentsLength(6)
        self.aspect_cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        friendly_aspects = {
            'original': '原图比例',
            '2.35:1': '公众号首图 2.35:1',
            '16:9': '16:9 宽屏',
            '3:2': '3:2 标准横图',
            '4:3': '4:3 常规',
            '3:4': '3:4 竖图',
            'free': '自由比例',
        }
        for ak in ('original', '2.35:1', '16:9', '3:2', '4:3', '3:4', 'free'):
            if ak in CROP_ASPECTS:
                self.aspect_cb.addItem(friendly_aspects.get(ak, CROP_ASPECTS[ak][0]), ak)
        self.aspect_cb.activated.connect(self._on_aspect_picked)
        crop_r1.addWidget(self.aspect_cb, 1)
        cc.addLayout(crop_r1)

        crop_r2 = box(gap=5)
        self.btn_crop_mode = button('调整构图框 (R)', self._toggle_crop_mode, 'tool')
        self.btn_crop_mode.setCheckable(True)
        self.btn_crop_mode.setToolTip('快捷键 R：在画布上显示九宫格自由裁切框，可拖动平移构图或拖四角裁掉边缘杂物')
        crop_r2.addWidget(self.btn_crop_mode, 1)

        self.btn_crop_reset = button('重置构图', self._reset_crop, 'flat')
        self.btn_crop_reset.setToolTip('恢复完整未裁切构图')
        crop_r2.addWidget(self.btn_crop_reset)

        self.btn_spot_mode = button('去小灰点', self._toggle_spot_mode, 'tool')
        self.btn_spot_mode.setCheckable(True)
        self.btn_spot_mode.setToolTip('点击擦除天空传感器灰尘黑点或地面微小杂斑（右键圆圈撤销单点，严守新闻纪实红线）')
        crop_r2.addWidget(self.btn_spot_mode)

        self.btn_spot_clear = button('清灰点', self._clear_spots, 'flat')
        self.btn_spot_clear.hide()
        crop_r2.addWidget(self.btn_spot_clear)
        cc.addLayout(crop_r2)

        self._geo_widgets: dict[str, tuple[Slider, QLabel]] = {}

        def _make_geo_slider(key: str, title: str, lo: int, hi: int, df: int, fmt: str):
            z = box(gap=1, vertical=True)
            r_lbl = box()
            r_lbl.addWidget(label(title, 'font-size:12px'))
            r_lbl.addStretch()
            v_lbl = label('0', 'color:#c8cbd3;font:12px Consolas')
            r_lbl.addWidget(v_lbl)
            z.addLayout(r_lbl)
            sl = Slider(Qt.Horizontal)
            sl.setRange(lo, hi)
            sl.setProperty('default', df)
            sl.setProperty('fmt', fmt)
            sl.setFixedHeight(17)
            sl.setValue(df)
            sl.valueChanged.connect(lambda _v, k=key, s=sl, l=v_lbl: self._on_geo_slider_live(k, s, l))
            sl.commitValue.connect(lambda _v, t=title: self._push_undo_snapshot(f'调整{t}'))
            z.addWidget(sl)
            self._geo_widgets[key] = (sl, v_lbl)
            return z

        cc.addLayout(_make_geo_slider('rotate', '手动旋转微调', -150, 150, 0, 'deg'))
        pv.addWidget(card_crop)

        # ---------- 4. 渐进式开关：按需展开专业精修工具箱（默认收起，保持页面清爽！） ----------
        self.btn_pro_toggle = QPushButton('＋  展开专业精修（曲线 / 混色 / 蒙版）')
        self.btn_pro_toggle.setObjectName('pro_toggle')
        self.btn_pro_toggle.setCheckable(True)
        self.btn_pro_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_pro_toggle.toggled.connect(self.set_pro_expanded)
        pv.addWidget(self.btn_pro_toggle)

        self.pro_container = QWidget()
        pro_lay = box(self.pro_container, True, 0, 8)

        # 专业模块 A：光影细节与高感降噪（保留 self.sec_basic 命名完全兼容既有逻辑）
        self.sec_basic = CollapsibleSection('光影细节与高感降噪', expanded=False, has_toggle=True)
        self.sec_basic.toggledEnabled.connect(lambda on: self._commit_param_update('切换基础调色开关', basic_enabled=on))
        pro_basic_specs = [
            ('contrast', '对比度', -100, 100, 0, 'int', '增强或柔化画面明暗反差'),
            ('whites', '白色色阶（最亮白点）', -100, 100, 0, 'int', '微调画面最亮部的通透感'),
            ('blacks', '黑色色阶（压实黑场）', -100, 100, 0, 'int', '往左拉压实黑西装与暗场背景，消除灰雾感'),
            ('tint', '色调（左偏绿 / 右偏洋红）', -100, 100, 0, 'int', '体育馆或荧光灯下人脸发绿时往右拉'),
            ('saturation', '全局饱和度', -100, 100, 0, 'int', '整体增减所有颜色的浓淡'),
            ('clarity', '清晰度（建筑/轮廓立体感）', -100, 100, 0, 'int', '增强建筑、横幅与器乐的中频质感'),
            ('dehaze', '去朦胧（除雾霾/玻璃反光）', -100, 100, 0, 'int', '消除室外远景灰雾或舞台烟雾浑浊感'),
            ('luma_nr', '明度降噪（消除颗粒）', -1, 100, -1, 'nr', '默认按相机 ISO 自动匹配；高感夜景可向右加大'),
            ('color_nr', '彩色降噪（消除红绿杂点）', -1, 100, -1, 'nr', '消除暗部彩色噪点'),
        ]
        for spec in pro_basic_specs:
            self.sec_basic.add_layout(_make_basic_slider(*spec))
        self.dual_wb_chk = QCheckBox('人景双色温解耦（防冷屏与暖面光冲突）')
        self.dual_wb_chk.setToolTip('针对窗边冷蓝日光 / 冷蓝 LED 大屏与暖黄面光冲突场景，分别平衡人物前景与背景色温')
        self.dual_wb_chk.toggled.connect(self._on_dual_wb_toggled)
        self.sec_basic.add_widget(self.dual_wb_chk)
        pro_lay.addWidget(self.sec_basic)

        # 确保 self.sliders[0..6] 严格对齐 smoke.py 的 7 项顺序: strength, exposure, contrast, highlights, shadows, temp, saturation
        self._basic_widgets = compat_map
        for key in ('strength', 'exposure', 'contrast', 'highlights', 'shadows', 'temp', 'saturation'):
            sl, vl = compat_map[key]
            self.sliders.append(sl)
            self.vals.append(vl)

        # 专业模块 B：AI 智能局部蒙版（人物提亮 / 压暗天空 / 渐变补光）
        self.sec_mask = CollapsibleSection('AI 局部蒙版（人物 / 天空 / 渐变）', expanded=False, has_toggle=True)
        self.sec_mask.toggledEnabled.connect(lambda on: self._commit_param_update('切换局部蒙版开关', masks_enabled=on))
        self.mask_widget = MaskPanelWidget()
        self.mask_widget.masksLiveChanged.connect(lambda ms: self._on_masks_changed(ms, commit=False))
        self.mask_widget.masksCommitChanged.connect(lambda ms: self._on_masks_changed(ms, commit=True))
        self.mask_widget.overlayToggled.connect(self._on_mask_overlay_toggled)
        self.mask_widget.selectedMaskChanged.connect(self._on_selected_mask_changed)
        self.sec_mask.add_widget(self.mask_widget)
        pro_lay.addWidget(self.sec_mask)

        # 专业模块 C：八色单独调色（HSL）
        self.sec_hsl = CollapsibleSection('八色单独调色（HSL 肤色/蓝天）', expanded=False, has_toggle=True)
        self.sec_hsl.toggledEnabled.connect(lambda on: self._commit_param_update('切换 HSL 开关', hsl_enabled=on))
        self.hsl_widget = HSLMixerWidget()
        self.hsl_widget.liveChanged.connect(lambda h, s, l: self._on_hsl_changed(h, s, l, commit=False))
        self.hsl_widget.commitChanged.connect(lambda h, s, l: self._on_hsl_changed(h, s, l, commit=True))
        self.sec_hsl.add_widget(self.hsl_widget)
        pro_lay.addWidget(self.sec_hsl)

        # 专业模块 D：色调曲线
        self.sec_curve = CollapsibleSection('色调曲线（反差 / 通道曲线）', expanded=False, has_toggle=True)
        self.sec_curve.toggledEnabled.connect(lambda on: self._commit_param_update('切换色调曲线开关', curve_enabled=on))
        self.curve_widget = ToneCurveWidget()
        self.curve_widget.liveChanged.connect(lambda pk, rgb, r, g, b: self._on_curve_changed(pk, rgb, r, g, b, commit=False))
        self.curve_widget.commitChanged.connect(lambda pk, rgb, r, g, b: self._on_curve_changed(pk, rgb, r, g, b, commit=True))
        self.sec_curve.add_widget(self.curve_widget)
        pro_lay.addWidget(self.sec_curve)

        # 专业模块 E：透视梯形与镜头高级微调
        self.sec_geo = CollapsibleSection('透视梯形与镜头微调', expanded=False, has_toggle=True)
        self.sec_geo.toggledEnabled.connect(lambda on: self._commit_param_update('切换透视与裁切开关', geo_enabled=on))
        urow = box(gap=5)
        urow.addWidget(label('透视模式：', 'font-size:12px'))
        self.upright_cb = QComboBox()
        self.upright_cb.setMinimumContentsLength(5)
        self.upright_cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for uk, ut in UPRIGHT_MODES:
            self.upright_cb.addItem(ut, uk)
        self.upright_cb.activated.connect(self._on_upright_mode_picked)
        urow.addWidget(self.upright_cb, 1)
        self.sec_geo.add_layout(urow)

        self.constrain_chk = QCheckBox('自动裁剪消除歪斜白边/黑边')
        self.constrain_chk.setChecked(True)
        self.constrain_chk.toggled.connect(self._on_constrain_toggled)
        self.sec_geo.add_widget(self.constrain_chk)

        self.defringe_chk = QCheckBox('自动消除逆光高反差紫边 / 绿边')
        self.defringe_chk.setToolTip('自动定位逆光树叶、金属话筒杆、白领口等高反差高光边缘消除 1~4px 窄带色差紫边与绿边')
        self.defringe_chk.setChecked(True)
        self.defringe_chk.toggled.connect(self._on_defringe_toggled)
        self.sec_geo.add_widget(self.defringe_chk)

        for g_spec in [
            ('persp_v', '垂直梯形校正（建筑仰拍拉直）', -100, 100, 0, 'int'),
            ('persp_h', '水平梯形校正（侧拍大屏拉正）', -100, 100, 0, 'int'),
            ('persp_scale', '画面缩放', 60, 150, 100, 'pct'),
            ('lens_distortion', '广角镜头桶形畸变修正', -100, 100, 0, 'int'),
            ('lens_vignette', '镜头四角暗角提亮/加深', -100, 100, 0, 'int'),
        ]:
            self.sec_geo.add_layout(_make_geo_slider(*g_spec))
        pro_lay.addWidget(self.sec_geo)

        # 专业模块 F：RGB 直方图与高光/死黑溢出警告
        self.sec_hist = CollapsibleSection('专业直方图与过曝警告 (J)', expanded=False, has_toggle=False)
        self.hist = Hist()
        self.hist.clippingChanged.connect(self.canvas.set_clipping_warning)
        self.sec_hist.add_widget(self.hist)
        pro_lay.addWidget(self.sec_hist)

        # 当测试或外部直接调用 sec_hsl/sec_curve/sec_mask.set_expanded(True) 时自动展示 pro_container
        for sec_obj in (self.sec_basic, self.sec_mask, self.sec_hsl, self.sec_curve, self.sec_geo, self.sec_hist):
            orig_set_exp = sec_obj.set_expanded
            def _wrapped_set_exp(exp: bool, _orig=orig_set_exp):
                _orig(exp)
                if exp and not self.btn_pro_toggle.isChecked():
                    self.btn_pro_toggle.setChecked(True)
            sec_obj.set_expanded = _wrapped_set_exp

        self.pro_container.setVisible(False)
        pv.addWidget(self.pro_container)
        pv.addStretch()

        # 兼容旧引用
        self.sync = self.btn_sync_top

        # ==================== 3. 底部选片胶片条（大白话极速筛废片） ====================
        strip = frame('strip')
        body.addWidget(strip)
        fv = box(strip, True, (14, 4, 14, 4), 3)
        self.build_event_row(fv)
        frow = box(gap=8)
        fv.addLayout(frow)
        self.count = label('', BOLD)
        frow.addWidget(self.count)
        self.state = label('', DIM)
        frow.addWidget(self.state)
        frow.addSpacing(8)

        btn_keep = button('留下 (P)', lambda: self.set_cull_flag(1), 'cull_keep')
        btn_keep.setToolTip('快捷键 P：标记为好片留下（再按一次取消标记）')
        btn_drop = button('筛掉废片 (X)', lambda: self.set_cull_flag(-1), 'cull_drop')
        btn_drop.setToolTip('快捷键 X：标记闭眼/糊片为废片，导出成片时自动跳过（再按一次恢复）')
        frow.addWidget(btn_keep)
        frow.addWidget(btn_drop)

        self.btn_smart_cull = button('AI 智能筛片', self.trigger_smart_cull, 'ai_cull')
        self.btn_smart_cull.setToolTip('自动把相似机位与连拍聚组选优，并将重复次优帧、疑似闭眼与虚焦废片标为“筛掉”（绝不删原文件，按 P 随时恢复）')
        frow.addWidget(self.btn_smart_cull)

        self.btn_cull_undo = button('撤销筛片', self.restore_pre_cull, 'flat')
        self.btn_cull_undo.setToolTip('一键恢复执行 AI 智能筛片之前的全部选片标记')
        self.btn_cull_undo.hide()
        frow.addWidget(self.btn_cull_undo)

        self.star_lbl = label('', 'color:#ffc45c;font-size:13px')
        frow.addWidget(self.star_lbl)
        frow.addStretch()

        self.prev = button('‹ 上一张', lambda: self.step(-1), 'flat')
        self.next = button('下一张 ›', lambda: self.step(1), 'flat')
        self.remove = button('移出本张', self.discard, 'flat')
        self.clear = button('清空全部', self.go_home, 'flat')
        for b in [self.prev, self.next, self.remove]:
            frow.addWidget(b)

        self.list = QListWidget()
        self.list.setViewMode(QListView.IconMode)
        self.list.setFlow(QListView.LeftToRight)
        self.list.setMovement(QListView.Static)
        self.list.setWrapping(False)
        self.list.setSpacing(5)
        self.list.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setIconSize(QSize(104, 68))
        self.list.setFixedHeight(108)
        self.list.setAcceptDrops(False)
        self.list.currentRowChanged.connect(self.select)
        fv.addWidget(self.list)

        # ==================== 4. 最底极简提示与导出进度条 ====================
        status_frame = frame('strip')
        main.addWidget(status_frame)
        bar = box(status_frame, False, (16, 3, 16, 3), 10)
        self.message = label('就绪', DIM)
        bar.addWidget(self.message, 1)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedSize(200, 5)
        bar.addWidget(self.bar)
        self.bar.hide()
        self.cancel = button('停止导出', self.stop.set, 'flat')
        self.cancel.hide()
        bar.addWidget(self.cancel)

    def _on_canvas_zoom_changed(self, zoom_val: float, is100: bool):
        self.btn_100.setChecked(is100)
        self.btn_fit.setVisible(zoom_val > 1.05)
        if zoom_val >= 1.28:
            r = self.current()
            if self._last_full_u8 is not None and r is not None and self._last_full_u8[0] is r and self._last_full_u8[1] == self.seq:
                self.canvas.set_full_res_after(self._last_full_u8[2])
            else:
                self.full1to1_timer.start(80)

    def set_pro_expanded(self, on: bool):
        self.pro_container.setVisible(bool(on))
        self._refresh_pro_toggle_text()
        if on:
            QTimer.singleShot(
                15,
                lambda: self.right_scroll.verticalScrollBar().setValue(
                    min(340, self.right_scroll.verticalScrollBar().maximum())
                ),
            )

    def _refresh_pro_toggle_text(self):
        r = self.current()
        p = r.params if r else EditParams()
        has_pro = (
            abs(p.contrast) > 0.5 or abs(p.whites) > 0.5 or abs(p.blacks) > 0.5
            or abs(p.tint) > 0.5 or abs(p.saturation) > 0.5 or abs(p.clarity) > 0.5
            or abs(p.dehaze) > 0.5 or p.luma_nr >= 0 or p.color_nr >= 0
            or p.has_hsl() or p.has_curve() or p.has_active_masks()
            or abs(p.persp_v) > 0.5 or abs(p.persp_h) > 0.5
            or abs(p.lens_distortion) > 0.5 or abs(p.lens_vignette) > 0.5
            or bool(getattr(p, 'dual_wb', False))
        )
        tag = '  ·  ● 已含精修' if has_pro else ''
        if self.btn_pro_toggle.isChecked():
            self.btn_pro_toggle.setText(f'▼  收起专业精修{tag}')
        else:
            self.btn_pro_toggle.setText(f'＋  展开专业精修（曲线 / 混色 / 蒙版）{tag}')

    def _bind_shortcuts(self):
        shortcuts = [
            ('Ctrl+O', self.add_files),
            ('Ctrl+E', self.export),
            ('Ctrl+R', self.reset),
            ('Ctrl+Z', self.undo_edit),
            ('Ctrl+Y', self.redo_edit),
            ('Ctrl+Shift+Z', self.redo_edit),
            ('Ctrl+Shift+C', self.open_sync_dialog),
            ('Ctrl+1', lambda: self.view(0)),
            ('Ctrl+2', lambda: self.view(1)),
            ('Ctrl+3', lambda: self.view(2)),
            ('J', self.hist.toggle_both_clipping),
            ('W', lambda: self.wb_btn.click()),
            ('Z', lambda: self.canvas.toggle_100()),
            ('R', lambda: self.btn_crop_mode.click()),
            ('F', lambda: self.btn_faces.click()),
            ('C', lambda: self.btn_compare.click()),
            ('P', lambda: self.set_cull_flag(1)),
            ('X', lambda: self.set_cull_flag(-1)),
            ('U', lambda: self.set_cull_flag(0)),
        ]
        for k, fn in shortcuts:
            QShortcut(QKeySequence(k), self, activated=fn)
        for star in range(0, 6):
            QShortcut(QKeySequence(str(star)), self, activated=lambda s=star: self.set_star_rating(s))

    def keyPressEvent(self, e):
        if not e.isAutoRepeat() and e.key() in (Qt.Key_Backslash, Qt.Key_Space):
            if not isinstance(self.focusWidget(), QLineEdit):
                self.canvas.peek_before = True
                self.canvas.update()
                e.accept()
                return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat() and e.key() in (Qt.Key_Backslash, Qt.Key_Space):
            if self.canvas.peek_before:
                self.canvas.peek_before = False
                self.canvas.update()
                e.accept()
                return
        super().keyReleaseEvent(e)

    # ==================== 返回首页、导入与双阶段异步泵 ====================
    def go_home(self):
        """一键无障碍退回起始欢迎导入页（不弹繁琐确认框，已调好的单张记录自动保存在本地）。"""
        if self.active:
            self.message.setText('正在批量导出中，请等待完成或点击“停止导出”后再返回首页。')
            return
        self.seq += 1
        self.store.save()
        self._event_pending = False
        self.photos.clear()
        self.paths.clear()
        self.proxy_mgr.clear()
        self.pending_s1.clear()
        self.pending_s2.clear()
        self._pre_cull_backup.clear()
        self._cached_full_lin = None
        self._last_full_u8 = None
        self._compare_ref_photo = None
        self._compare_ref_pm = None
        self.btn_compare.setChecked(False)
        self.btn_faces.setChecked(False)
        self.face_strip.hide()
        self.btn_crop_mode.setChecked(False)
        self.btn_spot_mode.setChecked(False)
        self.canvas.set_compare_state(False)
        self.canvas.set_crop_state(False, (0.0, 0.0, 1.0, 1.0), None)
        self.canvas.set_spot_mode(False)
        self.btn_cull_undo.hide()
        self.list.clear()
        self.scope.setCurrentIndex(0)
        self._filter()
        self.canvas.before = self.canvas.after = None
        self.quality_tip.hide()
        self.stack.setCurrentIndex(0)
        self.status()

    def demo(self):
        """内部回归与自检入口（不在用户界面暴露）。"""
        if not self.data:
            return
        files = []
        for n in [4, 40, 48, 90]:
            files.extend((self.data / f'第{n:02d}组').glob('*.NEF'))
        self.add(files)

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, '选择照片', '', '照片 (*.nef *.NEF *.jpg *.JPG *.jpeg *.JPEG)')
        if paths:
            self.add(paths)

    def add_dir(self):
        p = QFileDialog.getExistingDirectory(self, '选择照片文件夹（自动读取子文件夹内照片）')
        if p:
            self.add([p])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and not self.active:
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add([url.toLocalFile() for url in e.mimeData().urls() if url.isLocalFile()])

    def add(self, paths):
        if self.active:
            return
        old = len(self.photos)
        def_params = self.presets.get_default_params()
        for p in map(Path, paths):
            for f in (sorted(p.rglob('*')) if p.is_dir() else [p]):
                if f.suffix.lower() not in SUPPORTED or not f.is_file():
                    continue
                rf = f.resolve()
                if rf in self.paths:
                    continue
                saved_params, saved_flag, saved_rating = self.store.get_photo_state(rf)
                init_p = saved_params if saved_params is not None else def_params
                item = QListWidgetItem(f.stem if len(f.stem) < 14 else f.stem[-13:])
                item.setSizeHint(QSize(116, 92))
                item.setToolTip(str(f))
                item.setIcon(make_thumb_icon(None, saved_flag, saved_rating))
                self.list.addItem(item)
                ph = Photo(
                    path=f,
                    params=init_p,
                    history=UndoRedoStack(init_p),
                    flag=saved_flag,
                    rating=saved_rating,
                    item=item,
                )
                self.photos.append(ph)
                self.paths.add(rf)
        if len(self.photos) == old:
            self.message.setText('未找到新的可用照片，请选择尼康 NEF 或 JPG 照片。')
            return
        self._event_pending = True
        self.stack.setCurrentIndex(1)
        self.scope.setCurrentIndex(0)
        self._filter()
        self.list.setCurrentRow(old)
        self.status()
        self.pump()

    def pump(self):
        if self.closing:
            return
        cur = self.current()
        order = ([cur] if cur else []) + self.photos
        for r in order:
            if len(self.pending_s1) >= 4:
                break
            if not r or r.err or r.thumb_im is not None or r in self.pending_s1:
                continue
            self.pending_s1.add(r)
            self.quick_pool.submit(self._worker_stage1, r)

        idx = self.list.currentRow()
        neighbors = []
        for delta in (0, 1, -1, 2, -2, 3, -3):
            j = idx + delta
            if 0 <= j < len(self.photos):
                neighbors.append(self.photos[j])
        s2_targets = neighbors + self.photos
        for r in s2_targets:
            if len(self.pending_s2) >= 2:
                break
            if not r or r.err or r in self.pending_s2:
                continue
            if r.stage2_ready and (r != cur or self.proxy_mgr.get(r.path) is not None):
                continue
            self.pending_s2.add(r)
            pinned_path = cur.path if cur else None
            self.proxy_pool.submit(self._worker_stage2, r, pinned_path)

    def _worker_stage1(self, r: Photo):
        try:
            res = self.proxy_mgr.load_stage1_quick(r.path)
            self.bus.stage1.emit(r, res)
        except Exception as e:
            self.bus.stage1.emit(r, e)

    def _worker_stage2(self, r: Photo, pinned: Path | None):
        try:
            entry = self.proxy_mgr.build_stage2_proxy(r.path, pinned=pinned, content_key=r.content_key)
            reading = r.reading or measure(entry.base_srgb_u8,entry.lin_f32,entry.auto_recipe,
                                           entry.meta,r.path,entry.source)
            self.bus.stage2.emit(r, (entry,reading))
        except Exception as e:
            self.bus.stage2.emit(r, e)

    def _on_stage1(self, r: Photo, payload):
        if self.closing:
            return
        self.pending_s1.discard(r)
        if r not in self.photos:
            self.pump()
            return
        if isinstance(payload, Exception):
            self._mark_photo_error(r, payload)
        else:
            quick_im, thumb_im, meta, quick_src, ckey = payload
            r.quick_im = quick_im
            r.thumb_im = thumb_im
            if not r.stage2_ready:
                r.meta = meta
            r.content_key = ckey
            if not r.source:
                r.source = 'RAW' if quick_src == 'RAW' else ('JPG' if r.path.suffix.lower() != '.nef' else '内嵌 JPEG')
            r.item.setIcon(make_thumb_icon(r.thumb_im, r.flag, r.rating))
            if r == self.current() and self.canvas.before is None:
                self.canvas.before = pix(quick_im)
                self.canvas.update()
                self._update_meta_labels(r)
                self.src.setText('正在准备高清预览…')
        if self._event_pending and all(ph.stage2_ready or ph.err for ph in self.photos):
            self._event_pending = False
            self.regrade()
        self.status()
        self.pump()

    def _on_stage2(self, r: Photo, payload):
        if self.closing:
            return
        self.pending_s2.discard(r)
        if r not in self.photos:
            self.pump()
            return
        if isinstance(payload, Exception):
            self._mark_photo_error(r, payload)
        else:
            entry,r.reading = payload
            r.baseline = entry.auto_recipe
            if r.decision is None:
                r.decision = self._individual(r)
            r.stage2_ready = True
            r.source = entry.source
            r.diag = entry.diag
            r.meta = entry.meta
            r.full_wh = entry.full_wh
            r.content_key = entry.content_key
            r.x = entry.auto_recipe['x_feat']
            r.auto_tags = list(entry.auto_recipe.get('tags', []))
            if r.thumb_im is None:
                srgb_u8 = linear_to_srgb_u8(entry.lin_f32)
                im_tmp = Image.fromarray(srgb_u8)
                im_tmp.thumbnail((112, 74))
                r.thumb_im = im_tmp
                r.item.setIcon(make_thumb_icon(r.thumb_im, r.flag, r.rating))
            if r.diag:
                r.item.setToolTip(f'{r.path}\n{r.diag.format_tooltip(r.full_diag)}')
            self._decorate(r)
            if r == self.current():
                self.show_image(r, entry)
        if self._event_pending and all(ph.stage2_ready or ph.err for ph in self.photos):
            self._event_pending = False
            self.regrade()
        else:
            self._show_review()
        self.status()
        self.pump()

    def _mark_photo_error(self, r: Photo, exc: Exception):
        if isinstance(exc, PhotoDecodeError):
            r.diag = exc.diag
            r.err_kind = exc.diag.error_kind
            r.err = str(exc)
        else:
            r.err_kind = 'decode_error'
            r.err = f'解码异常：{type(exc).__name__}: {exc}'
        short = ERROR_LABELS.get(r.err_kind, '读取失败')
        r.item.setText(short)
        r.item.setToolTip(f'{r.path}\n{r.err}')
        if r == self.current():
            self.canvas.error = True
            self.canvas.before = self.canvas.after = None
            self.canvas.update()
            self.src.setText(f'读取失败 · {short}')
            self.src.setToolTip(r.err)
            self.quality_tip.hide()
            self.message.setText(r.err)

    # ==================== 照片切换与 UI 参数同步 ====================
    def current(self) -> Photo | None:
        n = self.list.currentRow()
        return self.photos[n] if 0 <= n < len(self.photos) else None

    def step(self, k: int):
        n = self.list.currentRow() + k
        while 0 <= n < len(self.photos) and self.photos[n].item.isHidden():
            n += 1 if k>0 else -1
        if 0 <= n < len(self.photos):
            self.list.setCurrentRow(n)

    def view(self, k: int):
        for i, b in enumerate(self.views):
            b.setChecked(k == i)
        self.canvas.mode = k
        self.canvas.update()

    def _update_meta_labels(self, r: Photo):
        self.file.setText(self.file.fontMetrics().elidedText(r.path.name, Qt.ElideMiddle, 172))
        self.file.setToolTip(str(r.path))
        self.type.setText(r.path.suffix[1:].upper())
        if r.meta:
            parts = [x for x in [
                f'ISO {r.meta.iso}' if r.meta.iso else '',
                r.meta.shutter,
                f'f/{r.meta.aperture:.1f}' if r.meta.aperture else '',
            ] if x]
            self.exif_badge.setText(' · '.join(parts))
        else:
            self.exif_badge.clear()
        flag_str = '已留用' if r.flag == 1 else ('已筛掉' if r.flag == -1 else '')
        stars = ('★' * r.rating) if r.rating > 0 else ''
        cull_txt = f'({r.cull_reason})' if r.cull_reason else ''
        self.star_lbl.setText('  '.join(x for x in (flag_str, stars, cull_txt) if x))

    def select(self, n: int):
        self.seq += 1
        self.canvas.before = self.canvas.after = None
        self.canvas.full_after = None
        self.canvas.error = False
        self.canvas.set_wb_picker(False)
        self.wb_btn.setChecked(False)
        if self.btn_crop_mode.isChecked():
            self.btn_crop_mode.blockSignals(True)
            self.btn_crop_mode.setChecked(False)
            self.btn_crop_mode.setText('调整构图框 (R)')
            self.btn_crop_mode.blockSignals(False)
            self.canvas.crop_mode = False
        if self.btn_spot_mode.isChecked():
            self.btn_spot_mode.blockSignals(True)
            self.btn_spot_mode.setChecked(False)
            self.btn_spot_mode.blockSignals(False)
            self.canvas.set_spot_mode(False)
        if not self.btn_compare.isChecked():
            self.canvas.fit()
        self.hist.set_image(None)

        r = self.current()
        if not r:
            return
        self._update_meta_labels(r)
        self.match.clear()
        self.src.clear()
        self.quality_tip.hide()
        self._load_params_into_widgets(r)
        self._show_review()
        self.status()

        if r.err:
            short = ERROR_LABELS.get(r.err_kind, '读取失败')
            self.canvas.error = True
            self.canvas.update()
            self.src.setText(f'读取失败 · {short}')
            self.src.setToolTip(r.err)
            self.message.setText(r.err)
            return

        entry = self.proxy_mgr.get(r.path)
        if entry is not None:
            self.show_image(r, entry)
        else:
            if r.quick_im is not None:
                self.canvas.before = pix(r.quick_im)
                self.canvas.update()
                self.src.setText('正在准备高清预览…')
            self.pump()

    def _sync_venue_buttons(self, preset_id: str):
        for v_pid, vb in self._venue_btns.items():
            vb.blockSignals(True)
            vb.setChecked(v_pid == preset_id)
            vb.blockSignals(False)

    def _load_params_into_widgets(self, r: Photo):
        self.loading = True
        p = r.params
        self.sec_basic.set_module_enabled(p.basic_enabled)
        self.sec_geo.set_module_enabled(p.geo_enabled)
        self.sec_hsl.set_module_enabled(p.hsl_enabled)
        self.sec_curve.set_module_enabled(p.curve_enabled)
        self.sec_mask.set_module_enabled(p.masks_enabled)

        self._sync_venue_buttons(p.venue_hint)
        for i in range(self.preset_combo.count()):
            if self.preset_combo.itemData(i) == p.preset_id:
                self.preset_combo.setCurrentIndex(i)
                break

        self.btn_quick_upright.setChecked(bool(p.geo_enabled and p.upright_mode != 'off'))
        self.btn_smart_denoise.setChecked(bool(getattr(p, 'smart_denoise', False)))
        self.btn_color_harmonize.setChecked(bool(getattr(p, 'color_harmonize', False)))
        self.btn_anti_moire.setChecked(bool(getattr(p, 'anti_moire', False)))

        raw_vals = {
            'strength': round(p.strength),
            'temp': round(p.temp),
            'tint': round(p.tint),
            'exposure': round(p.exposure * 100),
            'contrast': round(p.contrast),
            'highlights': round(p.highlights),
            'shadows': round(p.shadows),
            'whites': round(p.whites),
            'blacks': round(p.blacks),
            'clarity': round(p.clarity),
            'dehaze': round(p.dehaze),
            'vibrance': round(p.vibrance),
            'saturation': round(p.saturation),
            'luma_nr': round(p.luma_nr),
            'color_nr': round(p.color_nr),
        }
        for k, (sl, vl) in self._basic_widgets.items():
            sl.setValue(raw_vals[k])
            self._format_slider_label(sl, vl)

        for i in range(self.upright_cb.count()):
            if self.upright_cb.itemData(i) == p.upright_mode:
                self.upright_cb.setCurrentIndex(i)
                break
        for i in range(self.aspect_cb.count()):
            if self.aspect_cb.itemData(i) == p.crop_aspect:
                self.aspect_cb.setCurrentIndex(i)
                break
        self.constrain_chk.setChecked(p.constrain_crop)
        self.defringe_chk.setChecked(bool(getattr(p, 'defringe', True)))
        self.dual_wb_chk.setChecked(bool(getattr(p, 'dual_wb', False)))
        spots = tuple(getattr(p, 'spot_heals', ()))
        self.btn_spot_clear.setVisible(len(spots) > 0)
        if self.canvas.spot_mode:
            self.canvas.spot_points = spots

        geo_vals = {
            'rotate': round(p.rotate * 10),
            'persp_v': round(p.persp_v),
            'persp_h': round(p.persp_h),
            'persp_scale': round(p.persp_scale),
            'lens_distortion': round(p.lens_distortion),
            'lens_vignette': round(p.lens_vignette),
        }
        for k, (sl, vl) in self._geo_widgets.items():
            sl.setValue(geo_vals[k])
            self._format_slider_label(sl, vl)

        self.hsl_widget.set_hsl(p.hsl_hue, p.hsl_sat, p.hsl_lum)
        self.curve_widget.set_curves(p.curve_preset, p.curve_rgb, p.curve_r, p.curve_g, p.curve_b)
        self.mask_widget.set_masks(p.masks)
        sel_layer = self.mask_widget.selected_layer()
        self._selected_mask_id = sel_layer.id if sel_layer else ''
        self._sync_canvas_mask_handle(p)
        self._update_section_badges(p)
        self._update_undo_buttons(r)
        self._refresh_pro_toggle_text()
        self.loading = False

    @staticmethod
    def _format_slider_label(sl: Slider, lbl: QLabel):
        v = sl.value()
        fmt = sl.property('fmt')
        if fmt == 'pct':
            lbl.setText(f'{v}%')
        elif fmt == 'ev':
            lbl.setText(f'{v / 100.0:+.2f}')
        elif fmt == 'deg':
            lbl.setText(f'{v / 10.0:+.1f}°')
        elif fmt == 'nr':
            lbl.setText('自动' if v < 0 else f'{v}')
        else:
            lbl.setText(f'{v:+d}')

    def _update_section_badges(self, p: EditParams):
        self.sec_hsl.set_badge('已调' if p.has_hsl() else '')
        self.sec_curve.set_badge(
            CURVE_PRESETS[p.curve_preset]['name'].split('（')[0]
            if (p.has_curve() and p.curve_preset in CURVE_PRESETS)
            else ('自定义' if p.has_curve() else '')
        )
        self.sec_mask.set_badge(f'{len(p.masks)} 个' if p.masks else '')
        self.sec_geo.set_badge('已开' if p.has_geometry() else '')
        self.btn_quick_upright.setChecked(bool(p.geo_enabled and p.upright_mode != 'off'))
        self.btn_smart_denoise.setChecked(bool(getattr(p, 'smart_denoise', False)))
        self.btn_color_harmonize.setChecked(bool(getattr(p, 'color_harmonize', False)))
        self.btn_anti_moire.setChecked(bool(getattr(p, 'anti_moire', False)))
        self._refresh_pro_toggle_text()

    def _update_undo_buttons(self, r: Photo | None):
        self.btn_undo.setEnabled(bool(r and r.history.can_undo()))
        self.btn_redo.setEnabled(bool(r and r.history.can_redo()))

    def _sync_canvas_mask_handle(self, p: EditParams):
        if not p.masks_enabled or not self._selected_mask_id:
            self.canvas.set_active_mask_handle('', None)
            return
        layer = next((m for m in p.masks if m.id == self._selected_mask_id and m.enabled), None)
        if layer and layer.kind in ('linear', 'radial'):
            self.canvas.set_active_mask_handle(layer.kind, layer.geom)
        else:
            self.canvas.set_active_mask_handle('', None)

    def show_image(self, r: Photo, entry: ProxyEntry):
        self.canvas.full_wh = entry.full_wh
        self.canvas.before = pix(entry.base_srgb_u8)
        self.canvas.after = None
        self.canvas.update()
        # 严格保持 'JPEG 原图' 等标准文案兼容 test_decode_diag.py
        src_map = {
            'RAW': 'RAW 原片',
            'RAW (DNG)': 'RAW · 本地 DNG',
            'WIC RGB48': '系统解码 · RGB 48 位',
            'WIC RGB24': '系统解码 · RGB 24 位',
            '内嵌 JPEG': 'NEF · 内嵌 JPEG',
            'JPG': 'JPEG 原图',
        }
        self.src.setText(src_map.get(r.source, r.source))
        self.src.setToolTip(r.diag.format_tooltip(r.full_diag) if r.diag else '')
        active_ar = recipe_for(r,entry,r.params)
        sc_txt = active_ar.get('scene_name', '')
        self.match.setText(f'AI 识别：{sc_txt}' if r.params.preset_id == 'campus_auto' and sc_txt else sc_txt)
        self.refresh()

    # ==================== 参数编辑回调、防抖渲染与撤销/重做 ====================
    def _persist_photo(self, r: Photo):
        old,old_flag,_ = self.store.get_photo_state(r.path)
        self.store.update_photo_state(r.path, r.params, r.flag, r.rating)
        self.store.save()
        old = old or self.presets.get_default_params()
        if ((old_flag==-1)!=(r.flag==-1) or old.venue_hint!=r.params.venue_hint
                or old.auto_enabled!=r.params.auto_enabled or old.basic_enabled!=r.params.basic_enabled):
            self.regrade()

    def _push_undo_snapshot(self, desc: str = '微调参数'):
        r = self.current()
        if not r:
            return
        if r.history.push(r.params, desc):
            self._update_undo_buttons(r)
            self._persist_photo(r)

    def _commit_param_update(self, desc: str, **kwargs):
        if self.loading:
            return
        r = self.current()
        if not r:
            return
        r.params = r.params.with_updates(**kwargs)
        r.history.push(r.params, desc)
        self._update_section_badges(r.params)
        self._sync_canvas_mask_handle(r.params)
        self._update_undo_buttons(r)
        self._persist_photo(r)
        self._schedule_render(10)

    def undo_edit(self):
        r = self.current()
        if not r:
            return
        res = r.history.undo()
        if res:
            r.params, desc = res
            self._load_params_into_widgets(r)
            self._persist_photo(r)
            self.message.setText(f'已撤销：{desc}')
            self._schedule_render(5)

    def redo_edit(self):
        r = self.current()
        if not r:
            return
        res = r.history.redo()
        if res:
            r.params, desc = res
            self._load_params_into_widgets(r)
            self._persist_photo(r)
            self.message.setText(f'已重做：{desc}')
            self._schedule_render(5)

    def _on_basic_slider_live(self, key: str, sl: Slider, lbl: QLabel):
        self._format_slider_label(sl, lbl)
        if self.loading:
            return
        r = self.current()
        if not r:
            return
        val = sl.value() / 100.0 if key == 'exposure' else float(sl.value())
        r.params = r.params.with_updates(**{key: val})
        self._refresh_pro_toggle_text()
        self._schedule_render(32)

    def _on_geo_slider_live(self, key: str, sl: Slider, lbl: QLabel):
        self._format_slider_label(sl, lbl)
        if self.loading:
            return
        r = self.current()
        if not r:
            return
        val = sl.value() / 10.0 if key == 'rotate' else float(sl.value())
        r.params = r.params.with_updates(**{key: val})
        self._update_section_badges(r.params)
        self._schedule_render(32)

    def _toggle_quick_upright(self):
        want_on = self.btn_quick_upright.isChecked()
        self._set_upright_mode('auto' if want_on else 'off')

    def _toggle_smart_denoise(self):
        on = self.btn_smart_denoise.isChecked()
        self._commit_param_update('开启一键净噪' if on else '关闭一键净噪', smart_denoise=on)
        self.message.setText('已开启「一键净噪」：按 ISO 定向净肤净暗部并锁住五官与文字锐度' if on else '已关闭「一键净噪」')

    def _toggle_color_harmonize(self):
        on = self.btn_color_harmonize.isChecked()
        self._commit_param_update('开启色彩和谐' if on else '关闭色彩和谐', color_harmonize=on)
        self.message.setText('已开启「色彩和谐」：分区域消除人像染光色溢与局部荧光刺眼块，保留真实固有色' if on else '已关闭「色彩和谐」')

    def _toggle_anti_moire(self):
        on = self.btn_anti_moire.isChecked()
        self._commit_param_update('开启去摩尔纹' if on else '关闭去摩尔纹', anti_moire=on)
        self.message.setText('已开启「去摩尔纹」：自动消除 LED 大屏与织物彩虹水波干涉纹' if on else '已关闭「去摩尔纹」')

    def _open_match_look_menu(self):
        if not self.photos:
            return
        menu = QMenu(self)
        act_cur_to_all = menu.addAction('以当前照片为基准，统一整场其余照片色调')
        act_ext_to_cur = menu.addAction('选一张外部标准样片，给当前照片追色…')
        act_ext_to_all = menu.addAction('选一张外部标准样片，统一整场所有照片色调…')
        menu.addSeparator()
        act_learn_dir = menu.addAction('从过审成片文件夹 3 秒自学习新场馆预设…')
        act_cur_to_all.setEnabled(len(self.photos) > 1 and self.current() is not None and not self.current().err)
        act_ext_to_cur.setEnabled(self.current() is not None and not self.current().err)
        picked = menu.exec(self.btn_match_look.mapToGlobal(self.btn_match_look.rect().bottomLeft()))
        if picked == act_cur_to_all:
            self.match_batch_to_current()
        elif picked == act_ext_to_cur:
            self._pick_external_and_match(apply_all=False)
        elif picked == act_ext_to_all:
            self._pick_external_and_match(apply_all=True)
        elif picked == act_learn_dir:
            self.learn_preset_from_approved_folder()

    def _get_photo_rendered_ref_u8(self, r: Photo) -> np.ndarray | None:
        entry = self.proxy_mgr.get(r.path)
        if entry is not None:
            after_u8, _, _ = render_proxy_photo(entry, r.params, recipe=recipe_for(r,entry,r.params))
            return after_u8
        if r.quick_im is not None:
            lin_q = srgb_u8_to_linear(np.asarray(r.quick_im, dtype=np.uint8))
            ar = compute_campus_auto(lin_q, self.ref, meta=r.meta, source=r.source, venue_hint=r.params.venue_hint)
            s_f = apply_color_pipeline(lin_q, r.params, auto_recipe=ar, meta=r.meta, skip_auto_denoise=True, fast_preview=True)
            return (np.clip(s_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return None

    def apply_reference_look_to_targets(self, ref_rgb_u8: np.ndarray, targets: list[Photo], label_desc: str = '统一归色') -> int:
        applied = 0
        for r in targets:
            if r.err:
                continue
            entry = self.proxy_mgr.get(r.path)
            if entry is not None:
                tgt_lin = entry.lin_f32
                tgt_ar = recipe_for(r,entry,r.params)
            else:
                q_im = r.quick_im
                if q_im is None:
                    try:
                        q_im, r_meta, _ = extract_quick_preview(r.path, max_edge=768)
                        r.quick_im = q_im
                        if r.meta is None:
                            r.meta = r_meta
                    except Exception:
                        continue
                tgt_lin = srgb_u8_to_linear(np.asarray(q_im, dtype=np.uint8))
                tgt_ar = compute_campus_auto(tgt_lin, self.ref, meta=r.meta, source=r.source, venue_hint=r.params.venue_hint)
            r.params = match_reference_look(ref_rgb_u8, tgt_lin, r.params, target_auto_recipe=tgt_ar, meta=r.meta)
            r.history.push(r.params, label_desc)
            self.store.update_photo_state(r.path, r.params, r.flag, r.rating)
            applied += 1
        self.store.save()
        cur = self.current()
        if cur and cur in targets:
            self._load_params_into_widgets(cur)
            self._schedule_render(10)
        return applied

    def match_batch_to_current(self):
        cur = self.current()
        if not cur or cur.err:
            return
        ref_u8 = self._get_photo_rendered_ref_u8(cur)
        if ref_u8 is None:
            return
        targets = [r for r in self.photos if r is not cur and not r.err and r.flag != -1]
        cnt = self.apply_reference_look_to_targets(ref_u8, targets, f'统一归色（基准：{cur.path.name}）')
        self.message.setText(f'离线统一归色完成：已将同场其余 {cnt} 张照片对齐至「{cur.path.name}」的色调与明暗（滑块可继续微调）')

    def _pick_external_and_match(self, apply_all: bool):
        p_str, _ = QFileDialog.getOpenFileName(
            self, '选择作为色调基准的参考照片', '',
            '照片文件 (*.jpg *.jpeg *.nef *.JPG *.JPEG *.NEF)',
        )
        if not p_str:
            return
        try:
            ref_u8, _, _ = extract_quick_preview(Path(p_str), max_edge=960)
        except Exception as e:
            self.message.setText(f'读取参考图失败：{e}')
            return
        targets = [r for r in self.photos if not r.err and r.flag != -1] if apply_all else ([self.current()] if self.current() else [])
        cnt = self.apply_reference_look_to_targets(ref_u8, targets, f'参考图追色（{Path(p_str).name}）')
        self.message.setText(f'离线追色完成：已根据参考图「{Path(p_str).name}」对齐 {cnt} 张照片色调')

    def trigger_smart_cull(self):
        if self.culling_active or not self.photos:
            return
        valid_photos = [r for r in self.photos if not r.err]
        if not valid_photos:
            self.message.setText('当前列表中没有可筛的有效照片')
            return
        self.culling_active = True
        self.btn_smart_cull.setEnabled(False)
        self.btn_smart_cull.setText('正在智能筛片…')
        self.message.setText(f'正在对 {len(valid_photos)} 张照片做相似机位聚组、对焦清晰度与眨眼检测…')
        snapshot = list(self.photos)
        self.cull_runner.submit(self._run_smart_cull_worker, snapshot)

    def _run_smart_cull_worker(self, snapshot: list[Photo]):
        try:
            inputs: list[CullItemInput] = []
            for idx, r in enumerate(snapshot):
                if r.err:
                    inputs.append(CullItemInput(index=idx, name=r.path.name, rgb_u8=None, is_error=True))
                    continue
                im_arr = None
                if r.quick_im is not None:
                    im_arr = np.asarray(r.quick_im, dtype=np.uint8)
                else:
                    try:
                        q_u8, q_meta, _ = extract_quick_preview(r.path, max_edge=768)
                        r.quick_im = q_u8
                        if r.meta is None:
                            r.meta = q_meta
                        im_arr = q_u8
                    except Exception:
                        if r.thumb_im is not None:
                            im_arr = np.asarray(r.thumb_im, dtype=np.uint8)
                cap_ts = r.meta.capture_time if r.meta else ''
                inputs.append(CullItemInput(
                    index=idx, name=r.path.name, rgb_u8=im_arr,
                    capture_time=cap_ts, existing_flag=r.flag, is_error=bool(r.err or im_arr is None),
                ))
            summary = run_smart_cull(inputs)
            self.bus.cull_done.emit((snapshot, summary))
        except Exception as e:
            self.bus.cull_done.emit(f'智能筛片异常：{type(e).__name__}: {e}')

    def _on_cull_done(self, payload):
        self.culling_active = False
        self.btn_smart_cull.setEnabled(True)
        self.btn_smart_cull.setText('AI 智能筛片')
        if self.closing:
            return
        if isinstance(payload, str):
            self.message.setText(payload)
            return
        snapshot, summary = payload
        if snapshot != self.photos:
            return
        self._pre_cull_backup = [(r, r.flag, r.cull_reason) for r in self.photos]
        for r, dec in zip(self.photos, summary.decisions):
            if r.err:
                continue
            r.cull_group_id = dec.group_id
            r.cull_reason = dec.reason
            r.flag = dec.recommended_flag
            if r.item is not None:
                r.item.setIcon(make_thumb_icon(r.thumb_im, r.flag, r.rating))
                tip = f'{r.path.name}\nAI 筛片：{dec.reason}（综合分 {dec.score:.0f} · 锐度 {dec.sharpness:.1f}）'
                r.item.setToolTip(tip)
            self.store.update_photo_state(r.path, r.params, r.flag, r.rating)
        self.store.save()
        self.btn_cull_undo.setVisible(True)
        self.regrade()
        cur = self.current()
        if cur:
            self._update_meta_labels(cur)
            self._refresh_quality_feedback(cur)
        self.status()
        self.message.setText(summary.banner_text())

    def restore_pre_cull(self):
        if not self._pre_cull_backup:
            return
        for r, old_flag, old_reason in self._pre_cull_backup:
            if r in self.photos and not r.err:
                r.flag = old_flag
                r.cull_reason = old_reason
                if r.item is not None:
                    r.item.setIcon(make_thumb_icon(r.thumb_im, r.flag, r.rating))
                self.store.update_photo_state(r.path, r.params, r.flag, r.rating)
        self.store.save()
        self._pre_cull_backup.clear()
        self.btn_cull_undo.hide()
        self.regrade()
        cur = self.current()
        if cur:
            self._update_meta_labels(cur)
            self._refresh_quality_feedback(cur)
        self.status()
        self.message.setText('已恢复 AI 智能筛片之前的选片标记')

    def _on_upright_mode_picked(self, idx: int):
        mode = str(self.upright_cb.itemData(idx) or 'off')
        self._set_upright_mode(mode)

    def _set_upright_mode(self, mode: str):
        for i in range(self.upright_cb.count()):
            if self.upright_cb.itemData(i) == mode:
                self.upright_cb.setCurrentIndex(i)
                break
        self.btn_quick_upright.setChecked(mode != 'off')
        self._commit_param_update('切换画面自动拉正', upright_mode=mode, geo_enabled=True)
        self.sec_geo.set_module_enabled(True)

    def _on_aspect_picked(self, idx: int):
        ak = str(self.aspect_cb.itemData(idx) or 'original')
        r = self.current()
        if r and self.canvas.crop_mode:
            temp_p = r.params.with_updates(crop_aspect=ak, geo_enabled=True)
            asp_v = self._resolve_aspect_ratio_val(temp_p)
            new_box = self._init_crop_box_for_aspect(r.params.crop_box, asp_v) if ak != 'free' else r.params.crop_box
            self.canvas.set_crop_state(True, new_box, asp_v)
            self._commit_param_update('切换裁切比例', crop_aspect=ak, crop_box=new_box, geo_enabled=True)
            return
        self._commit_param_update('切换裁切比例', crop_aspect=ak, geo_enabled=True)

    def _on_constrain_toggled(self, checked: bool):
        if not self.loading:
            self._commit_param_update('切换自动裁黑边', constrain_crop=bool(checked))

    def _on_defringe_toggled(self, checked: bool):
        if not self.loading:
            self._commit_param_update('切换自动去紫边/绿边', defringe=bool(checked))

    def _on_dual_wb_toggled(self, checked: bool):
        if not self.loading:
            self._commit_param_update('切换人景双色温解耦', dual_wb=bool(checked))

    def _resolve_aspect_ratio_val(self, p: EditParams) -> float | None:
        ak = p.crop_aspect
        if ak == 'free':
            return None
        if ak == 'original':
            a = self.canvas.after or self.canvas.before
            if a and a.width() > 0 and a.height() > 0:
                return float(a.width()) / float(a.height())
            return 1.5
        val = CROP_ASPECTS.get(ak, ('', None))[1]
        return float(val) if val else None

    def _init_crop_box_for_aspect(self, cur_box: tuple[float, float, float, float], target_wh_asp: float | None) -> tuple[float, float, float, float]:
        if target_wh_asp is None or target_wh_asp <= 0:
            return cur_box
        a = self.canvas.after or self.canvas.before
        if not a or a.width() <= 0 or a.height() <= 0:
            return cur_box
        img_asp = float(a.width()) / float(a.height())
        ratio_uv = target_wh_asp / max(img_asp, 1e-4)
        u0, v0, u1, v1 = cur_box
        cx, cy = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        bw, bh = u1 - u0, v1 - v0
        if bw / max(bh, 1e-4) > ratio_uv:
            bw = bh * ratio_uv
        else:
            bh = bw / ratio_uv
        bw = min(1.0, bw)
        bh = min(1.0, bh)
        nu0 = float(np.clip(cx - 0.5 * bw, 0.0, 1.0 - bw))
        nv0 = float(np.clip(cy - 0.5 * bh, 0.0, 1.0 - bh))
        return (round(nu0, 4), round(nv0, 4), round(nu0 + bw, 4), round(nv0 + bh, 4))

    def _toggle_crop_mode(self):
        r = self.current()
        if not r or r.err:
            self.btn_crop_mode.setChecked(False)
            return
        on = self.btn_crop_mode.isChecked()
        if on:
            if self.btn_spot_mode.isChecked():
                self.btn_spot_mode.setChecked(False)
                self.canvas.set_spot_mode(False)
            if self.wb_btn.isChecked():
                self.wb_btn.setChecked(False)
                self.canvas.set_wb_picker(False)
            self.btn_crop_mode.setText('● 完成构图 (R)')
            # 先渲染未裁切全画幅底图，确保可自由向四周重设构图框
            entry = self.proxy_mgr.get(r.path)
            if entry is not None:
                after_u8, before_u8, _ = render_proxy_photo(entry, r.params, omit_user_crop=True, recipe=recipe_for(r,entry,r.params))
                self.canvas.before = pix(before_u8)
                self.canvas.set_after_image(after_u8)
            asp_val = self._resolve_aspect_ratio_val(r.params)
            init_box = r.params.crop_box
            if init_box == (0.0, 0.0, 1.0, 1.0) and r.params.crop_aspect not in ('original', 'free'):
                init_box = self._init_crop_box_for_aspect(init_box, asp_val)
                r.params = r.params.with_updates(crop_box=init_box, geo_enabled=True)
            self.canvas.set_crop_state(True, init_box, asp_val)
            self.message.setText('已进入九宫格构图模式：拖动框内平移构图，拖四角/四边缩放，再点「● 完成构图 (R)」生效')
        else:
            self.btn_crop_mode.setText('调整构图框 (R)')
            self.canvas.set_crop_state(False, r.params.crop_box, None)
            self._schedule_render(5)
            self.message.setText('已应用新的构图裁切')

    def _on_canvas_crop_box(self, box_tuple: tuple[float, float, float, float], commit: bool):
        r = self.current()
        if not r:
            return
        r.params = r.params.with_updates(crop_box=tuple(float(x) for x in box_tuple), geo_enabled=True)
        self.sec_geo.set_module_enabled(True)
        self._update_section_badges(r.params)
        if commit:
            self._push_undo_snapshot('调整构图裁切框')

    def _reset_crop(self):
        r = self.current()
        if not r:
            return
        if self.btn_crop_mode.isChecked():
            self.btn_crop_mode.setChecked(False)
            self.btn_crop_mode.setText('调整构图框 (R)')
            self.canvas.set_crop_state(False, (0.0, 0.0, 1.0, 1.0), None)
        self._commit_param_update('重置构图裁切', crop_box=(0.0, 0.0, 1.0, 1.0), crop_aspect='original')
        self._load_params_into_widgets(r)
        self.message.setText('已恢复原图完整构图')

    def _toggle_spot_mode(self):
        r = self.current()
        if not r or r.err:
            self.btn_spot_mode.setChecked(False)
            return
        on = self.btn_spot_mode.isChecked()
        if on and self.btn_crop_mode.isChecked():
            self.btn_crop_mode.setChecked(False)
            self.btn_crop_mode.setText('调整构图框 (R)')
            self.canvas.crop_mode = False
        self.canvas.set_spot_mode(on, getattr(r.params, 'spot_heals', ()))
        self.message.setText('去小灰点模式：左键点击擦除传感器灰点/小杂斑，右键圆圈撤销，滚轮调大小' if on else '已退出去小灰点画笔')

    def _on_spot_added(self, u: float, v: float, r_norm: float):
        r = self.current()
        if not r:
            return
        cur_spots = list(getattr(r.params, 'spot_heals', ()))
        cur_spots.append((u, v, r_norm))
        new_spots = tuple(cur_spots)
        self.canvas.spot_points = new_spots
        self.btn_spot_clear.setVisible(True)
        self._commit_param_update('擦除小灰点/杂斑', spot_heals=new_spots)

    def _on_spot_removed(self, idx: int):
        r = self.current()
        if not r:
            return
        cur_spots = list(getattr(r.params, 'spot_heals', ()))
        if 0 <= idx < len(cur_spots):
            cur_spots.pop(idx)
            new_spots = tuple(cur_spots)
            self.canvas.spot_points = new_spots
            self.btn_spot_clear.setVisible(len(new_spots) > 0)
            self._commit_param_update('撤销单处灰点擦除', spot_heals=new_spots)

    def _clear_spots(self):
        r = self.current()
        if not r:
            return
        self.canvas.spot_points = ()
        self.btn_spot_clear.hide()
        self._commit_param_update('清除全部灰点修补', spot_heals=())
        self.message.setText('已清除本张照片的所有灰点修补标记')

    def _toggle_face_strip(self):
        on = self.btn_faces.isChecked()
        self.face_strip.setVisible(on)
        if on:
            self._refresh_face_strip_for_current()
            self.full1to1_timer.start(40)

    def _on_face_card_clicked(self, u: float, v: float):
        r = self.current()
        if self._last_full_u8 is not None and r is not None and self._last_full_u8[0] is r and self._last_full_u8[1] == self.seq:
            self.canvas.set_full_res_after(self._last_full_u8[2])
        self.canvas.zoom_to_uv(u, v)
        self.full1to1_timer.start(30)

    def _refresh_face_strip_for_current(self, true_1to1_u8: np.ndarray | None = None):
        if not self.face_strip.isVisible():
            return
        r = self.current()
        if not r or r.err:
            self.face_strip.set_cards([])
            return
        if true_1to1_u8 is not None:
            cards = extract_face_closeups(true_1to1_u8, is_true_1to1=True)
            self.face_strip.set_cards(cards)
            return
        if self._last_full_u8 is not None and self._last_full_u8[0] is r and self._last_full_u8[1] == self.seq:
            cards = extract_face_closeups(self._last_full_u8[2], is_true_1to1=True)
            self.face_strip.set_cards(cards)
            return
        if self.canvas._after_arr is not None:
            cards = extract_face_closeups(self.canvas._after_arr, is_true_1to1=False)
            self.face_strip.set_cards(cards)

    def _toggle_compare_view(self):
        on = self.btn_compare.isChecked()
        r = self.current()
        if on and r and not r.err and (self.canvas.after or self.canvas.before):
            self._compare_ref_photo = r
            self._compare_ref_pm = self.canvas.after or self.canvas.before
            self.canvas.set_compare_state(True, self._compare_ref_pm, r.path.name, r.path.name)
            self.message.setText(f'已锁定「{r.path.name}」在左半屏，请按 ← / → 切换其他照片在右半屏同步放大比对表情与清晰度')
        else:
            self.btn_compare.setChecked(False)
            self._compare_ref_photo = None
            self._compare_ref_pm = None
            self.canvas.set_compare_state(False)
            self.message.setText('已退出双图并排比选模式')

    def _trigger_full1to1_if_needed(self):
        if self.closing or self.canvas.crop_mode:
            return
        r = self.current()
        if not r or r.err:
            return
        need = (self.canvas.zoom >= 1.28) or self.face_strip.isVisible()
        if not need:
            return
        if self._last_full_u8 is not None and self._last_full_u8[0] is r and self._last_full_u8[1] == self.seq:
            self.canvas.set_full_res_after(self._last_full_u8[2])
            self._refresh_face_strip_for_current(self._last_full_u8[2])
            return
        self._full1to1_seq = self.seq
        self.full1to1_pool.submit(self._render_full1to1_worker, self._full1to1_seq, r, r.params)

    def _render_full1to1_worker(self, req_seq: int, r: Photo, params: EditParams):
        try:
            cached = self._cached_full_lin
            if cached is not None and cached[0] == r.path:
                lin_full, meta = cached[1], cached[2]
            else:
                lin_full, _src, _diag, meta, _ = decode_linear_photo(r.path, small=False)
                self._cached_full_lin = (r.path, lin_full, meta)
            if req_seq != self.seq or self.closing:
                return

            entry = self.proxy_mgr.get(r.path)
            if entry is not None:
                auto_recipe = recipe_for(r,entry,params)
                upright_est = r.upright_est
            else:
                h_f, w_f = lin_full.shape[:2]
                sc = min(1.0, 960.0 / max(1, max(h_f, w_f)))
                sm = cv2.resize(lin_full, (max(32, round(w_f * sc)), max(32, round(h_f * sc))), interpolation=cv2.INTER_AREA)
                auto_recipe = adjusted(compute_campus_auto(sm, self.ref, meta=meta, venue_hint=params.venue_hint),r)
                upright_est = detect_upright(linear_to_srgb_u8(sm), mode=params.upright_mode) if (params.geo_enabled and params.upright_mode != 'off') else None

            warped_lin = apply_geometry(lin_full, params, upright=upright_est)
            mask_fn = None
            if params.has_active_masks():
                from masking import apply_local_masks
                mask_fn = apply_local_masks
            ckey = fast_content_key(r.path)
            srgb_f32 = apply_color_pipeline(
                warped_lin, params, auto_recipe=auto_recipe, meta=meta,
                content_key=ckey, mask_fn=mask_fn, skip_auto_denoise=False,
                in_place=(warped_lin is not lin_full), fast_preview=False,
            )
            full_u8 = (np.clip(srgb_f32, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            self.bus.full1to1_ready.emit(req_seq, r, full_u8)
        except Exception as e:
            self.bus.full1to1_ready.emit(req_seq, r, f'1:1 原片渲染失败: {e}')

    def _on_full1to1_ready(self, req_seq: int, r: Photo, result):
        if self.closing or req_seq != self.seq or r is not self.current():
            return
        if isinstance(result, str):
            self.message.setText(result)
            return
        self._last_full_u8 = (r, req_seq, result)
        if self.canvas.zoom >= 1.28:
            self.canvas.set_full_res_after(result)
        if self.face_strip.isVisible():
            self._refresh_face_strip_for_current(result)

    def _on_hsl_changed(self, hue, sat, lum, commit: bool):
        if self.loading:
            return
        r = self.current()
        if not r:
            return
        r.params = r.params.with_updates(hsl_hue=hue, hsl_sat=sat, hsl_lum=lum)
        self._update_section_badges(r.params)
        if commit:
            self._push_undo_snapshot('调整八色调色')
        self._schedule_render(30)

    def _on_curve_changed(self, preset_key: str, rgb, cr, cg, cb, commit: bool):
        if self.loading:
            return
        r = self.current()
        if not r:
            return
        r.params = r.params.with_updates(
            curve_preset=preset_key, curve_rgb=rgb, curve_r=cr, curve_g=cg, curve_b=cb
        )
        self._update_section_badges(r.params)
        if commit:
            self._push_undo_snapshot('调整色调曲线')
        self._schedule_render(28)

    def _on_masks_changed(self, masks: tuple[MaskLayer, ...], commit: bool):
        if self.loading:
            return
        r = self.current()
        if not r:
            return
        r.params = r.params.with_updates(masks=masks)
        sel = self.mask_widget.selected_layer()
        self._selected_mask_id = sel.id if sel else ''
        self._sync_canvas_mask_handle(r.params)
        self._update_section_badges(r.params)
        if commit:
            self._push_undo_snapshot('调整 AI 局部蒙版')
        self._schedule_render(35)

    def _on_mask_overlay_toggled(self, show_red: bool, layer_id: str):
        self._show_mask_overlay = bool(show_red)
        self._selected_mask_id = layer_id or ''
        self._schedule_render(10)

    def _on_selected_mask_changed(self, layer_id: str):
        self._selected_mask_id = layer_id or ''
        r = self.current()
        if r:
            self._sync_canvas_mask_handle(r.params)
        if self._show_mask_overlay:
            self._schedule_render(10)

    def _on_canvas_mask_geom(self, new_geom: tuple, commit: bool):
        r = self.current()
        if not r or not self._selected_mask_id:
            return
        updated = tuple(
            replace(m, geom=new_geom) if m.id == self._selected_mask_id else m
            for m in r.params.masks
        )
        r.params = r.params.with_updates(masks=updated)
        self.mask_widget.set_masks(updated)
        if commit:
            self._push_undo_snapshot('拖拽渐变区域')
        self._schedule_render(25)

    def _toggle_wb_picker(self):
        self.canvas.set_wb_picker(self.wb_btn.isChecked())

    def _on_wb_sampled(self, u: float, v: float):
        self.wb_btn.setChecked(False)
        r = self.current()
        if not r:
            return
        entry = self.proxy_mgr.get(r.path)
        if entry is None:
            return
        warped = apply_geometry(entry.lin_f32, r.params, upright=r.upright_est)
        h, w = warped.shape[:2]
        cx, cy = int(np.clip(u * w, 0, w - 1)), int(np.clip(v * h, 0, h - 1))
        patch = warped[max(0, cy - 5):min(h, cy + 6), max(0, cx - 5):min(w, cx + 6)]
        t_val, ti_val = sample_wb_neutral(patch)
        m = (r.params.strength / 100.0) if r.params.auto_enabled else 0.0
        active_ar = recipe_for(r,entry,r.params)
        auto_t = float(active_ar.get('temp', 0.0)) * m
        auto_ti = float(active_ar.get('tint', 0.0)) * m
        new_temp = float(np.clip(t_val - auto_t, -100.0, 100.0))
        new_tint = float(np.clip(ti_val - auto_ti, -100.0, 100.0))
        r.params = r.params.with_updates(temp=new_temp, tint=new_tint, basic_enabled=True)
        r.history.push(r.params, '点白处自动校色')
        self._load_params_into_widgets(r)
        self._persist_photo(r)
        self.message.setText(f'已根据所点白色/灰色区域完成校色（色温 {new_temp:+.0f}）')
        self._schedule_render(5)

    def _schedule_render(self, delay_ms: int = 32):
        self.seq += 1
        self.timer.start(delay_ms)

    def refresh(self):
        self.timer.stop()
        self.dirty = False
        r = self.current()
        if not r or self.closing:
            return
        entry = self.proxy_mgr.get(r.path)
        if entry is None:
            return
        if self.rendering:
            self.dirty = True
            return
        self.rendering = True
        self.retouch.submit(
            self._paint_preview,
            self.seq, r, entry, r.params,
            self._show_mask_overlay, self._selected_mask_id, self.export_target_preset,
        )

    def _paint_preview(
        self,
        seq: int,
        r: Photo,
        entry: ProxyEntry,
        params: EditParams,
        show_overlay: bool,
        sel_mask_id: str,
        target_preset: str,
    ):
        try:
            after_u8, before_u8, upright_est = render_proxy_photo(
                entry, params, recipe=recipe_for(r,entry,params), show_mask_overlay=show_overlay,
                selected_mask_id=sel_mask_id, omit_user_crop=self.canvas.crop_mode,
            )
            active_ar = recipe_for(r,entry,params)
            active_tags = list(active_ar.get('tags', []))
            sc_name = str(active_ar.get('scene_name', ''))
            cfg = ExportConfig.from_preset(target_preset)
            est_mb = estimate_export_mb(after_u8, entry.full_wh, cfg)
            payload = (r, after_u8, before_u8, upright_est, est_mb, active_tags, sc_name)
        except Exception as e:
            payload = f'渲染异常：{type(e).__name__}: {e}'
        self.bus.rendered.emit(seq, payload)

    def _on_rendered(self, seq: int, payload):
        self.rendering = False
        if seq == self.seq and not self.closing:
            if isinstance(payload, str):
                self.message.setText(payload)
            else:
                r, after_u8, before_u8, upright_est, est_mb, active_tags, sc_name = payload
                r.upright_est = upright_est
                r.est_mb = est_mb
                if active_tags:
                    r.auto_tags = active_tags
                if r == self.current():
                    self.canvas.before = pix(before_u8)
                    self.canvas.set_after_image(after_u8)
                    if self.btn_compare.isChecked() and self._compare_ref_pm is not None:
                        ref_name = self._compare_ref_photo.path.name if self._compare_ref_photo else '基准图'
                        self.canvas.set_compare_state(True, self._compare_ref_pm, ref_name, r.path.name)
                    if self.canvas.crop_mode:
                        self.canvas.set_crop_state(True, r.params.crop_box, self._resolve_aspect_ratio_val(r.params))
                    self.hist.set_image(after_u8)
                    self.match.setText(f'AI 识别：{sc_name}' if r.params.preset_id == 'campus_auto' and sc_name else sc_name)
                    self._refresh_quality_feedback(r)
                    if self.face_strip.isVisible():
                        self._refresh_face_strip_for_current()
                    if self.canvas.zoom >= 1.28 or self.face_strip.isVisible():
                        self.full1to1_timer.start(160)
        if self.dirty:
            self.refresh()

    def _refresh_quality_feedback(self, r: Photo):
        tips = []
        if r.params.auto_enabled and r.params.strength > 5 and r.auto_tags:
            t0 = r.auto_tags[0].replace('场馆模式：', '').replace('AI 识别：', '')
            tips.append(t0)
        if r.upright_est and r.upright_est.status_msg and r.params.geo_enabled and r.params.upright_mode != 'off':
            tips.append(r.upright_est.status_msg)
        if r.est_mb > 0:
            tips.append(f'~{r.est_mb:.1f}MB')
        txt = ' · '.join(tips)
        self.quality_tip.setText(self.quality_tip.fontMetrics().elidedText(txt, Qt.ElideRight, 138))
        self.quality_tip.setToolTip('  ｜  '.join(tips))
        self.quality_tip.setVisible(bool(txt))

    # ==================== 预设、场馆一键切换、批量同步与废片初筛 ====================
    def _refresh_preset_combo(self, select_id: str | None = None):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        items = self.presets.list_all()
        target = select_id or self.presets.default_id
        sel_idx = 0
        for i, (pid, disp, desc, _) in enumerate(items):
            self.preset_combo.addItem(disp, pid)
            self.preset_combo.setItemData(i, desc, Qt.ToolTipRole)
            if pid == target:
                sel_idx = i
        self.preset_combo.addItem('＋ 从过审图包自学习新预设…', '__learn_folder__')
        self.preset_combo.setItemData(
            self.preset_combo.count() - 1,
            '选一个装有 5~150 张宣传部已过审成片的文件夹，3 秒自动提炼光影与白平衡生成专属新场馆预设',
            Qt.ToolTipRole,
        )
        self.preset_combo.setCurrentIndex(sel_idx)
        self.preset_combo.blockSignals(False)

    def _apply_preset_by_id(self, pid: str):
        r = self.current()
        if not r:
            self._sync_venue_buttons(pid)
            return
        preset_params = self.presets.get_params(pid)
        r.params = preset_params.with_updates(crop_box=r.params.crop_box, masks=r.params.masks)
        disp_name = next((t for k, t, _ in QUICK_VENUE_BUTTONS if k == pid), pid)
        for i in range(self.preset_combo.count()):
            if self.preset_combo.itemData(i) == pid:
                disp_name = self.preset_combo.itemText(i).replace('  ★ 默认', '')
                break
        r.history.push(r.params, f'切换场景：{disp_name}')
        self._load_params_into_widgets(r)
        self._persist_photo(r)
        self.message.setText(f'已切换为「{disp_name}」风格')
        self._schedule_render(10)

    def _on_preset_picked(self, idx: int):
        pid = str(self.preset_combo.itemData(idx) or 'campus_auto')
        if pid == '__learn_folder__':
            cur = self.current()
            self._refresh_preset_combo(cur.params.preset_id if cur else None)
            self.learn_preset_from_approved_folder()
            return
        self._apply_preset_by_id(pid)

    def learn_preset_from_approved_folder(self):
        folder = QFileDialog.getExistingDirectory(self, '选择包含过审终稿成片（JPG/PNG）的文件夹')
        if not folder:
            return
        default_name = Path(folder).name or '新场馆自学习风格'
        name, ok = QInputDialog.getText(
            self, '自学习新场馆预设',
            f'将分析「{Path(folder).name}」中的过审成片分布，请为新预设命名：',
            text=default_name,
        )
        if not ok or not name.strip():
            return
        try:
            summary = learn_preset_from_folder(Path(folder))
            new_pid = self.presets.save_new_preset(name.strip(), summary.params)
            self._refresh_preset_combo(new_pid)
            r = self.current()
            if r and not r.err:
                self._apply_preset_by_id(new_pid)
            self.message.setText(f'已从 {summary.sample_count} 张过审成片自学习并应用新预设「{name.strip()}」：{summary.description}')
        except Exception as e:
            QMessageBox.warning(self, '自学习预设提示', str(e))

    def apply_auto_baseline(self):
        self._apply_preset_by_id('campus_auto')

    def _set_current_as_default(self):
        r = self.current()
        if not r:
            return
        pid = str(self.preset_combo.currentData() or '')
        self.presets.set_as_default(r.params, pid)
        self._refresh_preset_combo(self.presets.default_id)
        self.message.setText('已设为默认：以后新导入的照片会自动套用当前风格')

    def _save_custom_preset(self):
        r = self.current()
        if not r:
            return
        name, ok = QInputDialog.getText(self, '保存我的预设', '给这套调色起个好记的名字（如：校内剧场晚会 / 操场军训）：')
        if ok and name.strip():
            pid = self.presets.save_new_preset(name.strip(), r.params)
            r.params = r.params.with_updates(preset_id=pid, base_preset_id=r.params.venue_hint)
            self._refresh_preset_combo(pid)
            self._sync_venue_buttons(r.params.venue_hint)
            self._persist_photo(r)
            self.message.setText(f'已保存自定义预设：{name.strip()}')

    def reset(self):
        r = self.current()
        if not r:
            return
        r.scene = 0
        r.params = EditParams()
        r.history.push(r.params, '恢复默认风格')
        self._load_params_into_widgets(r)
        self._persist_photo(r)
        self.message.setText('已恢复为初始自动修图状态')
        self._schedule_render(10)

    def open_sync_dialog(self):
        cur = self.current()
        if not cur or len(self.photos) <= 1:
            return
        active_targets = [r for r in self.photos if r is not cur and not r.err and r.flag != -1]
        flagged_targets = [r for r in active_targets if (r.flag == 1 or r.rating > 0)]
        dlg = SyncModulesDialog(self, len(active_targets), len(flagged_targets))
        if not dlg.exec():
            return
        groups, scope = dlg.selected_result()
        if not groups:
            return
        targets = flagged_targets if scope == 'flagged' else active_targets
        for r in targets:
            r.params = r.params.copy_groups_from(cur.params, groups)
            r.history.push(r.params, '同步整场风格')
            self.store.update_photo_state(r.path, r.params, r.flag, r.rating)
        self.store.save()
        self.regrade()
        self.message.setText(f'已把当前调好的效果同步给同场其余 {len(targets)} 张照片')

    def set_cull_flag(self, flag: int):
        r = self.current()
        if not r:
            return
        r.flag = 0 if (flag != 0 and r.flag == flag) else flag
        r.item.setIcon(make_thumb_icon(r.thumb_im, r.flag, r.rating))
        self._update_meta_labels(r)
        self._persist_photo(r)
        self.status()
        tag_name = {1: '已标记【留下】', -1: '已标记【筛掉】（导出时自动跳过）', 0: '已恢复正常待导出'}[r.flag]
        self.message.setText(f'{r.path.name}：{tag_name}')

    def set_star_rating(self, stars: int):
        r = self.current()
        if not r:
            return
        r.rating = 0 if (stars > 0 and r.rating == stars) else int(np.clip(stars, 0, 5))
        r.item.setIcon(make_thumb_icon(r.thumb_im, r.flag, r.rating))
        self._update_meta_labels(r)
        self._persist_photo(r)
        self.message.setText(f'{r.path.name}：{"★" * r.rating if r.rating else "已取消星标"}')

    def status(self):
        n = len(self.photos)
        in_editor = (n > 0 and self.stack.currentIndex() == 1)
        self.btn_back_home.setVisible(in_editor)
        self.btn_undo.setVisible(in_editor)
        self.btn_redo.setVisible(in_editor)
        self.btn_reset_top.setVisible(in_editor)
        self.btn_match_look.setVisible(in_editor)
        self.btn_sync_top.setVisible(in_editor)

        pos = self.list.currentRow()
        waiting_s1 = sum(r.thumb_im is None and not r.err for r in self.photos)
        failed = sum(bool(r.err) for r in self.photos)
        rejected = sum(r.flag == -1 for r in self.photos)
        exportable = sum(not r.err and r.flag != -1 for r in self.photos)

        self.count.setText(f'第 {pos + 1} / {n} 张' if n else '0 / 0')
        self.prev.setEnabled(any(not r.item.isHidden() for r in self.photos[:max(0,pos)]))
        self.next.setEnabled(any(not r.item.isHidden() for r in self.photos[pos+1:]))
        for ctl in (self.people,self.consistency,self.print_contrast,self.style_choice,self.train_button):
            ctl.setEnabled(not self.active)

        cull_info = f'待导出 {exportable} 张' + (f'（已筛掉 {rejected} 张）' if rejected else '')
        if not waiting_s1 and self._event_pending:
            self.state.setText(f'分析中 {sum(r.stage2_ready or bool(r.err) for r in self.photos)} / {n}')
        elif waiting_s1:
            self.state.setText(f'正在快速读取 {n - waiting_s1} / {n}' + (f' · 损坏 {failed}' if failed else ''))
        else:
            self.state.setText(cull_info + (f' · 无法读取 {failed} 张' if failed else ''))

        self.save.setText(f'导出成片（{exportable} 张）' if n else '导出成片')
        any_ready = any((r.thumb_im is not None or r.stage2_ready) and not r.err for r in self.photos)
        self.save.setEnabled(exportable > 0 and any_ready and not self.active)

        for b in [self.clear, self.remove, self.btn_reset_top]:
            b.setEnabled(not self.active and n > 0)
        self.btn_sync_top.setEnabled(not self.active and n > 1)
        self.btn_back_home.setEnabled(not self.active)
        self._show_review()

        if not self.active and not (self.current() and self.current().err):
            if waiting_s1:
                self.message.setText('正在极速读取照片预览…')
            elif n:
                self.message.setText('小贴士：按住空格键可随时对比原图  ·  方向键 ← → 切换照片  ·  原始照片绝不会被改动')
            else:
                self.message.setText('把照片或文件夹直接拖进窗口即可开始')

    def discard(self):
        if self.active or not self.current():
            return
        i = self.list.currentRow()
        r = self.photos.pop(i)
        self.paths.discard(r.path.resolve())
        self.proxy_mgr.remove(r.path)
        self.list.blockSignals(True)
        self.list.takeItem(i)
        self.list.setCurrentRow(min(i, len(self.photos) - 1))
        self.list.blockSignals(False)
        if self.photos:
            self._event_pending = any(not r.stage2_ready and not r.err for r in self.photos)
            self.regrade()
            self.select(self.list.currentRow())
        else:
            self.stack.setCurrentIndex(0)
        self.status()

    def clear_list(self):
        self.go_home()

    # ==================== 多线程 ~5MB 智能批量导出与失败重试 ====================
    def export(self):
        if not self.save.isEnabled():
            return
        dlg = Export(self, self.photos, saved_prefs=self.store.export_prefs)
        accepted = dlg.exec()
        dlg.analysis_timer.stop()
        dlg.deleteLater()
        if not accepted:
            return
        cfg = dlg.export_config
        self.export_target_preset = cfg.target_preset
        self.store.export_prefs = {
            'mode': cfg.mode,
            'target_preset': cfg.target_preset,
            'max_long_edge': cfg.max_long_edge,
            'output_sharpen': cfg.output_sharpen,
            'keep_exif': cfg.keep_exif,
            'strip_gps': cfg.strip_gps,
            'rename_preset': cfg.rename_preset,
            'rename_template': cfg.rename_template,
            'rename_prefix': cfg.rename_prefix,
            'start_sequence': cfg.start_sequence,
            'ext_case': cfg.ext_case,
            'watermark_mode': cfg.watermark_mode,
            'watermark_scale': cfg.watermark_scale,
            'watermark_opacity': cfg.watermark_opacity,
            'watermark_anchor': cfg.watermark_anchor,
            'watermark_inset_h': cfg.watermark_inset_h,
            'watermark_inset_v': cfg.watermark_inset_v,
            'watermark_custom_path': cfg.watermark_custom_path,
            'watermark_enabled': cfg.watermark_enabled,
            'watermark_text': cfg.watermark_text,
        }
        self.store.save()
        self.start_export(dlg.chosen, dlg.output_folder, cfg)

    def start_export(self, chosen: list[Photo], out: Path, cfg: ExportConfig):
        self.active = True
        self.status()
        self.stop.clear()
        self.bar.setRange(0, max(1, len(chosen)))
        self.bar.setValue(0)
        self.bar.show()
        self.cancel.show()
        self.message.setText(f'正在批量导出（共 {len(chosen)} 张）…')

        jobs = [
            self._make_job(i,r) for i,r in enumerate(chosen)
        ]
        self.export_runner.submit(self._run_batch_worker, jobs, out, cfg, None)

    def _make_job(self,i,r):
        # 冻结当前方案。手动场馆且缓存已淘汰时，由导出线程重建对应场馆基线。
        recipe = None
        if r.decision:
            if normalize_venue_hint(r.params.venue_hint) in ('auto',r.baseline['venue']):
                recipe = r.decision.recipe
            else:
                entry = self.proxy_mgr.get(r.path)
                if entry:
                    recipe = recipe_for(r,entry,r.params)
        return BatchJob(i,r.path,r.params,r.meta,r.flag,replace(r),recipe)

    def _export_xmp(self, job: BatchJob) -> bytes:
        # 命中和未命中都走与高清预览完全相同的处理流程。
        # 缓存未命中时只临时解码，不挤掉正在编辑的照片。失败由导出队列报告。
        gains = nikon.nikon_gains(job.path)
        if job.recipe is not None:
            return build_rich_xmp(job.params,auto_recipe=job.recipe,meta=job.meta,
                                  full_wh=getattr(job.extra,"full_wh",None),camera_gains=gains)
        if not job.params.auto_enabled and not job.params.has_geometry() and job.meta is not None:
            return build_rich_xmp(job.params, meta=job.meta, camera_gains=gains)
        entry = self.proxy_mgr.build_stage2_proxy(job.path, cache_result=False)
        recipe = recipe_for(job.extra,entry,job.params) if job.params.auto_enabled else None
        return build_rich_xmp(job.params, auto_recipe=recipe, meta=entry.meta, full_wh=entry.full_wh, camera_gains=gains)

    def _run_batch_worker(self, jobs: list[BatchJob], out: Path, cfg: ExportConfig, prev_report: ExportReport | None):
        def _render_cb(jb: BatchJob):
            if jb.recipe is None and jb.params.auto_enabled and jb.extra and jb.extra.decision:
                entry = self.proxy_mgr.build_stage2_proxy(jb.path,cache_result=False)
                jb.recipe = recipe_for(jb.extra,entry,jb.params)
                del entry
            holder = []
            rgb_u8, source, meta = render_full_photo_for_export(jb, self.ref, diag_out=holder)
            return rgb_u8, source, meta

        def _prog_cb(done_n: int, total_n: int, fname: str, eta_sec: float):
            eta_txt = f'  ·  约剩 {eta_sec:.0f} 秒' if eta_sec >= 0.8 else ''
            self.bus.progress.emit(done_n, total_n, f'正在导出 {done_n} / {total_n}   {fname}{eta_txt}')

        if prev_report is None:
            report = run_batch_export(
                jobs=jobs,
                render_full_fn=_render_cb,
                sidecar_xmp_fn=self._export_xmp,
                out_dir=out,
                config=cfg,
                srgb_icc=SRGB_PROFILE_BYTES,
                progress_cb=_prog_cb,
                cancel_event=self.stop,
                skip_rejected=False,
            )
        else:
            report = retry_failed_items(
                report=prev_report,
                jobs=jobs,
                render_full_fn=_render_cb,
                sidecar_xmp_fn=self._export_xmp,
                out_dir=out,
                config=cfg,
                srgb_icc=SRGB_PROFILE_BYTES,
                progress_cb=_prog_cb,
                cancel_event=self.stop,
            )
        self.bus.export_done.emit(report, jobs, cfg)

    def _on_export_progress(self, done_n: int, total_n: int, text: str):
        self.bar.setRange(0, max(1, total_n))
        self.bar.setValue(done_n)
        self.message.setText(text)

    def _on_export_done(self, report: ExportReport, jobs: list[BatchJob], cfg: ExportConfig):
        self.active = False
        self.status()
        self.bar.hide()
        self.cancel.hide()

        head = f'导出完成：成功 {report.ok_count} 张 · 平均体积 {report.avg_mb:.2f} MB（用时 {report.elapsed_sec:.1f} 秒）'
        self.message.setText(head)

        msg = QMessageBox(self)
        msg.setWindowTitle('导出完成')
        msg.setText(report.summary_text())
        if report.failed_count > 0:
            errs = [f'{it.path.name}: {it.error}' for it in report.items if not it.ok]
            msg.setDetailedText('\n'.join(errs))
            retry_btn = msg.addButton(f'重试失败照片（{report.failed_count} 张）', QMessageBox.ActionRole)
        else:
            retry_btn = None
        show_btn = msg.addButton('打开保存文件夹', QMessageBox.ActionRole)
        msg.addButton('完成', QMessageBox.AcceptRole)
        msg.exec()

        clicked = msg.clickedButton()
        if retry_btn is not None and clicked == retry_btn:
            self.active = True
            self.status()
            self.stop.clear()
            self.bar.setRange(0, max(1, report.failed_count))
            self.bar.setValue(0)
            self.bar.show()
            self.cancel.show()
            self.export_runner.submit(self._run_batch_worker, jobs, report.out_dir, cfg, report)
        elif clicked == show_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(report.out_dir)))

    def closeEvent(self, e):
        if self.active:
            self.message.setText('请等待当前批量导出完成，或点击“停止导出”。')
            e.ignore()
            return
        self.closing = True
        if self.learning:
            self.learning[1].set()
        self.timer.stop()
        self.full1to1_timer.stop()
        self.store.save()
        for p in (self.quick_pool, self.proxy_pool, self.retouch, self.full1to1_pool, self.export_runner, self.cull_runner):
            p.shutdown(wait=False, cancel_futures=True)
        e.accept()


def makeapp():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle('Fusion')
    if os.getenv('QT_QPA_PLATFORM') == 'offscreen':
        from PySide6.QtGui import QFontDatabase
        for f in ('msyh.ttc', 'msyhbd.ttc', 'segoeui.ttf', 'seguisym.ttf', 'consola.ttf'):
            fp = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts' / f
            if fp.is_file():
                QFontDatabase.addApplicationFont(str(fp))
    pal = app.palette()
    for role, c in [
        ('Window', '#1d1f23'), ('WindowText', '#eeeeee'), ('Text', '#eeeef0'),
        ('Base', '#1d1f23'), ('Button', '#2d3036'), ('ButtonText', '#eeeeee'), ('Highlight', '#624737'),
    ]:
        pal.setColor(getattr(QPalette, role), QColor(c))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)
    return app


if __name__ == '__main__':
    app = makeapp()
    win = Window()
    area = app.primaryScreen().availableGeometry()
    win.resize(min(1440, area.width() - 28), min(900, area.height() - 52))
    win.show()
    if sys.argv[1:] == ['--check']:
        base = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent.parent
        dst = base / 'work' / 'packtest'
        dst.mkdir(parents=True, exist_ok=True)
        try:
            assert win.data, '未找到项目样片目录 data/photos'
            win.demo()
            win.view(2)
            until = time.monotonic() + 85
            while time.monotonic() < until and (win.canvas.after is None or not all(r.stage2_ready for r in win.photos)):
                app.processEvents()
                time.sleep(0.025)
            assert len(win.photos) == 4 and all(r.stage2_ready and not r.err for r in win.photos)
            app.processEvents()
            win.grab().save(str(dst / 'app.png'))

            jobs = [
                win._make_job(i,r) for i,r in enumerate(win.photos[:2])
            ]
            rep_jpg = run_batch_export(
                jobs=jobs,
                render_full_fn=lambda jb: render_full_photo_for_export(jb, win.ref),
                sidecar_xmp_fn=win._export_xmp,
                out_dir=dst,
                config=ExportConfig.from_preset('5mb', mode='jpg'),
                srgb_icc=SRGB_PROFILE_BYTES,
            )
            assert rep_jpg.ok_count == 2 and rep_jpg.over_limit_count == 0
            rep_raw = run_batch_export(
                jobs=jobs,
                render_full_fn=None,
                sidecar_xmp_fn=win._export_xmp,
                out_dir=dst,
                config=ExportConfig(mode='sidecar'),
                srgb_icc=SRGB_PROFILE_BYTES,
            )
            assert rep_raw.ok_count == 2
            info = []
            for it in rep_jpg.items:
                assert it.output_path and 0 < it.output_path.stat().st_size < 5_000_000
                info.append([it.output_path.name, it.source, it.output_path.stat().st_size])
            for it, orig in zip(rep_raw.items, win.photos[:2]):
                assert it.output_path and it.output_path.with_suffix('.NEF').read_bytes() == orig.path.read_bytes()
                info.append([it.output_path.name, it.source, it.output_path.stat().st_size])
            (dst / 'ok.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf8')
            win.close()
            sys.exit(0)
        except Exception:
            (dst / 'error.log').write_text(traceback.format_exc(), encoding='utf8')
            win.close()
            sys.exit(1)
    if len(sys.argv) > 1:
        win.add(sys.argv[1:])
    sys.exit(app.exec())
