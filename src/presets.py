"""高校融媒体预设管理器：主打「校内剧场」、「报告厅」、「体育馆」三大核心室内场馆实拍标定预设 + 校园通用自动与户外补充预设。"""
from __future__ import annotations
import json, sys
from pathlib import Path
from edit_state import CURVE_PRESETS, EditParams

PROJECT = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent.parent


def _preset_store_path() -> Path:
    # 优先使用便携目录旁 user_presets.json 或项目 work/，确保绝不写入 C 盘
    exe_cfg = Path(sys.executable).resolve().parent / 'user_presets.json' if getattr(sys, 'frozen', False) else None
    if exe_cfg is not None:
        return exe_cfg
    return PROJECT / 'work' / 'user_presets.json'


PRESET_ALIASES: dict[str, str] = {
    'lecture_hall': 'indoor_meeting',
    'gymnasium': 'stage_evening',
}


BUILTIN_PRESETS: list[tuple[str, str, str, EditParams]] = [
    (
        'campus_auto',
        '校园通用自动',
        '自动分辨校内剧场、报告厅、体育馆与户外校园光影指纹，一键匹配对应场馆基线',
        EditParams(
            preset_id='campus_auto',
            auto_enabled=True,
            strength=100.0,
        ),
    ),
    (
        'youth_theater',
        '校内剧场',
        '校内剧场专调（基于 131 张演出终审成片 + 内场大会标定）：~4175K 清爽去黄净肤、红绒暗席与黑礼服稳黑、主屏与两侧蓝屏护字、柔和零清晰度与高感净噪',
        EditParams(
            preset_id='youth_theater',
            auto_enabled=True,
            strength=90.0,
            temp=-8.0,
            tint=2.0,
            exposure=0.04,
            contrast=2.0,
            highlights=-6.0,
            shadows=3.0,
            whites=4.0,
            blacks=-4.0,
            clarity=0.0,
            dehaze=0.0,
            vibrance=4.0,
            saturation=-2.0,
            luma_nr=18.0,
            color_nr=28.0,
            # 红 橙 黄 绿 浅蓝 蓝 紫 洋红
            hsl_hue=(0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            hsl_sat=(-3.0, -6.0, -6.0, -4.0, 0.0, -4.0, -3.0, -4.0),
            hsl_lum=(0.0, 5.0, 0.0, -2.0, 0.0, 3.0, 0.0, 0.0),
            curve_preset='linear',
            curve_rgb=CURVE_PRESETS['linear']['rgb'],
        ),
    ),
    (
        'indoor_meeting',
        '报告厅',
        '大型报告厅 / 学院学术报告厅专调（基于学术论坛与院系会议终审图包标定）：~5025K 清透去两侧木墙黄气、白椅套净白、红底大屏护字、深色西装提亮稳黑，默认开启自动透视拉正',
        EditParams(
            preset_id='indoor_meeting',
            auto_enabled=True,
            strength=90.0,
            temp=-5.0,
            tint=1.0,
            exposure=0.12,
            contrast=3.0,
            highlights=-8.0,
            shadows=7.0,
            whites=5.0,
            blacks=-5.0,
            clarity=2.0,
            vibrance=3.0,
            hsl_hue=(0.0, 1.5, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0),
            hsl_sat=(-2.0, -7.0, -10.0, 0.0, 0.0, 2.0, 0.0, 0.0),
            hsl_lum=(0.0, 6.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            curve_preset='linear',
            curve_rgb=CURVE_PRESETS['linear']['rgb'],
            upright_mode='auto',
        ),
    ),
    (
        'stage_evening',
        '体育馆',
        '室内体育馆专调（基于大型迎新晚会 + 羽毛球室内赛终审图包标定）：~5550K 回暖抗冷 + 显著洋红去顶灯与绿塑胶场青绿气、强压高空射灯高光、大幅提亮看台阴影并深压黑钢网架黑场',
        EditParams(
            preset_id='stage_evening',
            auto_enabled=True,
            strength=90.0,
            temp=4.0,
            tint=7.0,
            exposure=0.0,
            contrast=4.0,
            highlights=-18.0,
            shadows=10.0,
            whites=2.0,
            blacks=-8.0,
            clarity=4.0,
            vibrance=4.0,
            saturation=-2.0,
            luma_nr=24.0,
            color_nr=28.0,
            # 强收橙/黄过饱和防补暖后肤色与金黄光束溢色，微收球场绿与蓝看台杂色
            hsl_hue=(0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            hsl_sat=(-3.0, -10.0, -8.0, -5.0, 0.0, -3.0, -3.0, -4.0),
            hsl_lum=(0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            curve_preset='linear',
            curve_rgb=CURVE_PRESETS['linear']['rgb'],
        ),
    ),
    (
        'outdoor_sunny',
        '户外晴天 / 迎新军训',
        '室外阳光操场与迎新摊位：压住强光天空与白色帐篷、提亮帽檐阴影、控制草坪不荧光并增强蓝天通透感',
        EditParams(
            preset_id='outdoor_sunny',
            auto_enabled=True,
            strength=85.0,
            highlights=-10.0,
            shadows=8.0,
            whites=3.0,
            blacks=-4.0,
            clarity=5.0,
            vibrance=5.0,
            hsl_hue=(0.0, 0.0, 3.0, 6.0, 0.0, -2.0, 0.0, 0.0),
            hsl_sat=(0.0, -4.0, -8.0, -12.0, 6.0, 8.0, 0.0, 0.0),
            hsl_lum=(0.0, 5.0, 0.0, -3.0, -6.0, -10.0, 0.0, 0.0),
            curve_preset='soft_contrast',
            curve_rgb=CURVE_PRESETS['soft_contrast']['rgb'],
        ),
    ),
    (
        'arch_night',
        '建筑风光 / 校园夜景',
        '默认开启 Upright 自动透视拉正，增强建筑线条立体感、去朦胧与通透夜景反差',
        EditParams(
            preset_id='arch_night',
            auto_enabled=True,
            strength=85.0,
            highlights=-14.0,
            shadows=8.0,
            whites=6.0,
            blacks=-6.0,
            clarity=12.0,
            dehaze=8.0,
            vibrance=8.0,
            curve_preset='soft_contrast',
            curve_rgb=CURVE_PRESETS['soft_contrast']['rgb'],
            upright_mode='auto',
        ),
    ),
]


class PresetManager:
    def __init__(self, store_path: Path | None = None):
        self.store_path = Path(store_path) if store_path else _preset_store_path()
        self._builtin = {pid: (name, desc, params) for pid, name, desc, params in BUILTIN_PRESETS}
        self._user: dict[str, tuple[str, EditParams]] = {}
        self._default_id: str = 'campus_auto'
        self._custom_default_params: EditParams | None = None
        self.load()

    def load(self):
        if not self.store_path.is_file():
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding='utf8'))
            did = str(raw.get('default_id', 'campus_auto'))
            self._default_id = PRESET_ALIASES.get(did, did)
            if raw.get('custom_default'):
                self._custom_default_params = EditParams.from_dict(raw['custom_default'])
            self._user.clear()
            for item in raw.get('user_presets', []):
                pid = str(item['id'])
                self._user[pid] = (str(item['name']), EditParams.from_dict(item['params']))
        except Exception:
            pass

    def save(self):
        data = {
            'default_id': self._default_id,
            'custom_default': self._custom_default_params.to_dict() if self._custom_default_params else None,
            'user_presets': [
                {'id': pid, 'name': name, 'params': params.to_dict()}
                for pid, (name, params) in self._user.items()
            ],
        }
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            self.store_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
        except OSError:
            pass

    def list_all(self) -> list[tuple[str, str, str, bool]]:
        """返回 [(preset_id, display_name, tooltip, is_user), ...]"""
        out = []
        for pid, name, desc, _ in BUILTIN_PRESETS:
            tag = '  ★ 默认' if (self._default_id == pid and self._custom_default_params is None) else ''
            out.append((pid, name + tag, desc, False))
        if self._custom_default_params is not None and self._default_id == '__my_default__':
            out.append(('__my_default__', '我的默认预设  ★', '用户自定义默认导入起点参数', True))
        for pid, (name, _) in self._user.items():
            tag = '  ★ 默认' if self._default_id == pid else ''
            out.append((pid, f'{name}{tag}', '用户自定义保存预设', True))
        return out

    def get_params(self, preset_id: str) -> EditParams:
        pid = PRESET_ALIASES.get(preset_id, preset_id)
        if pid == '__my_default__' and self._custom_default_params is not None:
            return self._custom_default_params
        if pid in self._builtin:
            return self._builtin[pid][2]
        if pid in self._user:
            return self._user[pid][1]
        return self._builtin['campus_auto'][2]

    def get_default_params(self) -> EditParams:
        if self._custom_default_params is not None and self._default_id == '__my_default__':
            return self._custom_default_params
        return self.get_params(self._default_id)

    @property
    def default_id(self) -> str:
        return self._default_id

    def set_as_default(self, params: EditParams, preset_id: str | None = None):
        """将当前调色参数或指定预设设为新导入照片的默认起点。"""
        pid = PRESET_ALIASES.get(preset_id or '', preset_id or '')
        if pid and (pid in self._builtin or pid in self._user):
            exact = self.get_params(pid)
            if params == exact:
                self._default_id = pid
                self._custom_default_params = None
                self.save()
                return
        self._default_id = '__my_default__'
        clean = params.with_updates(preset_id='__my_default__', base_preset_id=params.venue_hint, crop_box=(0.0, 0.0, 1.0, 1.0), masks=())
        self._custom_default_params = clean
        self.save()

    def save_new_preset(self, name: str, params: EditParams) -> str:
        clean_name = name.strip() or '自定义预设'
        idx = 1
        while f'user_{idx}' in self._user:
            idx += 1
        pid = f'user_{idx}'
        saved = params.with_updates(preset_id=pid, base_preset_id=params.venue_hint, crop_box=(0.0, 0.0, 1.0, 1.0))
        self._user[pid] = (clean_name, saved)
        self.save()
        return pid

    def delete_user_preset(self, preset_id: str) -> bool:
        if preset_id in self._user:
            del self._user[preset_id]
            if self._default_id == preset_id:
                self._default_id = 'campus_auto'
            self.save()
            return True
        if preset_id == '__my_default__':
            self._custom_default_params = None
            self._default_id = 'campus_auto'
            self.save()
            return True
        return False
