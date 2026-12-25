"""非破坏性编辑参数与初筛标记（保留 / 剔除 / 星标）本地轻量 JSON 存储。
所有数据仅写入项目 work/ 或程序本地配置目录，绝不修改、污染用户原始 .NEF 照片所在文件夹。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from edit_state import EditParams

PROJECT = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent.parent


class ProjectStore:
    def __init__(self, path: Path | None = None):
        if path is not None:
            self.path = Path(path)
        elif getattr(sys, 'frozen', False):
            self.path = Path(sys.executable).resolve().parent / 'session_edits.json'
        else:
            self.path = PROJECT / 'work' / 'session_edits.json'
        self._records: dict[str, dict] = {}
        self.export_prefs: dict = {}
        self.event_prefs: dict = {}
        self.load()

    @staticmethod
    def _norm_key(photo_path: Path) -> str:
        try:
            return str(Path(photo_path).resolve()).lower()
        except OSError:
            return str(photo_path).lower()

    def load(self):
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding='utf8'))
            self._records = dict(data.get('photos', {}))
            self.export_prefs = dict(data.get('export_prefs', {}))
            self.event_prefs = dict(data.get('event_prefs', {}))
        except Exception:
            self._records = {}
            self.export_prefs = {}

    def save(self):
        # 只保留最近 2000 条照片记录，保持 JSON 极致轻量
        if len(self._records) > 2000:
            keys = list(self._records.keys())[-2000:]
            self._records = {k: self._records[k] for k in keys}
        payload = {
            'version': 2,
            'export_prefs': self.export_prefs,
            'event_prefs': self.event_prefs,
            'photos': self._records,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')
        except OSError:
            pass

    def get_photo_state(self, photo_path: Path) -> tuple[EditParams | None, int, int]:
        rec = self._records.get(self._norm_key(photo_path))
        if not rec:
            return None, 0, 0
        params = EditParams.from_dict(rec['params']) if rec.get('params') else None
        flag = int(rec.get('flag', 0))
        rating = int(rec.get('rating', 0))
        return params, flag, rating

    def update_photo_state(self, photo_path: Path, params: EditParams, flag: int = 0, rating: int = 0):
        self._records[self._norm_key(photo_path)] = {
            'name': Path(photo_path).name,
            'flag': int(flag),
            'rating': int(rating),
            'params': params.to_dict(),
        }
