"""工作台的活动调色与交稿复核。所有 Qt 控件都只在主线程更新。"""
from pathlib import Path
import threading
from zipfile import BadZipFile

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QCheckBox, QFileDialog, QMessageBox, QProgressDialog
from widgets import label, button, box
from auto_campus import normalize_venue_hint
from event_grade import plan, harmonize, LEVELS, COLORS
from pair_bank import PairBank, USER, learn


def matches(photo, idx):
    if not idx:
        return True
    if photo.err or not photo.decision:
        return False
    if idx==4:
        return photo.source=='内嵌 JPEG'
    if idx==5:
        return photo.decision.group>0
    return photo.level==idx-1


def adjusted(base, photo):
    """手动选场馆时保留对应场馆基线，叠加本片的自动修正。"""
    if not getattr(photo,'decision',None):
        return base
    if base is photo.baseline:
        return photo.decision.recipe
    result = dict(base)
    result['print_contrast'] = photo.decision.recipe.get('print_contrast', False)
    for k in ('exposure','shadows','whites','highlights','temp','tint','vibrance','contrast','blacks','clarity','saturation'):
        result[k] += photo.decision.recipe[k]-photo.baseline[k]
    if base['venue'] != photo.baseline['venue']:
        return result
    for k in ('hsl_hue','hsl_sat'):
        result[k] = tuple(x+y-z for x,y,z in zip(base[k],photo.decision.recipe[k],photo.baseline[k]))
    return result


def recipe_for(photo,entry,params):
    return adjusted(entry.recipe_for(params.venue_hint),photo)


class EventTools:
    def build_event_row(self,layout):
        self.school_bank = PairBank.load()
        self.personal_bank = None
        if USER.is_file():
            try:
                self.personal_bank = PairBank.load(USER)
            except (OSError,ValueError,KeyError,TypeError,EOFError,BadZipFile):
                pass
        self.learning = None
        self.bus.learned.connect(self._finish_pairs)
        self.bus.learn_progress.connect(self._learn_progress)
        row = box(gap=10)
        layout.addLayout(row)
        self.people = QCheckBox('人物优先')
        self.consistency = QCheckBox('同场统一')
        self.people.setToolTip('根据可靠人脸的亮度微调曝光与阴影，同时保护大屏等亮区')
        self.consistency.setToolTip('同目录、近时间且光线构图相似时统一自动曝光与白平衡。转场自动拆组。')
        self.print_contrast = QCheckBox('通透')
        self.print_contrast.setToolTip('对校园或个人风格的 NEF 自动调整中调和局部反差。仅影响预览和 JPG，关闭可与 v0.5.1 对照。')
        for name,control in [('people',self.people),('consistency',self.consistency),
                             ('print_contrast',self.print_contrast)]:
            control.setChecked(bool(self.store.event_prefs.get(name,True)))
            control.toggled.connect(self.regrade)
            row.addWidget(control)
        self.style_choice = QComboBox()
        self.style_choice.addItem(f'校园风格 · {len(self.school_bank.x)} 对')
        self.style_choice.addItem('仅场馆基线')
        if self.personal_bank:
            self.style_choice.addItem(f'我的风格 · {len(self.personal_bank.x)} 对')
            self.style_choice.setCurrentIndex(2)
        idx=self.store.event_prefs.get('style')
        if isinstance(idx,int) and 0<=idx<self.style_choice.count():
            self.style_choice.setCurrentIndex(idx)
        self.style_choice.currentIndexChanged.connect(self.regrade)
        row.addWidget(self.style_choice)
        self.train_button = button('学习配对', self._learn_pairs, 'flat')
        self.train_button.setToolTip('选择分组文件夹。每组放同编号的一张 NEF 和一张无水印成片，至少 4 对')
        row.addWidget(self.train_button)
        row.addStretch()
        self.decision_label = label('', 'font-size:12px')
        self.decision_label.setMinimumWidth(70)
        row.addWidget(self.decision_label)
        self.override = QComboBox()
        self.override.addItems(['自动建议',*LEVELS])
        self.override.setToolTip('人工复核当前照片，仅更改本轮分级，不改动原片、星标或筛片结果')
        self.override.activated.connect(self._review)
        row.addWidget(self.override)
        self.scope = QComboBox()
        self.scope.addItems(['全部照片',*LEVELS,'内嵌 JPEG','已统一'])
        self.scope.setToolTip('筛选下方胶片。导出窗口可继续选择相应级别。')
        self.scope.setMinimumWidth(138)
        self.scope.currentIndexChanged.connect(self._filter)
        self.scope.setEnabled(False)
        row.addWidget(self.scope)

    def _individual(self,r):
        bank = (self.school_bank,None,self.personal_bank)[self.style_choice.currentIndex()]
        return plan(r.baseline,r.reading,bank,self.people.isChecked(),
                    print_contrast=self.print_contrast.isChecked())

    def regrade(self,*_):
        self.store.event_prefs=dict(people=self.people.isChecked(),consistency=self.consistency.isChecked(),
                                    print_contrast=self.print_contrast.isChecked(),style=self.style_choice.currentIndex())
        rows = [r for r in self.photos if r.reading and not r.err]
        if not rows:
            self._filter()
            return
        decisions = [self._individual(r) for r in rows]
        if self.consistency.isChecked():
            # 明确选择不同场馆的照片不能互相影响。
            valid = [i for i,r in enumerate(rows) if r.params.auto_enabled and r.params.basic_enabled
                     and r.flag!=-1 and normalize_venue_hint(r.params.venue_hint) in ('auto',r.baseline['venue'])]
            unified = harmonize([(rows[i].reading,decisions[i]) for i in valid])
            for i,choice in zip(valid,unified):
                decisions[i]=choice
        for r,choice in zip(rows,decisions):
            r.decision=choice
            self._decorate(r)
        self._filter()
        self._last_full_u8 = None
        self.canvas.full_after = None
        self._schedule_render(10)

    def _decorate(self,r):
        r.item.setForeground(QColor(COLORS[r.level]))
        info = self._details(r)
        tip = r.diag.format_tooltip(r.full_diag) if r.diag else ''
        r.item.setToolTip(f'{r.path.name}\n{info}\n{r.cull_reason}\n{tip}'.strip())

    @staticmethod
    def _details(r):
        d = r.decision
        parts = [('人工 · ' if r.review>=0 else '')+LEVELS[r.level]]
        if d.group:
            parts.append(f'第 {d.group} 组 · 同场 {d.count} 张')
        if r.reading.faces:
            parts.append(f'检测到 {r.reading.faces} 张主要人脸')
        parts.extend(d.reasons)
        parts.extend(d.recipe['tags'])
        return ' ｜ '.join(parts)

    def _show_review(self):
        r = self.current()
        ok = bool(r and r.decision and not r.err)
        self.override.setEnabled(ok and not self.active)
        self.override.setCurrentIndex(r.review+1 if ok else 0)
        if not ok:
            self.decision_label.clear()
            self.decision_label.setToolTip('')
            return
        extra = f' · {r.decision.count} 张同组' if r.decision.group else ''
        if r.decision.reasons and r.review<0:
            extra = ' · '+r.decision.reasons[0]
        self.decision_label.setStyleSheet('font-size:12px;color:'+COLORS[r.level])
        self.decision_label.setText(self.decision_label.fontMetrics().elidedText(LEVELS[r.level]+extra,Qt.ElideRight,200))
        self.decision_label.setToolTip(self._details(r))

    def _review(self,index):
        r = self.current()
        if r and r.decision:
            r.review=index-1
            self._decorate(r)
            self._filter()

    def _filter(self,*_):
        self.scope.setEnabled(bool(self.photos) and not self._event_pending)
        idx=self.scope.currentIndex()
        for i,name in enumerate(('全部照片',*LEVELS,'内嵌 JPEG','已统一')):
            count=sum(matches(r,i) for r in self.photos)
            self.scope.setItemText(i,f'{name}  {count}')
            self.scope.model().item(i).setEnabled(not i or count>0)
            if i==idx and not count:
                idx=0
        if self.scope.currentIndex()!=idx:
            self.scope.setCurrentIndex(idx)
            return
        self.list.blockSignals(True)
        for r in self.photos:
            r.item.setHidden(not matches(r,idx))
        self.list.blockSignals(False)
        if self.photos and (not self.current() or self.current().item.isHidden()):
            self.list.setCurrentRow(next(i for i,r in enumerate(self.photos) if not r.item.isHidden()))
        self._show_review()
        self.status()

    def _learn_pairs(self):
        if self.learning or self.active:
            return
        folder=QFileDialog.getExistingDirectory(self,'选取配对根目录 · 每组同编号 NEF 和无水印 JPG，至少 4 对')
        if not folder:
            return
        dialog=QProgressDialog('查找配对照片…','取消',0,0,self)
        dialog.setWindowTitle('学习我的风格')
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setAutoClose(False)
        cancel=threading.Event()
        dialog.canceled.connect(cancel.set)
        self.learning=(dialog,cancel)
        dialog.show()
        self.cull_runner.submit(self._pair_worker,Path(folder),cancel)

    def _pair_worker(self,folder,cancel):
        try:
            result=learn(folder,self.ref,self.bus.learn_progress.emit,cancel)
        except Exception as exc:
            result=exc
        if not self.closing:
            self.bus.learned.emit(result)

    def _learn_progress(self,i,n):
        if self.learning and not self.learning[1].is_set():
            dialog=self.learning[0]
            dialog.setMaximum(n)
            dialog.setValue(i-1)
            dialog.setLabelText(f'分析配对照片  {i} / {n}')

    def _finish_pairs(self,result):
        dialog,cancel=self.learning
        self.learning=None
        stopped=cancel.is_set()
        dialog.reset()
        dialog.deleteLater()
        if stopped or self.closing:
            return
        if isinstance(result,Exception):
            QMessageBox.warning(self,'配对学习',str(result))
            return
        bank,n=result
        if self.personal_bank is not None:
            answer=QMessageBox.question(self,'更新我的风格',f'使用这 {len(bank.x)} 对替换已有的个人风格库？校园风格仍会保留。')
            if answer!=QMessageBox.Yes:
                return
        try:
            bank.save(USER)
        except OSError as exc:
            QMessageBox.warning(self,'保存个人风格失败',str(exc))
            return
        self.personal_bank=bank
        if self.style_choice.count()<3:
            self.style_choice.addItem('')
        self.style_choice.setItemText(2,f'我的风格 · {len(bank.x)} 对')
        self.style_choice.setCurrentIndex(2)
        self.regrade()
        self.store.save()
        self.message.setText(f'已学习 {len(bank.x)} 对，跳过 {n-len(bank.x)} 对。可在风格菜单切回校园风格。')
