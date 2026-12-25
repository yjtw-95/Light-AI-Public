"""按人脸、场景和连拍组生成轻量自动调色方案。分析结果不保存人脸图像。"""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import math
import cv2
import numpy as np

from color_pipeline import apply_color_pipeline
from edit_state import EditParams
from smart_cull import (_compute_visual_signature, _parse_capture_seconds,
                        _visual_similarity, get_yunet_detector)

LEVELS = ('可出稿', '需检查', '建议精修')
COLORS = ('#80d6ac', '#ffc374', '#ff908b')


@dataclass(frozen=True)
class Reading:
    signature: tuple
    seconds: float | None
    folder: Path
    source: str
    median: float
    chroma: tuple
    bright: float
    clipped: float
    mixed: bool
    faces: int
    skin: float | None
    skin_cast: float
    colored: bool
    spread: float
    measured: np.ndarray
    detector_ok: bool = True


@dataclass(frozen=True)
class Plan:
    recipe: dict
    level: int
    reasons: tuple[str, ...]
    group: int = 0
    count: int = 1


def face_boxes(rgb):
    h, w = rgb.shape[:2]
    try:
        detector = get_yunet_detector((w, h), score_threshold=.76)
        if detector is None:
            return None
        rows = detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
    except (cv2.error, OSError, RuntimeError):
        return None
    if rows is None:
        return []
    good, small = [], []
    for x, y, bw, bh, *rest in rows:
        if min(bw, bh)<16 or rest[-1]<.76:
            continue
        if x < -.1*bw or y < -.1*bh or x + .9*bw > w or y + .9*bh > h:
            continue
        box = (x/w, y/h, bw/w, bh/h)
        if min(bw,bh)>=max(22,.027*max(w,h)):
            good.append(box)
        elif rest[-1]>=.84:
            small.append(box)
    if not good and len(small)>=3:
        good=small
    # 排除观众席里远小于主讲人的脸。
    largest = max((a*b for _, _, a, b in good), default=0)
    return [box for box in good if box[2]*box[3] >= .22*largest]


def feature(rgb):
    """影调和色彩的紧凑统计，输入为 0..1 的 RGB。"""
    y = rgb @ np.array([.213, .715, .072], np.float32)
    return np.r_[np.percentile(y, [15, 50, 85]), (rgb[..., 0]-rgb[..., 2]).mean(),
                 (rgb.max(2)-rgb.min(2)).mean()]


def measure(rgb, lin, base, meta, path, source):
    h, w = rgb.shape[:2]
    scale = min(1., 960/max(h, w))
    sample = cv2.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    boxes = face_boxes(sample)
    small = cv2.resize(lin, (max(48, round(384*w/max(h,w))), max(48, round(384*h/max(h,w)))),
                       interpolation=cv2.INTER_AREA)
    after = apply_color_pipeline(small, EditParams(defringe=False), auto_recipe=base,
                                 meta=meta, skip_auto_denoise=True, fast_preview=True)
    fh, fw = after.shape[:2]
    skins, casts, colors = [], [], []
    for x,y,bw,bh in boxes or []:
        patch = after[max(0,round((y+.23*bh)*fh)):round((y+.78*bh)*fh),
                      max(0,round((x+.2*bw)*fw)):round((x+.8*bw)*fw)]
        if patch.size < 36:
            continue
        r,g,b = np.median(patch, axis=(0,1))
        skins.append(float(.213*r+.715*g+.072*b))
        casts.append(float(r-b))
        colors.append(max(r,g,b)-min(r,g,b) > .38 or b > r+.07 or g > r+.07)
    thumb = cv2.resize(sample, (96,64), interpolation=cv2.INTER_AREA).astype(np.float32)/255
    y = thumb @ np.array([.213,.715,.072],np.float32)
    r,g,b = cv2.split(thumb)
    mid = (y>.16) & (y<.84)
    warm = r-b
    mixed = bool(mid.sum()>200 and (warm[mid]>.21).mean()>.17 and (warm[mid]<-.17).mean()>.17)
    return Reading(_compute_visual_signature(sample), _parse_capture_seconds(meta.capture_time),
                   Path(path).parent, source, float(np.median(y)),
                   (float(warm.mean()),float((g-(r+b)/2).mean())),
                   float((y>.89).mean()),float((y>.985).mean()),mixed,len(skins),
                   float(np.median(skins)) if skins else None,
                   float(np.median(casts)) if casts else 0,any(colors),
                   float(np.ptp(skins)) if skins else 0,feature(after),boxes is not None)


def _finish(ar, f, ev):
    """用基线显影后的分位值控制反差。暗场保留黑位，明场保留白字。"""
    low, mid, high, warmth, chroma = map(float, f.measured)
    stage = ar['is_theater_stage']
    hall = ar['venue'] == 'lecture_hall'
    safe = f.bright < .025 and f.clipped < .01 and (f.skin is None or f.skin < .69)
    flat = float(np.clip((.52 - (high-low)) / .23, 0, 1))
    if stage or mid < .19:
        # 舞台只拉低中调，避免聚光灯和 LED 屏同步提亮。
        if mid < .23 and high < .62 and safe:
            ar['shadows'] += min(21, (.23-mid)*145)
            ar['highlights'] -= 7
        ar['vibrance'] += 6 if f.colored else 12
        ar['clarity'] += 5
        return ev
    if safe and not hall and chroma < .115 and mid < .56:
        ev += min(.22, (.56-mid)*1.9)
    strength = flat if hall else .42 * flat
    ar['contrast'] += 5 + 26*strength
    ar['blacks'] -= 6 + 20*strength
    ar['clarity'] += 5 + 8*strength
    if low > .19 and (f.skin is None or f.skin > .35):
        ar['shadows'] -= min(14*strength, max(0,ar['shadows'])*.55)
    ar['whites'] -= 16*strength
    if safe:
        ev += min(.36, max(0., (.79-high)*1.65)) * (.98 if hall else .65)
        ar['highlights'] += min(9., max(0., (.68-high)*65))
    # 暖色报告厅里红色背景易变橙灰。红通道单独校色，减少对橙色肤色的影响。
    red = hall and warmth > .085 and not (f.colored or f.mixed)
    ar['vibrance'] += 7 if f.colored or f.mixed else 9 + 18*strength
    if hall and safe and f.faces >= 3 and not (f.colored or f.mixed):
        # 低彩度的室内多人场景。亮衣服和背景仍灰时，补中调并保留黑位。
        lift = float(np.clip((.20-chroma)*18,0,1)*np.clip((.68-high)*8,0,1))
        ev += .33*lift
        ar['contrast'] += 10*lift
        ar['blacks'] -= 13*lift
        ar['vibrance'] += 12*lift
    if red:
        ar['saturation'] += 10
        ar['hsl_sat'] = (26., *ar['hsl_sat'][1:])
        ar['hsl_hue'] = (-30., *ar['hsl_hue'][1:])
    return ev


def plan(base, f, bank=None, people=True, *, finish=True, print_contrast=True):
    """保持用户手调独立。自动量在管线中只乘一次强度。"""
    ar = dict(base)
    tags = list(base['tags'])
    ar['tags'] = tags
    ev = base['exposure']
    caution, critical = [], []
    if f.source != 'JPG' and bank is not None:
        delta, confidence = bank.predict(base['x_feat'], base['venue'])
        if confidence > .03 and not (base['venue']=='lecture_hall' and confidence<.42):
            # 以成对样本的实际变化量为目标，扣掉现有场馆处理已经完成的部分。
            x = base['x_feat']
            before = np.array([x[2],x[4],x[6],x[12]-x[14],x[10]])
            err = before + delta - f.measured
            lift = float(err[:3] @ [.28,.46,.26])
            ev += confidence * float(np.clip(lift*3.8, -.38, .38))
            ar['shadows'] += confidence * float(np.clip((err[0]-lift)*105, -10, 10))
            if not (f.colored or f.mixed):
                ar['temp'] += confidence * float(np.clip(err[3]*60, -5, 5))
                ar['vibrance'] += confidence * float(np.clip(err[4]*70, -6, 6))
            tags.append('过审图配对学习')
    if f.skin is not None:
        skin = f.skin * 2**((ev-base['exposure'])*.44)
        if skin < .28 or skin > .9:
            critical.append('人脸过暗' if skin < .28 else '人脸过亮')
        elif skin < .42 or skin > .8:
            caution.append('人脸亮度')
        if f.colored:
            caution.append('彩光照脸')
        if f.spread > .24:
            caution.append('多人明暗差异大')
        if people:
            # 仅修正安全区外的脸；大屏、深色衣物并存时优先拉阴影。
            low, high = (.43,.71) if base['is_theater_stage'] else (.49,.73)
            error = max(0.,low-skin)+min(0.,high-skin)
            adjustment = max(-.30,min(.39,error*1.7)) * (.55 if f.colored else 1)
            if f.bright > .025:
                adjustment = min(.09,adjustment)
            ev += adjustment * (.35 if f.source=='JPG' else 1.)
            ar['shadows'] = min(85.,ar['shadows']+max(0,min(20,error*85)))
            if f.skin_cast > .22 and not (f.colored or f.mixed or base['is_theater_stage']):
                ar['temp'] -= min(4.,(f.skin_cast-.22)*40)
            tags.append(f'人物优先 · {f.faces} 人')
    if (people and f.faces>=3 and not f.colored and f.bright<.01
            and f.measured[2]<.66 and f.source!='JPG'):
        # 合影有时已提过暗部，但白衬衫和脸部的中高调仍灰。保留暗部反差。
        ev += min(.22, max(0., (.64-f.measured[2])*1.35))
        ar['highlights'] = min(0, ar['highlights']+13)
        ar['whites'] += 7
        ar['shadows'] -= 6
        tags.append('合影中高调')
    if f.bright > .025 and f.source != 'JPG' and people:
        ar['highlights'] = max(-88, ar['highlights']-min(18, f.bright*155))
        ar['whites'] = min(ar['whites'],0.)
        ev = min(ev, max(0.,base['exposure'])+.09)
        tags.append('亮区保护')
    if f.clipped > .07 or (f.skin is not None and f.skin < .36 and f.bright > .05):
        critical.append('强逆光或高光溢出')
    elif f.clipped > .01:
        caution.append('高光溢出')
    if f.mixed:
        caution.append('混合光')
    if f.source=='内嵌 JPEG' and f.median<.13 and f.bright>.008:
        critical.append('暗场与强光并存')
    if f.source == '内嵌 JPEG' and (f.bright>.075 or abs(ev)>.60 or f.mixed or f.colored):
        caution.append('内嵌 JPEG 调整余量有限')
    if f.skin is not None and f.skin < .40 and (f.colored or f.mixed):
        critical.append('暗部混合光人像')
    if not f.detector_ok:
        caution.append('人脸检测不可用')
    if f.measured[2] < .20 and not base['is_theater_stage']:
        critical.append('画面过暗')
    if finish and bank is not None and f.source != 'JPG':
        ev = _finish(ar, f, ev)
        if print_contrast:
            ar['print_contrast'] = True
        tags.append('分区反差与色彩优化' if print_contrast else '影调与色彩优化')
    ar['exposure'] = round(float(ev),2)
    return Plan(ar,2 if critical else int(bool(caution)),tuple(critical+caution))


def _same(a,b):
    if a.seconds is None or b.seconds is None or a.folder != b.folder or a.source != b.source:
        return False
    gap = abs(a.seconds-b.seconds)
    return (gap<=75 and abs(a.median-b.median)<.085
            and max(abs(i-j) for i,j in zip(a.chroma,b.chroma))<.05
            and abs(a.bright-b.bright)<.06 and _visual_similarity(a.signature,b.signature)>(.74 if gap<=25 else .82))


def harmonize(items):
    """输入 (Reading, Plan)，按时间排序，再按原索引返回。永远从未平滑方案开始。"""
    out = [p for f,p in items]
    groups = []
    for i in sorted(range(len(items)),key=lambda i:(str(items[i][0].folder),items[i][0].seconds or 0)):
        f,p = items[i]
        if (not groups or f.source=='JPG' or f.mixed or f.colored or
            not all(_same(f,items[j][0]) and not items[j][0].colored and not items[j][0].mixed
                    and p.recipe['venue']==items[j][1].recipe['venue']
                    for j in (groups[-1][0],groups[-1][-1]))):
            groups.append([])
        groups[-1].append(i)
    for gid,indices in enumerate((g for g in groups if len(g)>1),1):
        # 平滑预计成片亮度而非直接平均曝光，避免把不同快门造成的亮度差重新带回来。
        def values(i):
            f,p = items[i]
            return [p.recipe['exposure']+2.2*math.log2(max(.08,f.median)),
                    p.recipe['temp']+f.chroma[0]*110,p.recipe['tint']-f.chroma[1]*145]
        target = np.median([values(i) for i in indices],axis=0)
        for i in indices:
            ar = dict(out[i].recipe)
            for k,d,cap in zip(('exposure','temp','tint'),target-values(i),(.14,3,2)):
                ar[k] = round(ar[k]+float(np.clip(.65*d,-cap,cap)),2)
            out[i] = replace(out[i],recipe=ar,group=gid,count=len(indices))
    return out
