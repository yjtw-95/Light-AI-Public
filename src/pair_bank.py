"""原片和过审图配对学习。模型只保存统计量，无原图、人脸或文件名。"""
from pathlib import Path
import os
import re
import sys
import tempfile
import numpy as np

from model import describe, read_photo

BUILTIN = Path(__file__).with_name('paired.npz')
USER = (Path(sys.executable).parent if getattr(sys,'frozen',False)
        else Path(__file__).resolve().parents[1]/'work')/'my_pairs.npz'


def summary(x):
    return np.stack((x[...,2],x[...,4],x[...,6],x[...,12]-x[...,14],x[...,10]),axis=-1)


class PairBank:
    def __init__(self, x, y, weight, venue):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.weight = np.asarray(weight, dtype=float)
        self.venue = np.asarray(venue, dtype='U24')
        n = len(self.x)
        if (self.x.shape != (n,18) or self.y.shape != self.x.shape or
            self.weight.shape != (n,) or self.venue.shape != (n,) or n<1 or
            not all(np.isfinite(t).all() for t in (self.x,self.y,self.weight))):
            raise ValueError('配对数据不完整')
        self.scale = np.maximum(.065,self.x.std(axis=0))
        self.delta = summary(self.y)-summary(self.x)

    def predict(self,x,venue):
        distance = np.mean(((self.x-x)/self.scale)**2,axis=1)
        rank = distance + .65*(self.venue!=venue) + .18*(1-self.weight)
        ids = np.argsort(rank)[:7]
        w = self.weight[ids]/(.18+rank[ids])**1.3
        if w.sum()<=0:
            return np.zeros(5),0.
        # 对偏离主流的重度后期样本降权，避免单张重修主导整批。
        vals = self.delta[ids]
        center = np.median(vals,axis=0)
        vals = np.clip(vals,center-.085,center+.085)
        trust = min(.85, .98/(1+1.45*rank[ids[0]])) * min(1,len(ids)/4)
        if rank[ids[0]]>2.2:
            trust = 0.
        return np.average(vals,axis=0,weights=w),float(trust)

    def save(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            name = Path(f.name)
            np.savez_compressed(f,x=self.x,y=self.y,weight=self.weight,venue=self.venue)
        try:
            os.replace(name,path)
        finally:
            name.unlink(missing_ok=True)

    @classmethod
    def load(cls,path=BUILTIN):
        with np.load(path,allow_pickle=False) as z:
            return cls(**{key:z[key] for key in ('x','y','weight','venue')})

    def subset(self,mask):
        return PairBank(self.x[mask],self.y[mask],self.weight[mask],self.venue[mask])


def paired_files(folder):
    """只配对独立的小组目录或同一目录下唯一同名编号，拒绝歧义。"""
    buckets = {}
    for p in sorted(Path(folder).rglob('*')):
        if not p.is_file() or p.suffix.lower() not in ('.nef','.jpg','.jpeg'):
            continue
        if p.suffix.lower()!='.nef' and '有水印' in str(p):
            continue
        nums = re.findall(r'\d{3,}',p.stem)
        key = (p.parent,nums[-1] if nums else p.stem.casefold())
        buckets.setdefault(key,[[],[]])[int(p.suffix.lower()!='.nef')].append(p)
    return [(a[0],b[0]) for a,b in buckets.values() if len(a)==len(b)==1]


def learn(folder,ref,progress,cancel):
    from auto_campus import compute_campus_auto
    from color_pipeline import decode_linear_photo
    pairs = paired_files(folder)
    if len(pairs)<4:
        raise ValueError('至少需要 4 对。同一文件夹放原片 NEF 和编号相同、无水印的 JPG，每个编号各一张。')
    rows = []
    for i,(raw,jpg) in enumerate(pairs,1):
        if cancel.is_set():
            raise InterruptedError('已取消，原有风格未修改')
        progress(i,len(pairs))
        try:
            lin,src,_,meta,wh = decode_linear_photo(raw,small=True,max_proxy_edge=640)
            ar = compute_campus_auto(lin,ref,meta=meta,source=src)
            im,_ = read_photo(jpg,True)
            x,y = ar['x_feat'],describe(im)
            if abs(float(y[4]-x[4]))>.48:
                continue
            cropped = abs(wh[0]/wh[1]-im.width/im.height)>.035
            rows.append((x,y,.45 if cropped else 1.,ar['venue']))
        except (OSError,ValueError,RuntimeError):
            continue
    if len(rows)<4:
        raise ValueError('有效配对不足 4 组，请检查文件和原片编号。')
    return PairBank(*zip(*rows)),len(pairs)
