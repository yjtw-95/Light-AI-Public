"""Low-dimensional paired examples. No source photographs stored in the model."""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
import json, sys, time, threading
import numpy as np
import rawpy
from PIL import Image, ImageOps, ImageCms, UnidentifiedImageError
import io

HOME=Path(__file__).resolve().parent
PROJECT=Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent.parent
SCENES=['自动匹配','研究生会议','考研','晚会','综合活动']
NAMES=['自动匹配','室内会议','户外纪实','舞台演出','综合活动']
KEYS='Exposure2012 Contrast2012 Highlights2012 Shadows2012 Whites2012 Blacks2012 Vibrance Saturation Texture Clarity2012 Dehaze'.split()
Q=[1,5,15,30,50,70,85,95,99]
SRGB=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
SUPPORTED_EXTS={'.nef','.jpg','.jpeg'}
ERROR_LABELS={
    'missing':'文件不存在',
    'io_error':'文件无法读取',
    'unsupported':'格式不支持',
    'no_preview':'无可用预览',
    'corrupted':'文件损坏',
    'unrecognized':'格式不支持或头损坏',
    'decode_error':'解码异常',
}

_DIAG_LOCK=threading.Lock()
def _init_diag_log():
    env=os.environ.get('LIGHT_AI_DIAG_LOG')
    if env is not None:
        return None if env.strip() in ('','0','false','off') else Path(env)
    work=PROJECT/'work'
    return work/'decode_diag.jsonl' if work.is_dir() else None
_DIAG_LOG_PATH=_init_diag_log()

def set_diag_log(path):
    global _DIAG_LOG_PATH
    _DIAG_LOG_PATH=Path(path) if path else None

def get_diag_log():
    return _DIAG_LOG_PATH

def _clean_err(exc):
    if exc is None:return '',''
    msg=''
    if getattr(exc,'args',None) and len(exc.args)==1 and isinstance(exc.args[0],(bytes,bytearray)):
        msg=bytes(exc.args[0]).decode('utf-8','replace')
    else:
        msg=str(exc)
    return type(exc).__name__,msg.strip()

def _detect_magic(magic):
    if magic.startswith(b'\xff\xd8\xff'):return 'JPEG'
    if magic[:4] in (b'II*\x00',b'MM\x00*'):return 'TIFF/RAW'
    if magic.startswith(b'\x89PNG\r\n\x1a\n'):return 'PNG'
    if magic[:4]==b'RIFF' and magic[8:12]==b'WEBP':return 'WebP'
    if magic[:6] in (b'GIF87a',b'GIF89a'):return 'GIF'
    if magic.startswith(b'BM'):return 'BMP'
    if magic.startswith(b'%PDF'):return 'PDF'
    if magic.startswith(b'FUJIFILMCCD-RAW'):return 'Fujifilm RAF'
    if magic[:4] in (b'IIRO',b'IIRS'):return 'Olympus ORF'
    if magic.startswith(b'IIU\x00'):return 'Panasonic RW2'
    if len(magic)>=12 and magic[4:8]==b'ftyp':
        brand=magic[8:12]
        if brand in (b'crx ',b'CR3 '):return 'Canon CR3'
        if brand in (b'heic',b'heix',b'hevc',b'mif1',b'msf1'):return 'HEIC/HEIF'
        if brand in (b'avif',b'avis'):return 'AVIF'
        return f'ISO-BMFF({brand.decode("latin1","replace").strip()})'
    return ''

def _rel_file(path):
    p=Path(path)
    try:return p.resolve().relative_to(PROJECT).as_posix()
    except (ValueError,OSError):return p.name

@dataclass
class DecodeDiag:
    file:str
    stage:str
    ext:str
    file_bytes:int=-1
    ok:bool=False
    source:str=''
    fallback:bool=False
    size:tuple=None
    native_size:tuple=None
    raw_size:tuple=None
    orientation:str='unknown'
    thumb_format:str=''
    error_kind:str=''
    raw_error_type:str=''
    raw_error:str=''
    fallback_error_type:str=''
    fallback_error:str=''
    note:str=''
    elapsed_ms:float=0.0
    raw_ms:float=0.0
    fallback_ms:float=0.0

    def to_dict(self):
        d=asdict(self)
        for k in ('size','native_size','raw_size'):
            if d[k] is not None:d[k]=list(d[k])
        return d

    def format_error(self):
        head=ERROR_LABELS.get(self.error_kind,'解码异常')
        parts=[]
        if self.raw_error_type:
            parts.append(f'{self.raw_error_type}: {self.raw_error}' if self.raw_error else self.raw_error_type)
        if self.fallback_error_type:
            fb=f'{self.fallback_error_type}: {self.fallback_error}' if self.fallback_error else self.fallback_error_type
            parts.append(f'内嵌预览 {fb}')
        detail=f' [{"；".join(parts)}]' if parts else ''
        body=self.note or '照片无法读取'
        return f'{head}：{body}{detail}'

    def format_tooltip(self,full_diag=None):
        if not self.ok:return self.format_error()
        src_map={'RAW':'RAW 16-bit 显影','内嵌 JPEG':'NEF 内嵌预览（回退）','JPG':'JPEG 原图'}
        lines=[f'预览来源：{src_map.get(self.source,self.source)}']
        if self.size:
            sz=f'{self.size[0]}×{self.size[1]}'
            if self.native_size and self.native_size!=self.size:
                sz+=f'（源有效尺寸 {self.native_size[0]}×{self.native_size[1]}）'
            if self.raw_size:
                sz+=f'（传感器 {self.raw_size[0]}×{self.raw_size[1]}）'
            lines.append(f'预览尺寸：{sz}')
        lines.append(f'方向信息：{self.orientation}  ·  预览耗时：{self.elapsed_ms:.1f} ms')
        if self.fallback and self.raw_error_type:
            lines.append(f'RAW 异常：{self.raw_error_type}: {self.raw_error}')
            if self.note:lines.append(f'说明：{self.note}')
        if full_diag and full_diag.ok:
            fsz=f'{full_diag.size[0]}×{full_diag.size[1]}' if full_diag.size else ''
            lines.append(f'全尺寸导出：{full_diag.source}  ·  {fsz}  ·  {full_diag.elapsed_ms:.1f} ms')
        return '\n'.join(lines)

class PhotoDecodeError(RuntimeError):
    def __init__(self,diag:DecodeDiag):
        self.diag=diag
        super().__init__(diag.format_error())

def _write_diag_log(diag:DecodeDiag):
    target=_DIAG_LOG_PATH
    if not target:return
    rec={'ts':datetime.now().astimezone().isoformat(timespec='seconds'),**diag.to_dict()}
    line=json.dumps(rec,ensure_ascii=False)+'\n'
    try:
        with _DIAG_LOCK:
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.is_file() and target.stat().st_size>5_000_000:
                keep=target.read_bytes()[-2_500_000:]
                nl=keep.find(b'\n')
                target.write_bytes(keep[nl+1:] if nl>=0 else keep)
            with target.open('a',encoding='utf8') as f:
                f.write(line)
    except OSError:
        pass

def _extract_embedded(path):
    with rawpy.imread(str(path)) as r:
        thumb=r.extract_thumb()
        fmt='JPEG' if thumb.format==rawpy.ThumbFormat.JPEG else 'BITMAP'
        if thumb.format==rawpy.ThumbFormat.JPEG:
            with Image.open(io.BytesIO(thumb.data)) as tim:
                tim.load()
                im=tim.convert('RGB')
        else:
            im=Image.fromarray(thumb.data).convert('RGB')
        flip=int(r.sizes.flip)
        rot={3:Image.Transpose.ROTATE_180,5:Image.Transpose.ROTATE_90,6:Image.Transpose.ROTATE_270}
        if flip in rot:im=im.transpose(rot[flip])
        return im,fmt,flip,(int(r.sizes.raw_width),int(r.sizes.raw_height))

def embedded(path):
    return _extract_embedded(path)[0]

def read_photo_diag(path,small=True):
    t0=time.perf_counter()
    p=Path(path)
    ext=p.suffix.lower()
    diag=DecodeDiag(file=_rel_file(p),stage='preview' if small else 'full',ext=ext)
    try:
        try:
            if not p.exists():
                diag.error_kind='missing';diag.note='未找到指定照片文件'
                raise FileNotFoundError(str(p))
            if not p.is_file():
                diag.error_kind='missing';diag.note='目标路径不是普通文件'
                raise IsADirectoryError(str(p))
            diag.file_bytes=p.stat().st_size
            with p.open('rb') as fp:
                magic=fp.read(16)
        except FileNotFoundError as e:
            diag.error_kind='missing';diag.note=diag.note or '未找到指定照片文件'
            diag.raw_error_type,diag.raw_error=_clean_err(e)
            raise PhotoDecodeError(diag) from e
        except OSError as e:
            diag.error_kind=diag.error_kind or 'io_error'
            diag.note=diag.note or '文件无法打开或没有读取权限'
            diag.raw_error_type,diag.raw_error=_clean_err(e)
            raise PhotoDecodeError(diag) from e

        if diag.file_bytes==0:
            diag.error_kind='corrupted';diag.note='文件为空（0 字节）'
            raise PhotoDecodeError(diag)

        if ext not in SUPPORTED_EXTS:
            sig=_detect_magic(magic)
            extra=f'（检测到 {sig} 文件头）' if sig else ''
            diag.error_kind='unsupported'
            diag.note=f'不支持的文件扩展名 {ext or "(无扩展名)"}{extra}，仅支持 NEF / JPG / JPEG'
            raise PhotoDecodeError(diag)

        if ext=='.nef':
            t_raw=time.perf_counter()
            try:
                r=rawpy.imread(str(p))
            except Exception as e:
                diag.raw_ms=round((time.perf_counter()-t_raw)*1000,2)
                diag.raw_error_type,diag.raw_error=_clean_err(e)
                sig=_detect_magic(magic)
                if isinstance(e,rawpy.LibRawIOError):
                    diag.error_kind='corrupted'
                    diag.note='NEF 文件头或目录结构截断损坏'
                elif isinstance(e,(rawpy.LibRawFileUnsupportedError,rawpy.LibRawNotImplementedError,rawpy.NotSupportedError)):
                    if sig and sig!='TIFF/RAW':
                        diag.error_kind='unsupported'
                        diag.note=f'文件内容为 {sig} 格式，非尼康 NEF 原始文件'
                    elif sig=='TIFF/RAW':
                        diag.error_kind='unsupported'
                        diag.note='当前解码器不支持该 TIFF/RAW 文件结构'
                    else:
                        diag.error_kind='unrecognized'
                        diag.note='非受支持的 RAW 格式或文件头已损坏（证据不足以仅凭文件头区分）'
                else:
                    diag.error_kind='decode_error'
                    diag.note='打开 RAW 容器时发生异常'
                raise PhotoDecodeError(diag) from e

            try:
                with r:
                    s=r.sizes
                    diag.raw_size=(int(s.raw_width),int(s.raw_height))
                    diag.orientation=f'flip={int(s.flip)}'
                    # Use the same fixed exposure basis for preview and export.
                    a=r.postprocess(use_camera_wb=True, half_size=small, no_auto_bright=True,
                        bright=2.0,output_bps=16,output_color=rawpy.ColorSpace.sRGB,
                        gamma=(2.4,12.92),user_flip=0)
                    top,left,h,w=s.crop_top_margin,s.crop_left_margin,s.crop_height,s.crop_width
                    k=2 if small else 1
                    if top>=0 and left>=0 and h>0 and w>0 and top+h<=s.height and left+w<=s.width:
                        a=a[top//k:(top+h)//k,left//k:(left+w)//k]
                    if s.flip in (3,5,6):a=np.rot90(a,{3:2,5:1,6:3}[s.flip])
                    diag.raw_ms=round((time.perf_counter()-t_raw)*1000,2)
                    diag.native_size=(int(a.shape[1]),int(a.shape[0]))
                    if not small:
                        out=a.copy(order='C')
                        diag.size=diag.native_size
                    else:
                        im=Image.fromarray((a>>8).astype('uint8'))
                        im.thumbnail((1920,1920),Image.Resampling.LANCZOS)
                        out=im
                        diag.size=im.size
                    diag.ok=True;diag.source='RAW'
                    return out,'RAW',diag
            except Exception as e:
                diag.raw_ms=round((time.perf_counter()-t_raw)*1000,2)
                diag.raw_error_type,diag.raw_error=_clean_err(e)
                if isinstance(e,rawpy.LibRawIOError):
                    diag.error_kind='corrupted'
                    diag.note='读取 RAW 图像数据时意外结束（文件截断或损坏）'
                    raise PhotoDecodeError(diag) from e
                if not isinstance(e,(rawpy.LibRawError,ValueError)):
                    diag.error_kind='decode_error'
                    diag.note='RAW 显影过程中发生未预期异常'
                    raise PhotoDecodeError(diag) from e

            t_fb=time.perf_counter()
            try:
                im,t_fmt,flip,raw_sz=_extract_embedded(p)
                diag.fallback_ms=round((time.perf_counter()-t_fb)*1000,2)
                diag.thumb_format=t_fmt
                if diag.raw_size is None:diag.raw_size=raw_sz
                if diag.orientation=='unknown':diag.orientation=f'flip={flip}'
                diag.native_size=im.size
                if small:im.thumbnail((1920,1920),Image.Resampling.LANCZOS)
                diag.size=im.size
                out=im if small else np.array(im)
                diag.ok=True;diag.source='内嵌 JPEG';diag.fallback=True;diag.error_kind='raw_fallback'
                if diag.raw_error_type in ('LibRawNotImplementedError','NotSupportedError','LibRawFileUnsupportedError'):
                    diag.note='当前解码器不支持该 RAW 编码特性，已回退至 NEF 内嵌预览'
                else:
                    diag.note='LibRaw 未能直接解码 RAW（可能为不支持的 NEF 压缩格式或 RAW 数据异常，不单独证明原片损坏），已回退至 NEF 内嵌预览'
                return out,'内嵌 JPEG',diag
            except Exception as te:
                diag.fallback_ms=round((time.perf_counter()-t_fb)*1000,2)
                diag.fallback_error_type,diag.fallback_error=_clean_err(te)
                if isinstance(te,rawpy.LibRawNoThumbnailError):
                    diag.error_kind='no_preview'
                    diag.note='RAW 无法直接解码，且文件内无可用内嵌预览'
                elif isinstance(te,rawpy.LibRawUnsupportedThumbnailError):
                    diag.error_kind='no_preview'
                    diag.note='RAW 无法直接解码，且内嵌预览格式不受支持'
                elif isinstance(te,(OSError,SyntaxError,ValueError,rawpy.LibRawIOError)):
                    diag.error_kind='corrupted'
                    diag.note='RAW 无法直接解码，且内嵌预览数据损坏或截断'
                else:
                    diag.error_kind='decode_error'
                    diag.note='RAW 与内嵌预览均解码失败'
                raise PhotoDecodeError(diag) from te

        else:
            t_jpg=time.perf_counter()
            sig=_detect_magic(magic)
            try:
                with Image.open(p) as file:
                    exif_val=file.getexif().get(274)
                    diag.orientation=f'exif={int(exif_val)}' if exif_val is not None else 'exif=none'
                    file.load()
                    im=ImageOps.exif_transpose(file)
                    if im.info.get('icc_profile'):
                        try:im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile'])),ImageCms.createProfile('sRGB'),outputMode='RGB')
                        except (ValueError, OSError, ImageCms.PyCMSError):pass
                    im=im.convert('RGB')
                diag.raw_ms=round((time.perf_counter()-t_jpg)*1000,2)
                diag.native_size=im.size
                if not small:
                    out=np.array(im)
                    diag.size=diag.native_size
                else:
                    im.thumbnail((1920,1920),Image.Resampling.LANCZOS)
                    out=im
                    diag.size=im.size
                diag.ok=True;diag.source='JPG'
                return out,'JPG',diag
            except PhotoDecodeError:
                raise
            except UnidentifiedImageError as e:
                diag.raw_ms=round((time.perf_counter()-t_jpg)*1000,2)
                diag.raw_error_type,diag.raw_error=_clean_err(e)
                if sig and sig!='JPEG':
                    diag.error_kind='unsupported'
                    diag.note=f'文件内容为 {sig} 格式，当前无法按 JPEG 解码'
                elif sig=='JPEG':
                    diag.error_kind='corrupted'
                    diag.note='JPEG 文件头存在但图像结构损坏，无法识别'
                else:
                    diag.error_kind='unrecognized'
                    diag.note='无法识别的图像文件（非有效 JPEG 或文件头已损坏）'
                raise PhotoDecodeError(diag) from e
            except (OSError,SyntaxError,ValueError,Image.DecompressionBombError) as e:
                diag.raw_ms=round((time.perf_counter()-t_jpg)*1000,2)
                diag.raw_error_type,diag.raw_error=_clean_err(e)
                if isinstance(e,Image.DecompressionBombError):
                    diag.error_kind='unsupported'
                    diag.note='图像像素尺寸超出安全解码上限'
                else:
                    diag.error_kind='corrupted'
                    diag.note='JPEG 图像数据损坏或文件截断'
                raise PhotoDecodeError(diag) from e
            except Exception as e:
                diag.raw_ms=round((time.perf_counter()-t_jpg)*1000,2)
                diag.raw_error_type,diag.raw_error=_clean_err(e)
                diag.error_kind='decode_error'
                diag.note='解码 JPEG 时发生未预期异常'
                raise PhotoDecodeError(diag) from e
    finally:
        diag.elapsed_ms=round((time.perf_counter()-t0)*1000,2)
        _write_diag_log(diag)

def read_photo(path,small=True):
    out,source,_=read_photo_diag(path,small)
    return out,source

def decode(path,small=True):return read_photo(path,small)[0]

def describe(im):
    x=np.asarray(im.resize((96,72)),dtype=np.float32)/255
    y=x@np.array([.25,.65,.10],dtype=np.float32)
    sat=x.max(2)-x.min(2)
    stats=np.r_[np.percentile(y,Q),np.percentile(sat,[25,50,85]),
                (x-y[...,None]).mean((0,1)),np.mean(y[17:55,23:73]),np.mean(y[:20]),np.mean(y[-20:])]
    return stats

def train():
    data=HOME.parent/'data'
    rows=json.loads((data/'samples.json').read_text(encoding='utf8'))['samples']
    X=[];Y=[];P=[];C=[]
    for i,r in enumerate(rows):
        im,source=read_photo(data/'photos'/r['before'])
        print(r['group'],source,im.size,flush=True)
        X.append(describe(im))
        Y.append(describe(decode(data/'photos'/r['after'])))
        P.append([float(r['settings'][k]) for k in KEYS])
        C.append(SCENES.index(r['activity']))
        if i%10==0:print(i+1,flush=True)
    np.savez_compressed(HOME/'profiles.npz',X=X,Y=Y,P=P,C=C)

class Reference:
    def __init__(self):
        with np.load(HOME/'profiles.npz') as db:
            self.x,self.y,self.p,self.c=(db[k] for k in 'XYPC')
        self.scale=np.maximum(self.x.std(0),.055)
    def fit(self,x,mode=0,exclude=None):
        dist=np.mean(((self.x-x)/self.scale)**2,axis=1)
        if exclude is not None:dist[exclude]=np.inf
        if mode:dist[self.c!=mode]=np.inf
        ids=dist.argsort()[:9]
        w=1/(dist[ids]+.09)**1.5
        w/=w.sum()
        c=int(np.bincount(self.c[ids],weights=w).argmax())
        change=w@(self.y[ids]-self.x[ids])
        # Damp unfamiliar scenes, keep lighting differences between photographs.
        trust=float(np.clip(1/(1+.35*dist[ids[0]]),.32,1))
        target=.7*(x+change)+.3*(w@self.y[ids])
        dy=(target[:9]-x[:9])*trust
        dy=np.clip(dy,-.21,.38)
        clip=np.array([.07,.18,.32,.51,.73,.86,.94,.984,1])
        tone=np.minimum(x[:9]+dy, np.maximum(clip,x[:9]))
        tone=np.maximum.accumulate(np.maximum(tone,0))
        tint=np.clip(change[12:15],-.035,.035)*trust
        sat=float(np.clip((target[10]+.1)/(x[10]+.1),.84,1.22))
        return c,tone,tint,sat,w@self.p[ids]

if __name__=='__main__':train()
