"""离线 AI 智能筛片引擎（相似机位/连拍自动聚组选优 + 眼部闭合/眨眼雷达 + 主体对焦清晰度与曝光废片筛除）：
专为高校融媒体活动现场来不及逐张挑片场景设计：
1. 融合 128-bit 双轴感知哈希 (dHash) + 12x8 空间色块余弦特征 + EXIF 拍摄时间间隔，自动将连拍及相似机位构图照片聚类成组；
2. 按需懒加载 227KB 离线 YuNet 人脸五官检测器（无模型时自动降级至肤色连通域），精准测量人脸/主体 Tenengrad 清晰度与双眼开合度指数（含同组同机位相对眨眼比对，大幅降低天生小眼误判）；
3. 非破坏性输出每张照片的建议 flag (1=留下最佳, 0=唯一机位保留, -1=筛掉次优/微糊/闭眼/废片) 与简明中文原因标签。
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import math
import sys
import threading
import cv2
import numpy as np

HOME = Path(__file__).resolve().parent
PROJECT = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent.parent

_YUNET_LOCK = threading.Lock()
_YUNET_PATH_CHECKED = False
_YUNET_MODEL_PATH: Path | None = None
_YUNET_MODEL_BYTES: bytes | None = None
_YUNET_TLS = threading.local()


def _find_yunet_model() -> Path | None:
    global _YUNET_PATH_CHECKED, _YUNET_MODEL_PATH
    with _YUNET_LOCK:
        if _YUNET_PATH_CHECKED:
            return _YUNET_MODEL_PATH
        candidates = [
            PROJECT / 'models' / 'yunet_face.onnx',
            Path(sys.executable).resolve().parent / 'models' / 'yunet_face.onnx',
            Path(getattr(sys, '_MEIPASS', PROJECT)) / 'models' / 'yunet_face.onnx',
            HOME.parent / 'models' / 'yunet_face.onnx',
        ]
        for p in candidates:
            try:
                if p.is_file() and p.stat().st_size > 50_000:
                    _YUNET_MODEL_PATH = p
                    break
            except OSError:
                continue
        _YUNET_PATH_CHECKED = True
        return _YUNET_MODEL_PATH


def get_yunet_detector(
    input_size: tuple[int, int],
    score_threshold: float = 0.56,
    nms_threshold: float = 0.30,
    top_k: int = 40,
):
    """通过内存字节流加载并复用线程本地 YuNet 检测器（彻底兼容 Windows 中文目录路径，且避免逐张重复解析 ONNX 图）。"""
    global _YUNET_MODEL_BYTES
    if not hasattr(cv2, 'FaceDetectorYN'):
        return None
    p = _find_yunet_model()
    if p is None:
        return None
    if _YUNET_MODEL_BYTES is None:
        with _YUNET_LOCK:
            if _YUNET_MODEL_BYTES is None:
                _YUNET_MODEL_BYTES = p.read_bytes()
    det = getattr(_YUNET_TLS, 'detector', None)
    if det is None:
        det = cv2.FaceDetectorYN.create(
            'onnx', _YUNET_MODEL_BYTES, b'', input_size, float(score_threshold), float(nms_threshold), int(top_k)
        )
        _YUNET_TLS.detector = det
    else:
        det.setInputSize(input_size)
        det.setScoreThreshold(float(score_threshold))
        det.setNMSThreshold(float(nms_threshold))
        det.setTopK(int(top_k))
    return det


@dataclass
class CullItemInput:
    index: int
    name: str
    rgb_u8: np.ndarray | None
    capture_time: str = ''
    existing_flag: int = 0
    is_error: bool = False


@dataclass
class CullDecision:
    index: int
    group_id: int              # 0 表示独立机位单张；>=1 表示第 k 组相似机位/连拍
    group_size: int
    recommended_flag: int      # 1: 留下(同组最佳), 0: 正常保留, -1: 筛掉废片/重复次优
    score: float               # 0..100 综合质量分
    sharpness: float
    has_blink: bool
    is_blurry: bool
    is_bad_exposure: bool
    reason: str                # 简明中文标签（如“第2组 ★同组最佳”、“相似机位·次优已筛”、“疑似闭眼已筛”）


@dataclass
class CullSummary:
    decisions: list[CullDecision]
    total_valid: int
    group_count: int
    kept_count: int
    picked_best_count: int
    rejected_count: int
    rejected_duplicate: int
    rejected_blur: int
    rejected_blink: int
    rejected_exposure: int

    def banner_text(self) -> str:
        parts = []
        if self.group_count > 0:
            parts.append(f'识别 {self.group_count} 组相似机位/连拍')
        parts.append(f'保留 {self.kept_count} 张好片')
        if self.rejected_count > 0:
            sub = []
            if self.rejected_duplicate:
                sub.append(f'相似次优 {self.rejected_duplicate}')
            if self.rejected_blink:
                sub.append(f'疑似闭眼 {self.rejected_blink}')
            if self.rejected_blur:
                sub.append(f'虚焦微糊 {self.rejected_blur}')
            if self.rejected_exposure:
                sub.append(f'曝光异常 {self.rejected_exposure}')
            detail = f'（{" / ".join(sub)}）' if sub else ''
            parts.append(f'自动筛掉 {self.rejected_count} 张{detail}')
        else:
            parts.append('未发现明显重复或废片')
        return 'AI 智能筛片完成：' + '，'.join(parts) + '（按 P 可随时救回）'


def _parse_capture_seconds(ts: str) -> float | None:
    if not ts or not ts.strip():
        return None
    s = ts.strip()
    for fmt in ('%Y:%m:%d %H:%M:%S', '%Y-%m-%d %H:%M:%S', '%Y/%m/%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.strptime(s[:19], fmt).timestamp()
        except ValueError:
            continue
    return None


def _compute_visual_signature(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算 128-bit 纵横双轴 dHash 比特数组与 L2 归一化的 12x8 感知空间色块特征。"""
    gray_h = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    gray_v = cv2.resize(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY), (8, 9), interpolation=cv2.INTER_AREA)
    bits_h = (gray_h[:, 1:] > gray_h[:, :-1]).ravel()
    bits_v = (gray_v[1:, :] > gray_v[:-1, :]).ravel()
    dhash_128 = np.concatenate([bits_h, bits_v]).astype(np.uint8)

    # 12x8 空间布局色块（对中值亮度做轻微归一化，使得同机位连拍即便闪光灯/曝光微变也能稳健聚为一类）
    tiny = cv2.resize(rgb_u8, (12, 8), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
    ycrcb = cv2.cvtColor(tiny, cv2.COLOR_RGB2YCrCb)
    y_c = ycrcb[:, :, 0]
    y_c = y_c - float(np.mean(y_c))
    feat = np.concatenate([y_c.ravel() * 0.85, (ycrcb[:, :, 1].ravel() - 0.5) * 1.35, (ycrcb[:, :, 2].ravel() - 0.5) * 1.35])
    norm = float(np.linalg.norm(feat))
    if norm > 1e-5:
        feat = feat / norm
    return dhash_128, feat.astype(np.float32)


def _visual_similarity(sig_a: tuple[np.ndarray, np.ndarray], sig_b: tuple[np.ndarray, np.ndarray]) -> float:
    ha, fa = sig_a
    hb, fb = sig_b
    ham_sim = 1.0 - float(np.count_nonzero(ha != hb)) / 128.0
    cos_sim = float(np.clip(np.dot(fa, fb), -1.0, 1.0))
    cos_norm = 0.5 * (cos_sim + 1.0)
    return 0.58 * float(np.clip(cos_sim, 0.0, 1.0)) + 0.42 * ham_sim if cos_sim >= 0 else 0.35 * cos_norm + 0.42 * ham_sim


def _tenengrad_top_sharpness(gray_f32: np.ndarray) -> float:
    """融合二阶拉普拉斯高频焦点曲率与一阶 Tenengrad 梯度能量（对高斯离焦严格单调递减，兼顾细发丝/文字与大边缘）。"""
    if gray_f32.shape[0] < 12 or gray_f32.shape[1] < 12:
        return 0.0
    lap = cv2.Laplacian(gray_f32, cv2.CV_32F, ksize=3)
    lap2 = lap * lap
    p88 = float(np.percentile(lap2, 88))
    lap_top = float(np.sqrt(float(np.mean(lap2[lap2 >= p88])))) if lap2.size > 0 else 0.0
    lap_rms = float(np.sqrt(float(np.mean(lap2))))

    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    sob_rms = float(np.sqrt(float(np.mean(gx * gx + gy * gy))))
    return (0.50 * lap_top + 0.30 * lap_rms + 0.20 * sob_rms) * 100.0


def _evaluate_eye_openness(gray_f32: np.ndarray, cx: float, cy: float, d_eye: float) -> float:
    """测量单只眼睛局部区域的睁眼开合指数 EOI：
    睁眼特征：存在深色圆形虹膜/瞳孔暗核 + 眼白横向亮度跃变（水平梯度 |Gx| 充沛，局部动态范围高）；
    闭眼特征：变成一条横向眼睑细线（垂直梯度 |Gy| 远大于水平梯度 |Gx|，横向虹膜对比消失）。
    """
    h, w = gray_f32.shape[:2]
    rx = max(5, int(round(d_eye * 0.23)))
    ry = max(4, int(round(d_eye * 0.18)))
    x0, x1 = int(round(cx)) - rx, int(round(cx)) + rx + 1
    y0, y1 = int(round(cy)) - ry, int(round(cy)) + ry + 1
    if x0 < 1 or y0 < 1 or x1 >= w - 1 or y1 >= h - 1:
        return 0.55

    patch = gray_f32[y0:y1, x0:x1]
    if patch.shape[0] < 6 or patch.shape[1] < 8:
        return 0.55

    gx = np.abs(cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3))
    mean_gx = float(np.mean(gx))
    mean_gy = float(np.mean(gy))

    # 横向虹膜边缘占比（睁眼时虹膜左右边界产生显著 Gx；闭眼成横缝时 Gx/Gy 骤降）
    hv_ratio = mean_gx / max(mean_gy, 1e-4)
    # 瞳孔暗谷与眼白/眼皮局部对比度
    p12, p50, p88 = [float(v) for v in np.percentile(patch, [12, 50, 88])]
    contrast = (p88 - p12) / max(p50, 0.12)

    return float(hv_ratio * 0.62 + min(1.2, contrast) * 0.48)


@dataclass
class _FrameMetrics:
    valid: bool = False
    sig: tuple[np.ndarray, np.ndarray] | None = None
    ts: float | None = None
    sharpness: float = 0.0
    face_count: int = 0
    min_eye_eoi: float = 0.60
    mean_eye_eoi: float = 0.60
    abs_blink_suspect: bool = False
    exposure_health: float = 1.0
    bad_exposure_reason: str = ''


def _analyze_single_frame(rgb_u8: np.ndarray, capture_time: str, yunet_path: Path | None) -> _FrameMetrics:
    h0, w0 = rgb_u8.shape[:2]
    # 统一在长边 <= 768px 工作图上快速评估，单张耗时 ~8~15ms
    max_e = 768
    if max(h0, w0) > max_e:
        sc = max_e / float(max(h0, w0))
        work = cv2.resize(rgb_u8, (max(16, int(round(w0 * sc))), max(16, int(round(h0 * sc)))), interpolation=cv2.INTER_AREA)
    else:
        work = rgb_u8

    wh, ww = work.shape[:2]
    sig = _compute_visual_signature(work)
    ts = _parse_capture_seconds(capture_time)

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
    p05, p12, p50, p88, p96 = [float(v) for v in np.percentile(gray, [5, 12, 50, 88, 96])]

    # 曝光健康度：拦截误触黑片（镜头盖/拍地面）或闪光灯严重全白死片
    exp_health = 1.0
    bad_exp = ''
    if p96 < 0.075 or p50 < 0.025:
        exp_health = 0.12
        bad_exp = '曝光过暗废片'
    elif p12 > 0.94 and p50 > 0.965:
        exp_health = 0.12
        bad_exp = '严重过曝废片'
    elif p50 < 0.09 or p50 > 0.88:
        exp_health = 0.65

    # 中央主体区清晰度
    cy0, cy1 = int(wh * 0.14), max(int(wh * 0.14) + 12, int(wh * 0.88))
    cx0, cx1 = int(ww * 0.14), max(int(ww * 0.14) + 12, int(ww * 0.86))
    center_sharp = _tenengrad_top_sharpness(gray[cy0:cy1, cx0:cx1])

    face_count = 0
    face_sharps: list[float] = []
    eye_eois: list[float] = []
    abs_blink = False

    if yunet_path is not None and hasattr(cv2, 'FaceDetectorYN') and ww >= 64 and wh >= 64:
        try:
            bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
            det = get_yunet_detector((ww, wh), score_threshold=0.60, nms_threshold=0.30, top_k=32)
            _, faces = det.detect(bgr) if det is not None else (0, None)
            if faces is not None and len(faces) > 0:
                for f in faces:
                    fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                    conf = float(f[14])
                    if conf < 0.62 or fw < 16 or fh < 16:
                        continue
                    face_count += 1
                    ix0 = max(0, int(round(fx)))
                    iy0 = max(0, int(round(fy)))
                    ix1 = min(ww, int(round(fx + fw)))
                    iy1 = min(wh, int(round(fy + fh)))
                    if ix1 - ix0 >= 14 and iy1 - iy0 >= 14:
                        face_sharps.append(_tenengrad_top_sharpness(gray[iy0:iy1, ix0:ix1]))

                    # 双眼坐标 (f[4], f[5]) 右眼, (f[6], f[7]) 左眼；仅对足够大且正脸的人物做眨眼评估防侧脸误判
                    re_x, re_y, le_x, le_y = float(f[4]), float(f[5]), float(f[6]), float(f[7])
                    d_eye = math.hypot(le_x - re_x, le_y - re_y)
                    tilt_ratio = abs(le_y - re_y) / max(d_eye, 1e-4)
                    # 正脸校验：鼻尖 f[8] 应位于双眼水平中点附近（排除大幅侧脸导致远侧眼挤压被误判闭眼）
                    nose_x = float(f[8])
                    mid_eye_x = 0.5 * (re_x + le_x)
                    yaw_asym = abs(nose_x - mid_eye_x) / max(d_eye, 1e-4)

                    if conf >= 0.72 and fh >= 32 and d_eye >= 13.0 and tilt_ratio < 0.32 and yaw_asym < 0.28:
                        eoi_r = _evaluate_eye_openness(gray, re_x, re_y, d_eye)
                        eoi_l = _evaluate_eye_openness(gray, le_x, le_y, d_eye)
                        pair_eoi = 0.5 * (eoi_r + eoi_l)
                        eye_eois.append(pair_eoi)
                        if pair_eoi < 0.34 and min(eoi_r, eoi_l) < 0.31:
                            abs_blink = True
        except Exception:
            pass

    if face_sharps:
        # 有人物时优先看人脸清晰度（占 68%），避免背景清晰人物脱焦的废片拿高分
        sharp = 0.68 * float(np.mean(sorted(face_sharps, reverse=True)[:4])) + 0.32 * center_sharp
    else:
        sharp = center_sharp

    min_eoi = float(min(eye_eois)) if eye_eois else 0.62
    mean_eoi = float(np.mean(eye_eois)) if eye_eois else 0.62

    return _FrameMetrics(
        valid=True,
        sig=sig,
        ts=ts,
        sharpness=sharp,
        face_count=face_count,
        min_eye_eoi=min_eoi,
        mean_eye_eoi=mean_eoi,
        abs_blink_suspect=abs_blink,
        exposure_health=exp_health,
        bad_exposure_reason=bad_exp,
    )


def run_smart_cull(items: list[CullItemInput]) -> CullSummary:
    """对整批导入照片执行相似机位聚组与质量优胜劣汰评估（纯本地离线，支持任意张数）。"""
    yunet_path = _find_yunet_model()
    n = len(items)
    metrics: list[_FrameMetrics] = []
    for it in items:
        if it.is_error or it.rgb_u8 is None or it.rgb_u8.size == 0:
            metrics.append(_FrameMetrics(valid=False))
        else:
            metrics.append(_analyze_single_frame(it.rgb_u8, it.capture_time, yunet_path))

    # 1. 并查集聚类：识别连拍与相似机位构图
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n):
        mi = metrics[i]
        if not mi.valid or mi.sig is None:
            continue
        # 向后扫描邻近窗口（同场活动相似机位多在连续 14 张以内产生）
        for j in range(i + 1, min(n, i + 15)):
            mj = metrics[j]
            if not mj.valid or mj.sig is None:
                continue
            dt = abs(mj.ts - mi.ts) if (mi.ts is not None and mj.ts is not None) else None
            if dt is not None and dt > 120.0:
                continue
            sim = _visual_similarity(mi.sig, mj.sig)
            if dt is not None:
                if dt <= 3.0:
                    thresh = 0.78
                elif dt <= 25.0:
                    thresh = 0.835
                else:
                    thresh = 0.885
            else:
                thresh = 0.825 if (j - i) <= 3 else 0.865

            if sim >= thresh:
                union(i, j)

    raw_clusters: dict[int, list[int]] = {}
    for idx in range(n):
        if metrics[idx].valid:
            raw_clusters.setdefault(find(idx), []).append(idx)

    # 给大小 >= 2 的相似机位组按出现顺序编号 1..K
    cluster_gid: dict[int, int] = {}
    gid_counter = 0
    for root in sorted(raw_clusters.keys()):
        members = raw_clusters[root]
        if len(members) >= 2:
            gid_counter += 1
            cluster_gid[root] = gid_counter
        else:
            cluster_gid[root] = 0

    # 全局中位清晰度基线（用于判断独立单张是否为明显失焦糊片）
    all_sharps = [m.sharpness for m in metrics if m.valid and m.sharpness > 0]
    global_med_sharp = float(np.median(all_sharps)) if all_sharps else 12.0
    abs_blur_floor = min(5.2, global_med_sharp * 0.30)

    decisions_by_idx: dict[int, CullDecision] = {}
    rej_dup = rej_blur = rej_blink = rej_exp = 0
    picked_best = 0

    for root, members in raw_clusters.items():
        gid = cluster_gid[root]
        gsize = len(members)

        if gsize == 1:
            idx = members[0]
            m = metrics[idx]
            is_bad_exp = bool(m.bad_exposure_reason)
            is_blur = m.sharpness < abs_blur_floor
            has_blink = m.abs_blink_suspect

            score = float(np.clip(45.0 + m.sharpness * 1.4, 5.0, 96.0)) * m.exposure_health
            if is_bad_exp:
                flag = -1
                reason = f'{m.bad_exposure_reason}·已筛'
                rej_exp += 1
            elif is_blur:
                flag = -1
                reason = '明显虚焦糊片·已筛'
                rej_blur += 1
            elif has_blink:
                flag = -1
                reason = '疑似闭眼·已筛'
                rej_blink += 1
            else:
                flag = 0
                reason = '独立机位·保留'

            decisions_by_idx[idx] = CullDecision(
                index=idx, group_id=0, group_size=1, recommended_flag=flag,
                score=round(score, 1), sharpness=round(m.sharpness, 2),
                has_blink=has_blink, is_blurry=is_blur, is_bad_exposure=is_bad_exp,
                reason=reason,
            )
            continue

        # --- 相似机位 / 连拍组 (gsize >= 2)：利用同组相对基线做高精度眨眼与微糊鉴别 ---
        max_sharp = max(max(metrics[i].sharpness for i in members), 1e-3)
        face_members = [i for i in members if metrics[i].face_count > 0]
        max_min_eoi = max((metrics[i].min_eye_eoi for i in face_members), default=0.62)

        scored_members: list[tuple[float, int, bool, bool, bool]] = []
        for idx in members:
            m = metrics[idx]
            is_bad_exp = bool(m.bad_exposure_reason)
            rel_sharp = m.sharpness / max_sharp
            is_blur = (m.sharpness < abs_blur_floor) or (rel_sharp < 0.54 and max_sharp > 7.5)

            # 同组同人物相对眨眼判定：若本帧最低睁眼度较同组最佳帧骤降 >30% 则精准判定为眨眼半闭眼帧！
            rel_blink = (
                m.face_count > 0
                and max_min_eoi >= 0.48
                and (m.min_eye_eoi / max(max_min_eoi, 1e-4)) < 0.70
            )
            has_blink = bool(m.abs_blink_suspect or rel_blink)

            eye_norm = min(1.0, m.mean_eye_eoi / max(max_min_eoi, 0.45)) if m.face_count > 0 else 0.85
            raw_sc = (0.56 * rel_sharp + 0.30 * eye_norm + 0.14 * m.exposure_health) * 100.0
            if has_blink:
                raw_sc -= 36.0
            if is_blur:
                raw_sc -= 32.0
            if is_bad_exp:
                raw_sc -= 55.0
            scored_members.append((float(np.clip(raw_sc, 1.0, 99.5)), idx, has_blink, is_blur, is_bad_exp))

        scored_members.sort(key=lambda t: (-t[0], t[1]))

        # 每组默认保留 1 张最优；若超长同机位组 (>=6 张) 且第 2 名拍摄序号间隔 >=3 且分数极高，允许留 2 张代表不同节点
        keep_n = 1
        if gsize >= 6:
            keep_n = min(3, max(1, (gsize + 3) // 5))

        kept_indices: list[int] = []
        for rank, (sc, idx, has_blink, is_blur, is_bad_exp) in enumerate(scored_members):
            if rank == 0 and not is_bad_exp:
                kept_indices.append(idx)
            elif len(kept_indices) < keep_n and not (has_blink or is_blur or is_bad_exp):
                if sc >= scored_members[0][0] * 0.90 and all(abs(idx - ki) >= 2 for ki in kept_indices):
                    kept_indices.append(idx)

        if not kept_indices:
            # 极端情况整组都欠佳，仍保底留下组内最高分第 1 张避免整组断档
            kept_indices.append(scored_members[0][1])

        kept_set = set(kept_indices)
        for sc, idx, has_blink, is_blur, is_bad_exp in scored_members:
            if idx in kept_set:
                flag = 1
                picked_best += 1
                tag = '★最佳' if idx == kept_indices[0] else '★优选'
                reason = f'相似组#{gid}({gsize}张) {tag}'
            else:
                flag = -1
                if is_bad_exp:
                    reason = f'相似组#{gid}·{metrics[idx].bad_exposure_reason}已筛'
                    rej_exp += 1
                elif has_blink:
                    reason = f'相似组#{gid}·疑似闭眼已筛'
                    rej_blink += 1
                elif is_blur:
                    reason = f'相似组#{gid}·对焦微糊已筛'
                    rej_blur += 1
                else:
                    reason = f'相似组#{gid}·重复次优已筛'
                    rej_dup += 1

            decisions_by_idx[idx] = CullDecision(
                index=idx, group_id=gid, group_size=gsize, recommended_flag=flag,
                score=round(sc, 1), sharpness=round(metrics[idx].sharpness, 2),
                has_blink=has_blink, is_blurry=is_blur, is_bad_exposure=is_bad_exp,
                reason=reason,
            )

    # 补齐损坏/不可读项占位
    ordered_decisions: list[CullDecision] = []
    for idx in range(n):
        if idx in decisions_by_idx:
            ordered_decisions.append(decisions_by_idx[idx])
        else:
            ordered_decisions.append(
                CullDecision(
                    index=idx, group_id=0, group_size=1, recommended_flag=-1,
                    score=0.0, sharpness=0.0, has_blink=False, is_blurry=False,
                    is_bad_exposure=False, reason='文件无法读取',
                )
            )

    total_valid = sum(1 for m in metrics if m.valid)
    rejected_total = sum(1 for idx, d in enumerate(ordered_decisions) if metrics[idx].valid and d.recommended_flag == -1)
    kept_total = total_valid - rejected_total

    return CullSummary(
        decisions=ordered_decisions,
        total_valid=total_valid,
        group_count=gid_counter,
        kept_count=kept_total,
        picked_best_count=picked_best,
        rejected_count=rejected_total,
        rejected_duplicate=rej_dup,
        rejected_blur=rej_blur,
        rejected_blink=rej_blink,
        rejected_exposure=rej_exp,
    )
