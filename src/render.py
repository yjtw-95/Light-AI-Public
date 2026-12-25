"""渲染与侧车总管线：
- 完整保留第一轮 v0.1 接口（DEFAULT, grading, render, xmp, jpeg, export_one）确保既有测试 100% 兼容不回归；
- 新增第二轮统一 float32 线性调色 + Upright 自动透视裁切 + 8 通道 HSL + PCHIP 曲线 + 导向滤波智能蒙版渲染器与完整 CRS XMP 侧车生成器。
"""
from __future__ import annotations
import hashlib, io, shutil
from pathlib import Path
from xml.etree import ElementTree as ET
import cv2
import numpy as np
from PIL import Image

from model import *
from edit_state import EditParams, HSL_CHANNELS, PhotoMeta, UprightEstimate
from color_pipeline import (
    SRGB_PROFILE_BYTES,
    apply_color_pipeline,
    decode_linear_photo,
    fast_content_key,
    iso_default_denoise,
    linear_to_srgb_u8,
)
from auto_campus import compute_campus_auto
from geometry import apply_geometry, detect_upright

# ==================== 第一轮兼容接口（供 tests/smoke.py 与 tests/evaluate.py 调用） ====================
# strength, exposure (hundredths), contrast, highlights, shadows, warmth, saturation
DEFAULT = (100, 0, 0, 0, 0, 0, 0)


def grading(ref, x, mode, values):
    if x is None:
        raise ValueError('x feature required')
    scene, tone, tint, sat, params = ref.fit(x, mode)
    strength, ev, contrast, high, low, temp, color = values
    m = strength / 100
    grid = np.linspace(0, 1, 65536)
    px = np.r_[0, x[:9], 1]
    py = np.r_[0, tone, 1]
    keep = np.r_[True, (np.diff(px)[:9] > .005) & (px[1:-1] < .995), True]
    mapped = np.interp(grid, px[keep], py[keep])
    y = grid + m * (mapped - grid)
    y *= 2 ** (ev / 220)
    y += contrast / 100 * (y - .45) * np.clip(3 * y * (1 - y), 0, 1)
    y += low / 100 * .20 * np.minimum(1, y * 8) * np.exp(-((y - .23) / .25) ** 2)
    y += high / 100 * .20 * np.clip((y - .4) / .5, 0, 1) * np.clip((1 - y) * 9, 0, 1)
    y = np.maximum.accumulate(np.clip(y, 0, 1))
    gain = np.clip(y / np.maximum(grid, .003), .2, 4.5).astype('float32')
    color_gain = np.clip(1 + 2 * tint * m + np.array([1, .09, -1]) * temp * .0024, .65, 1.4)
    return gain, color_gain.astype('float32'), np.float32(max(0, 1 + (sat - 1) * m + color * .01))


def render(a, recipe):
    gain, white, saturation = recipe
    out = np.empty((*a.shape[:2], 3), dtype=np.uint8)
    for start in range(0, len(a), 192):
        tile = a[start:start + 192].astype('float32')
        if a.dtype == np.uint16:
            tile *= np.float32(1 / 257)
        y = (tile[:, :, 0] * .25 + tile[:, :, 1] * .65 + tile[:, :, 2] * .10)
        idx = np.minimum(y * 257, 65535).astype('int32')
        tile -= y[..., None]
        tile *= saturation
        tile += y[..., None]
        tile *= gain[idx, None]
        tile *= white
        out[start:start + 192] = np.clip(tile + .5, 0, 255)
    return Image.fromarray(out)


def xmp(ref, x, mode, values):
    params = ref.fit(x, mode)[4] * values[0] / 100
    params[:4] += np.array([values[1] / 100, *values[2:5]])
    params[7] += values[-1]
    fields = {'Version': '16.0', 'ProcessVersion': '15.4', 'HasSettings': 'True', 'WhiteBalance': 'As Shot'}
    for i, key in enumerate(KEYS):
        fields[key] = ('%+.2f' % np.clip(params[i], -5, 5) if not i else '%+d' % round(np.clip(params[i], -100, 100)))
    ns = ['adobe:ns:meta/', 'http://www.w3.org/1999/02/22-rdf-syntax-ns#', 'http://ns.adobe.com/camera-raw-settings/1.0/']
    for short, uri in zip(['x', 'rdf', 'crs'], ns):
        ET.register_namespace(short, uri)
    root = ET.Element('{%s}xmpmeta' % ns[0])
    rdf = ET.SubElement(root, '{%s}RDF' % ns[1])
    d = ET.SubElement(rdf, '{%s}Description' % ns[1], {'{%s}about' % ns[1]: ''})
    for k, v in fields.items():
        d.set('{%s}%s' % (ns[2], k), v)
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def jpeg(im, limit=4950000):
    from exporter import ExportConfig, encode_target_jpeg
    cfg = ExportConfig(mode='jpg', target_preset='5mb', max_bytes=int(limit), min_target_bytes=int(limit * 0.84))
    data, _ = encode_target_jpeg(np.asarray(im, dtype=np.uint8), cfg, srgb_icc=SRGB)
    return data


def export_one(path, folder, ref, x, mode, values, sidecar, diag_out=None):
    path = Path(path)
    folder = Path(folder)
    if sidecar and path.suffix.lower() != '.nef':
        raise ValueError('精修模式仅支持 NEF')
    if x is None:
        x = describe(read_photo(path, True)[0])
    if sidecar:
        data = xmp(ref, x, mode, values)
        source = 'NEF'
    else:
        full, source, diag = read_photo_diag(path, False)
        if diag_out is not None:
            diag_out.append(diag)
        data = jpeg(render(full, grading(ref, x, mode, values)))
    i = 0
    while True:
        stem = path.stem + ('_' + str(i) if i else '')
        target = folder / (stem + ('.xmp' if sidecar else '.jpg'))
        raw = folder / (stem + '.NEF')
        if not target.exists() and (not sidecar or not raw.exists()):
            break
        i += 1
    created = []
    try:
        if sidecar:
            with path.open('rb') as f, raw.open('xb') as g:
                created.append(raw)
                shutil.copyfileobj(f, g)
        with target.open('xb') as f:
            created.append(target)
            f.write(data)
    except Exception:
        for f in created:
            f.unlink(missing_ok=True)
        raise
    return target, source


# ==================== 第二轮全功能渲染与侧车管线 ====================

def _geometry_cache_token(base_key: str, params: EditParams) -> str:
    if not params.has_geometry():
        return base_key
    sig = (
        f'{params.upright_mode}:{params.rotate:.2f}:{params.persp_v:.1f}:{params.persp_h:.1f}:'
        f'{params.persp_scale:.1f}:{int(params.constrain_crop)}:{params.lens_distortion:.1f}:'
        f'{params.crop_aspect}:{params.crop_box}'
    )
    h = hashlib.sha1(sig.encode('utf-8')).hexdigest()[:8]
    return f'{base_key}_{h}' if base_key else h


def resolve_upright_for_entry(entry, mode: str) -> UprightEstimate:
    if mode == 'off':
        return UprightEstimate(applied_mode='off', status_msg='')
    cached = entry.upright_cache.get(mode)
    if cached is not None:
        return cached
    srgb_u8 = linear_to_srgb_u8(entry.lin_f32)
    est = detect_upright(srgb_u8, mode=mode)
    entry.upright_cache[mode] = est
    return est


def render_proxy_photo(
    entry,
    params: EditParams,
    show_mask_overlay: bool = False,
    selected_mask_id: str = '',
    omit_user_crop: bool = False,
    recipe: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, UprightEstimate]:
    """在缓存的 1680px float32 线性代理图上实时渲染修后画面。
    当 omit_user_crop=True 时（交互式调整构图裁切框模式），保留透视/旋转拉正但暂不裁掉用户 crop_box，以便在全画幅上自由拖动裁切框。
    返回 (after_srgb_u8, warped_before_srgb_u8, upright_estimate)。
    """
    upright_est = (
        resolve_upright_for_entry(entry, params.upright_mode)
        if (params.geo_enabled and params.upright_mode != 'off')
        else UprightEstimate(applied_mode='off', status_msg='')
    )

    geo_params = (
        params.with_updates(crop_box=(0.0, 0.0, 1.0, 1.0), crop_aspect='original')
        if omit_user_crop else params
    )
    warped_lin = apply_geometry(entry.lin_f32, geo_params, upright=upright_est)
    is_copied = warped_lin is not entry.lin_f32
    before_u8 = linear_to_srgb_u8(warped_lin) if is_copied else entry.base_srgb_u8

    mask_fn = None
    if params.has_active_masks():
        from masking import apply_local_masks
        mask_fn = apply_local_masks

    ckey = _geometry_cache_token(entry.content_key, geo_params)
    active_ar = recipe if recipe is not None else entry.recipe_for(params.venue_hint) if hasattr(entry, 'recipe_for') else entry.auto_recipe
    srgb_f32 = apply_color_pipeline(
        warped_lin,
        params,
        auto_recipe=active_ar,
        meta=entry.meta,
        content_key=ckey,
        mask_fn=mask_fn,
        skip_auto_denoise=True,
        in_place=is_copied,
        fast_preview=True,
    )
    after_u8 = (np.clip(srgb_f32, np.float32(0.0), np.float32(1.0)) * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)

    if show_mask_overlay and params.masks_enabled and selected_mask_id:
        target_layer = next((m for m in params.masks if m.id == selected_mask_id), None)
        if target_layer is not None:
            from masking import compute_layer_mask, render_mask_overlay
            m_arr = compute_layer_mask(srgb_f32, target_layer, content_key=ckey)
            after_u8 = render_mask_overlay(after_u8, m_arr)

    return after_u8, before_u8, upright_est


def render_full_photo_for_export(job, ref: Reference, diag_out: list | None = None) -> tuple[np.ndarray, str, PhotoMeta]:
    """全分辨率高精度 float32 线性渲染回调（严格释放大型中间张量，保障多并发导出低内存峰值）。"""
    lin_full, source, diag, meta, _ = decode_linear_photo(job.path, small=False)
    if diag_out is not None:
        diag_out.append(diag)

    h_f, w_f = lin_full.shape[:2]
    scale = min(1.0, 960.0 / max(1, max(h_f, w_f)))
    small_for_auto = (
        cv2.resize(lin_full, (max(32, round(w_f * scale)), max(32, round(h_f * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0 else lin_full
    )
    params: EditParams = job.params
    auto_recipe = getattr(job, 'recipe', None)
    if auto_recipe is None:
        auto_recipe = compute_campus_auto(
            small_for_auto, ref, meta=meta, scene_mode=0, source=source, venue_hint=params.venue_hint
        )
    upright_est = None
    if params.geo_enabled and params.upright_mode != 'off':
        upright_est = detect_upright(linear_to_srgb_u8(small_for_auto), mode=params.upright_mode)
    if small_for_auto is not lin_full:
        del small_for_auto

    warped_lin = apply_geometry(lin_full, params, upright=upright_est)
    del lin_full

    mask_fn = None
    if params.has_active_masks():
        from masking import apply_local_masks
        mask_fn = apply_local_masks

    ckey = _geometry_cache_token(fast_content_key(job.path), params)
    srgb_f32 = apply_color_pipeline(
        warped_lin,
        params,
        auto_recipe=auto_recipe,
        meta=meta,
        content_key=ckey,
        mask_fn=mask_fn,
        skip_auto_denoise=False,
        in_place=True,
        fast_preview=False,
    )
    del warped_lin
    np.clip(srgb_f32, 0.0, 1.0, out=srgb_f32)
    srgb_f32 *= np.float32(255.0)
    srgb_f32 += np.float32(0.5)
    rgb_u8 = srgb_f32.astype(np.uint8)
    del srgb_f32
    return rgb_u8, source, meta


def build_rich_xmp(
    params: EditParams, auto_recipe: dict | None = None, meta: PhotoMeta | None = None,
    *, full_wh: tuple[int, int] | None = None, camera_gains: tuple[float, float] | None = None,
) -> bytes:
    """生成对齐 Lightroom Classic / Camera Raw 的增强型 XMP 侧车（含基础光影、降噪、24 项 HSL、点曲线与透视参数）。"""
    m = (params.strength / 100.0) if (params.auto_enabled and auto_recipe) else 0.0
    ar = auto_recipe if (params.auto_enabled and auto_recipe) else {}
    b_on = 1.0 if params.basic_enabled else 0.0

    ev = b_on * (params.exposure + m * float(ar.get('exposure', 0.0)))
    contrast = b_on * (params.contrast + m * float(ar.get('contrast', 0.0)))
    highlights = b_on * (params.highlights + m * float(ar.get('highlights', 0.0)))
    shadows = b_on * (params.shadows + m * float(ar.get('shadows', 0.0)))
    whites = b_on * (params.whites + m * float(ar.get('whites', 0.0)))
    blacks = b_on * (params.blacks + m * float(ar.get('blacks', 0.0)))
    clarity = b_on * (params.clarity + m * float(ar.get('clarity', 0.0)))
    dehaze = b_on * (params.dehaze + m * float(ar.get('dehaze', 0.0)))
    vibrance = b_on * (params.vibrance + m * float(ar.get('vibrance', 0.0)))
    saturation = b_on * (params.saturation + m * float(ar.get('saturation', 0.0)))
    tint_shift = b_on * (params.tint + m * float(ar.get('tint', 0.0)))

    auto_lnr, auto_cnr = iso_default_denoise(meta.iso if meta else 200)
    lnr = b_on * (auto_lnr if params.luma_nr < 0 else params.luma_nr)
    cnr = b_on * (auto_cnr if params.color_nr < 0 else params.color_nr)
    if getattr(params, 'smart_denoise', False):
        lnr = max(lnr, 42.0)
        cnr = max(cnr, 52.0)

    fields = {
        'Version': '16.0',
        'ProcessVersion': '15.4',
        'HasSettings': 'True',
        'WhiteBalance': 'As Shot',
        'IncrementalTemperature': '%+d' % round(float(np.clip(b_on * (params.temp + m * float(ar.get('temp', 0.0))), -100, 100))),
        'IncrementalTint': '%+d' % round(float(np.clip(tint_shift, -100, 100))),
        'Exposure2012': '%+.2f' % float(np.clip(ev, -5.0, 5.0)),
        'Contrast2012': '%+d' % round(float(np.clip(contrast, -100, 100))),
        'Highlights2012': '%+d' % round(float(np.clip(highlights, -100, 100))),
        'Shadows2012': '%+d' % round(float(np.clip(shadows, -100, 100))),
        'Whites2012': '%+d' % round(float(np.clip(whites, -100, 100))),
        'Blacks2012': '%+d' % round(float(np.clip(blacks, -100, 100))),
        'Texture': '+0',
        'Clarity2012': '%+d' % round(float(np.clip(clarity, -100, 100))),
        'Dehaze': '%+d' % round(float(np.clip(dehaze, -100, 100))),
        'Vibrance': '%+d' % round(float(np.clip(vibrance, -100, 100))),
        'Saturation': '%+d' % round(float(np.clip(saturation, -100, 100))),
        'LuminanceSmoothing': '%d' % round(float(np.clip(lnr, 0, 100))),
        'ColorNoiseReduction': '%d' % round(float(np.clip(cnr, 0, 100))),
    }

    # NEF 使用绝对色温与色调。As Shot 与 IncrementalTemperature 混用时，
    # LrC 可能忽略应用内的白平衡调整。其他机型沿用原有写法。
    if meta and meta.model.strip().upper() in ('NIKON Z50_2', 'NIKON Z50II', 'NIKON Z50 II'):
        from nikon import z50_white_balance
        fields['CameraProfile'] = 'Adobe Standard'
        temp_shift = b_on * (params.temp + m * float(ar.get('temp', 0.0)))
        wb = z50_white_balance(camera_gains, temp_shift, tint_shift)
        if wb is not None:
            del fields['IncrementalTemperature'], fields['IncrementalTint']
            if max(abs(temp_shift), abs(tint_shift)) > 0.05:
                fields.update(WhiteBalance='Custom', Temperature=str(wb[0]), Tint=f'{wb[1]:+d}')

    lrc_hsl_names = ('Red', 'Orange', 'Yellow', 'Green', 'Aqua', 'Blue', 'Purple', 'Magenta')
    auto_hhue = ar.get('hsl_hue', (0.0,) * 8) if (b_on and m > 1e-3) else (0.0,) * 8
    auto_hsat = ar.get('hsl_sat', (0.0,) * 8) if (b_on and m > 1e-3) else (0.0,) * 8
    auto_hlum = ar.get('hsl_lum', (0.0,) * 8) if (b_on and m > 1e-3) else (0.0,) * 8
    for idx, cname in enumerate(lrc_hsl_names):
        hv = (params.hsl_hue[idx] if params.hsl_enabled else 0.0) + m * float(auto_hhue[idx])
        sv = (params.hsl_sat[idx] if params.hsl_enabled else 0.0) + m * float(auto_hsat[idx])
        lv = (params.hsl_lum[idx] if params.hsl_enabled else 0.0) + m * float(auto_hlum[idx])
        fields[f'HueAdjustment{cname}'] = '%+d' % round(float(np.clip(hv, -100, 100)))
        fields[f'SaturationAdjustment{cname}'] = '%+d' % round(float(np.clip(sv, -100, 100)))
        fields[f'LuminanceAdjustment{cname}'] = '%+d' % round(float(np.clip(lv, -100, 100)))

    upright_map = {'off': '0', 'auto': '1', 'full': '2', 'level': '3', 'vertical': '4'}
    if params.geo_enabled:
        fields['PerspectiveUpright'] = upright_map.get(params.upright_mode, '0')
        fields['PerspectiveRotate'] = '%.2f' % float(np.clip(params.rotate, -15.0, 15.0))
        fields['PerspectiveVertical'] = '%d' % round(float(np.clip(params.persp_v, -100, 100)))
        fields['PerspectiveHorizontal'] = '%d' % round(float(np.clip(params.persp_h, -100, 100)))
        fields['PerspectiveScale'] = '%d' % round(float(np.clip(params.persp_scale, 60, 150)))
        fields['CropConstrainToWarp'] = '1' if params.constrain_crop else '0'

    # 用转正后的图像尺寸适配固定比例。LrC 自行处理 Upright 和防黑边。
    fields['HasCrop'] = 'False'
    if params.geo_enabled:
        left, top, right, bottom = params.crop_box
        if full_wh and min(full_wh) > 0:
            from geometry import compute_valid_crop_rect
            w, h = full_wh
            x0, y0, x1, y1 = compute_valid_crop_rect(
                w, h, np.eye(3), False, params.crop_aspect, params.crop_box
            )
            left, top = max(0.0, x0 / w), max(0.0, y0 / h)
            right, bottom = min(1.0, x1 / w), min(1.0, y1 / h)
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError('裁切框超出画面，请重置裁切后重试')
        if max(left, top, 1 - right, 1 - bottom) > 1e-6:
            fields.update(HasCrop='True', CropLeft=f'{left:.8f}', CropTop=f'{top:.8f}',
                          CropRight=f'{right:.8f}', CropBottom=f'{bottom:.8f}', CropAngle='0')

    fields['ToneCurveName2012'] = 'Custom' if params.has_curve() else 'Linear'

    ns = ['adobe:ns:meta/', 'http://www.w3.org/1999/02/22-rdf-syntax-ns#', 'http://ns.adobe.com/camera-raw-settings/1.0/']
    for short, uri in zip(['x', 'rdf', 'crs'], ns):
        ET.register_namespace(short, uri)
    root = ET.Element('{%s}xmpmeta' % ns[0])
    rdf = ET.SubElement(root, '{%s}RDF' % ns[1])
    desc = ET.SubElement(rdf, '{%s}Description' % ns[1], {'{%s}about' % ns[1]: ''})
    for k, v in fields.items():
        desc.set('{%s}%s' % (ns[2], k), v)

    # 写入四条 PV2012 点曲线（0..255 坐标）
    curve_tags = [
        ('ToneCurvePV2012', params.curve_rgb if params.curve_enabled else ((0.0, 0.0), (1.0, 1.0))),
        ('ToneCurvePV2012Red', params.curve_r if params.curve_enabled else ((0.0, 0.0), (1.0, 1.0))),
        ('ToneCurvePV2012Green', params.curve_g if params.curve_enabled else ((0.0, 0.0), (1.0, 1.0))),
        ('ToneCurvePV2012Blue', params.curve_b if params.curve_enabled else ((0.0, 0.0), (1.0, 1.0))),
    ]
    for tag_name, pts in curve_tags:
        c_el = ET.SubElement(desc, '{%s}%s' % (ns[2], tag_name))
        seq_el = ET.SubElement(c_el, '{%s}Seq' % ns[1])
        for px, py in pts:
            li = ET.SubElement(seq_el, '{%s}li' % ns[1])
            li.text = f'{round(float(px) * 255)}, {round(float(py) * 255)}'

    return ET.tostring(root, encoding='utf-8', xml_declaration=True)
