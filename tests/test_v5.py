"""v0.5 分组、保护、风格库及工作台集成。真实样片可选。"""
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as ET

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from event_grade import Reading, harmonize, plan
from pair_bank import PairBank, paired_files, learn
from smart_cull import _compute_visual_signature
from test_e2e_v2 import wait_until
import app


def check_rules(tmp):
    bank = PairBank.load()
    assert len(bank.x) == 104
    assert bank.predict(np.full(18, 80.), "unknown")[1] == 0
    sig = _compute_visual_signature(np.tile(np.arange(96,dtype=np.uint8)[None,:,None],(64,1,3)))
    f = Reading(sig, 1, tmp, "RAW", .45, (0,0), 0,0,False,4,.35,.1,
                False,.05,np.array([.2,.4,.5,0,.1]))
    base = dict(tags=[], exposure=0, highlights=-10, shadows=0, whites=0,
                temp=0, tint=0, is_theater_stage=False, venue="test")
    a = plan(base, f)
    assert a.recipe["exposure"] > .2 and not base["tags"]
    assert plan(base, f, people=False).recipe == base
    b = plan(base, replace(f, bright=.12, clipped=.08))
    assert b.level == 2 and b.recipe["highlights"] < -10 and b.recipe["exposure"] <= .09
    assert plan(base,replace(f,colored=True)).level == 2
    c = plan(dict(base,exposure=.3), f)
    pair = harmonize([(f,a),(replace(f,seconds=12),c)])
    assert pair[0].group == pair[1].group == 1
    assert pair[0].recipe["exposure"] > a.recipe["exposure"]
    for change in (dict(seconds=80),dict(seconds=None),dict(folder=tmp/"new"),
                   dict(colored=True),dict(chroma=(.25,0)),dict(source="内嵌 JPEG")):
        assert not harmonize([(f,a),(replace(f,**change),c)])[0].group
    for name in ("A001.NEF","A001.jpg","B002.NEF","B002.jpg","B002.jpeg","A001有水印.jpg"):
        (tmp/name).touch()
    assert len(paired_files(tmp)) == 1
    hall = dict(base, venue="lecture_hall", x_feat=bank.x[0], clarity=0, blacks=0, contrast=0,
                saturation=0, vibrance=0, hsl_hue=(0.,)*8, hsl_sat=(0.,)*8)
    meeting = replace(f, measured=np.array([.23,.43,.53,.13,.14]), skin=.48)
    original = plan(hall,meeting,bank,finish=False).recipe
    new = plan(hall,meeting,bank).recipe
    assert new["contrast"] > original["contrast"] and new["blacks"] < original["blacks"]
    assert new["exposure"] > original["exposure"] and new["hsl_hue"][0] < 0
    assert new["vibrance"] > original["vibrance"] and new["hsl_sat"][1] == 0
    assert plan(hall,replace(meeting,colored=True),bank).recipe["hsl_hue"][0] == 0
    backlit = replace(meeting,bright=.1)
    assert plan(hall,backlit,bank).recipe["exposure"] <= .09
    stage = dict(hall,is_theater_stage=True,venue="youth_theater")
    assert plan(stage,meeting,bank).recipe["hsl_sat"] == hall["hsl_sat"]
    assert plan(hall,replace(meeting,source="JPG"),bank).recipe["contrast"] == 0
    assert new['print_contrast']
    assert 'print_contrast' not in plan(hall,meeting,bank,print_contrast=False).recipe
    from color_pipeline import apply_print_contrast, apply_color_pipeline
    from edit_state import EditParams
    # Full range, neutrality, tiled rows, flat midtones and bypass.
    rng = np.random.default_rng(52)
    levels = np.tile(np.linspace(0,1,512,dtype=np.float32),(257,1))
    gray = np.repeat(levels[:,:,None],3,axis=2)
    out = apply_print_contrast(gray.copy(),1.25)
    assert np.isfinite(out).all() and out.min()==0 and out.max()==1
    assert np.max(abs(out[:,:,0]-out[:,:,2])) < 1e-6
    assert np.allclose(out[127],out[128])
    assert np.array_equal(apply_print_contrast(gray.copy(),0),gray)
    meeting_rgb = gray*.48+.14
    clear = apply_print_contrast(meeting_rgb.copy(),1)
    assert np.ptp(clear) > np.ptp(meeting_rgb) and clear.mean()>meeting_rgb.mean()
    tile=rng.random((65,71,3),dtype=np.float32)
    for params in [EditParams(auto_enabled=False),EditParams(basic_enabled=False),EditParams(strength=0)]:
        off = apply_color_pipeline(tile,params,auto_recipe={'print_contrast':False})
        with patch('color_pipeline.apply_print_contrast') as effect:
            on = apply_color_pipeline(tile,params,auto_recipe={'print_contrast':True})
            effect.assert_not_called()
        np.testing.assert_allclose(off,on,atol=1e-6,rtol=1e-6)
    print("rules OK")


def check_window(tmp):
    qt = app.makeapp()
    with patch("app.ProjectStore",return_value=app.ProjectStore(tmp/"session.json")):
        w = app.Window()
    try:
        w.show()
        dlg = app.Export(w,[])
        assert dlg.build_config().watermark_mode == 'none'
        assert dlg.wm_mode_cb.findData('custom_image') >= 0
        dlg.close()
        w.demo()
        if not w.photos:
            print("no NEF fixtures, skipping real photo checks")
            return
        wait_until(qt,lambda: not w._event_pending and not w.rendering)
        assert len(w.photos)==4 and all(p.decision for p in w.photos)
        for i,p in enumerate(w.photos):
            w.list.setCurrentRow(i)
            w._review(1 if i in (0,2) else 2)
        w.scope.setCurrentIndex(1)
        assert w.list.currentRow()==0
        w.step(1)
        assert w.list.currentRow()==2
        w.step(-1)
        assert w.list.currentRow()==0
        dlg = app.Export(w,w.photos)
        assert dlg.range.currentIndex()==3 and len(dlg.chosen)==2
        dlg.close()
        p=w.current()
        job=w._make_job(0,p)
        assert job.recipe is p.decision.recipe
        before=w._export_xmp(job)
        assert job.recipe['print_contrast']
        w.print_contrast.setChecked(False)
        assert 'print_contrast' not in w._make_job(0,p).recipe
        assert w._export_xmp(w._make_job(0,p))==before
        w.print_contrast.setChecked(True)
        ET.fromstring(before)
        w.proxy_mgr.clear()
        assert w._export_xmp(w._make_job(0,p))==before
        w.scope.setCurrentIndex(0)
        w._review(0)
        w.people.setChecked(False)
        assert p.review==-1 and p.params==job.params
        if len(paired_files(w.data)) >= 4:
            bank,n=learn(w.data,w.ref,lambda *_:None,threading.Event())
            bank.save(tmp/"bank.npz")
            assert 4 <= len(PairBank.load(tmp/"bank.npz").x) <= n
            print("learned",n)
        wait_until(qt,lambda: not w.rendering and not w.timer.isActive())
        print("window OK")
    finally:
        w.close()
        qt.processEvents()


if __name__=="__main__":
    with TemporaryDirectory() as folder:
        check_rules(Path(folder))
        check_window(Path(folder))
