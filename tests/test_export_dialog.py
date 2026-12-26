"""Exercise both buttons, including picker cancellation and a real six-file batch."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PIL import Image
import app
from test_e2e_v2 import wait_until


def run(tmp):
    qt = app.makeapp()
    with patch("app.ProjectStore", return_value=app.ProjectStore(tmp / "session.json")):
        win = app.Window()
    win.show()
    try:
        files = sorted((ROOT / "data/photos").rglob("*.NEF"))[:13]
        if len(files) != 13:
            files = [tmp / f"DSC_{i:04d}.jpg" for i in range(13)]
            for i, path in enumerate(files):
                Image.new("RGB", (720, 480), (70+i, 99, 140)).save(path)
        win.add(files)
        wait_until(qt, lambda: len(win.photos) == 13 and not win._event_pending, timeout=180)
        assert all(p.stage2_ready and not p.err for p in win.photos)
        for i, p in enumerate(win.photos):
            p.flag = 1 if i >= 7 else -1
        win.status()
        print("sources", [p.source for p in win.photos[7:]], flush=True)
        out = tmp / "export"
        out.mkdir()
        failures = []

        def operate():
            dlg = qt.activeModalWidget()
            try:
                assert isinstance(dlg, app.Export) and len(dlg.chosen) == 6
                for i in range(dlg.wm_mode_cb.count()):
                    dlg.wm_mode_cb.setCurrentIndex(i)
                    assert dlg.build_config().watermark_mode == dlg.wm_mode_cb.currentData()
                dlg.wm_mode_cb.setCurrentIndex(dlg.wm_mode_cb.findData("none"))
                dlg.raw.setChecked(True)
                assert dlg.build_config().mode == "sidecar"
                dlg.jpg.setChecked(True)
                dlg.prefix_edit.setText("test")
                with patch.object(dlg, "build_config", side_effect=ValueError("test")), \
                        patch.object(app.QMessageBox, "warning") as warning:
                    dlg.confirm.click()
                    warning.assert_called_once()
                    assert dlg.isVisible()
                dlg.confirm.click()
                assert dlg.isVisible() and dlg.prefix_edit.text() == "test"
                dlg.confirm.click()
                assert not dlg.isVisible()
            except BaseException as exc:
                failures.append(exc)
                if dlg:
                    dlg.reject()

        with patch.object(app.QFileDialog, "getExistingDirectory", side_effect=["", str(out)]) as picker, \
                patch.object(app.QMessageBox, "exec", return_value=0):
            assert win.save.isEnabled()
            app.QTimer.singleShot(0, operate)
            win.save.click()
            if failures:
                raise failures[0]
            assert picker.call_count == 2 and win.active
            wait_until(qt, lambda: not win.active, timeout=300)
        results = list(out.glob("*.jpg"))
        assert len(results) == 6, win.message.text()
        for p in results:
            assert 0 < p.stat().st_size < 5_000_000
            with Image.open(p) as im:
                im.verify()
        print("PASS", len(results), "JPGs", sorted(p.stat().st_size for p in results))
    finally:
        win.close()
        qt.processEvents()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        run(Path(folder))
