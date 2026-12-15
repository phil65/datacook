"""The `datacook` GUI entry point (`application.main`)."""

import gc
import os
import subprocess
import sys

from prettyqt.utils import guithreadgc


MAIN = """
import gc
import sys
from prettyqt.qt import QtCore, QtWidgets
from prettyqt.utils import guithreadgc
from datacook.app import application
from datacook.app.settings import AppSettings

application.AppSettings.load = classmethod(lambda cls, path=None: AppSettings())
AppSettings.save = lambda self, path=None: None
qapp = QtWidgets.QApplication([])
seen = {}

def probe():
    seen["helper"] = guithreadgc.is_enabled()
    seen["automatic"] = gc.isenabled()
    seen["switch"] = sys.getswitchinterval()
    seen["frozen"] = gc.get_freeze_count() > 10_000  # the window, modules, classes
    for widget in QtWidgets.QApplication.topLevelWidgets():
        widget.close()
    qapp.quit()

QtCore.QTimer.singleShot(300, probe)
assert application.main(["datacook"]) == 0
assert seen == {"helper": True, "automatic": False, "switch": 0.001, "frozen": True}, seen
# workers may outlive exec(): collection stays on the GUI thread until the process exits
assert guithreadgc.is_enabled() and not gc.isenabled()
print("ok")
"""


def test_main_collects_garbage_on_the_gui_thread_only():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    result = subprocess.run(
        [sys.executable, "-c", MAIN], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "ok" in result.stdout


def test_app_tests_collect_on_the_gui_thread(qapp):
    """`tests/app/conftest.py` switches the app tests over like `main` does."""
    assert guithreadgc.is_enabled()
    assert not gc.isenabled()
