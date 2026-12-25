"""Fixtures for the app (Qt) tests: an AppController on a FakeSession, offscreen."""

import os
from typing import TYPE_CHECKING

import pandas as pd
from prettyqt.utils import guithreadgc
import pytest

from datacook.app.controllers import AppController
from datacook.app.settings import AppSettings
from datacook.app.testing import FakeSession


if TYPE_CHECKING:
    from collections.abc import Iterator


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def frame(n: int = 3, col: str = "a") -> pd.DataFrame:
    return pd.DataFrame({col: list(range(n))})


def drain(app: AppController) -> None:
    """Deliver everything queued in the bridge (GUI thread), until nothing is left."""
    for _ in range(20):
        if not app.bridge.pending():
            return
        app.bridge.flush()
    msg = "bridge does not settle"
    raise AssertionError(msg)


def check_invariant(app: AppController) -> None:
    """Memory policy: views hold full frames only of pinned nodes."""
    assert app.held_ids() <= app.pins.pinned_ids()


@pytest.fixture(scope="package", autouse=True)
def gui_thread_gc(qapp) -> Iterator[None]:
    """Cyclic gc only on the GUI thread, like `application.main` sets it up.

    An automatic collection on a worker (the agent client's asyncio thread, executors)
    frees Qt objects of closed windows of earlier tests off the GUI thread and crashes the
    process (seen in `test_agentchat.py`). Ends with the app tests: the engine tests have
    no event loop to run the collections.
    """
    guithreadgc.enable()
    yield
    guithreadgc.disable()


@pytest.fixture
def fake() -> FakeSession:
    return FakeSession()


@pytest.fixture
def app(qapp, fake: FakeSession) -> Iterator[AppController]:
    controller = AppController(fake, AppSettings(selection_debounce_ms=0, preview_rows=10))
    yield controller
    controller.close()
    assert fake.pin_counts() == {}


@pytest.fixture(autouse=True)
def no_modal_close_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsaved changes and forms are discarded without a modal question."""
    from datacook.app.controllers.project import ProjectController
    from datacook.app.docks.params import ParamsPanel

    monkeypatch.setattr(ParamsPanel, "_confirm_back", lambda _self: True)
    monkeypatch.setattr(ProjectController, "_ask_save_changes", lambda _self: "discard")
    monkeypatch.setattr(ProjectController, "_confirm_discard", lambda _self: True)
