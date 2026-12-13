"""Frames handed to another process: exact, independent, nothing left behind."""

import subprocess
import sys
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from datacook import frameshare


if TYPE_CHECKING:
    import pathlib


def _frame(n: int = 1000) -> pd.DataFrame:
    frame = pd.DataFrame({
        "i": range(n),
        "f": np.linspace(0, 1, n),
        "s": ["ä", None] * (n // 2),
        "t": pd.date_range("2024-01-01", periods=n, freq="min", tz="UTC"),
    }).convert_dtypes(dtype_backend="pyarrow")
    frame["numpy"] = np.arange(n, dtype="float32")
    frame["category"] = pd.Categorical(["x", "y"] * (n // 2), categories=["y", "x"], ordered=True)
    frame["objects"] = pd.Series([{"a": 1}] * n, dtype=object)
    frame["masked"] = pd.array([1, None] * (n // 2), dtype="Int64")
    return frame.set_index("t")


@pytest.fixture
def share(tmp_path: pathlib.Path):
    result = frameshare.FrameShare([tmp_path])
    yield result
    result.close()
    assert list(tmp_path.iterdir()) == []


def test_round_trip_is_exact(share) -> None:
    frame = _frame()
    loaded = frameshare.load(share.dump(frame))
    pd.testing.assert_frame_equal(loaded, frame)
    assert loaded.dtypes.to_dict() == frame.dtypes.to_dict()


@pytest.mark.parametrize("frame", [pd.DataFrame(), _frame().head(0), _frame()[["i"]]])
def test_small_and_empty_frames(share, frame) -> None:
    pd.testing.assert_frame_equal(frameshare.load(share.dump(frame)), frame)


def test_the_loaded_frame_is_writable_and_independent(share) -> None:
    frame = _frame()
    loaded = frameshare.load(share.dump(frame))
    loaded.loc[loaded.index[0], "numpy"] = -1.0
    loaded.iloc[0, loaded.columns.get_loc("i")] = -1
    assert loaded["numpy"].iloc[0] == loaded["i"].iloc[0] == -1
    pd.testing.assert_frame_equal(frame, _frame())


def test_a_slice_does_not_carry_its_parent(share) -> None:
    path = share.dump(_frame(100_000).head(10))
    assert path.stat().st_size < 50_000


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps mapped files")
def test_the_file_is_gone_after_loading(share) -> None:
    path = share.dump(_frame())
    loaded = frameshare.load(path)
    assert not path.exists()
    pd.testing.assert_frame_equal(loaded, _frame())  # still mapped


def test_other_process(share) -> None:
    path = share.dump(_frame())
    code = f"from datacook.frameshare import load; print(load({str(path)!r})['i'].sum())"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == str(sum(range(1000)))


def test_closing_while_writing_leaves_nothing(tmp_path, monkeypatch) -> None:
    share = frameshare.FrameShare([tmp_path])
    directory = frameshare.FrameShare._directory

    def close_meanwhile(self, size):
        result = directory(self, size)
        self.close()
        result.mkdir()  # as if `close()` had failed to delete it
        return result

    monkeypatch.setattr(frameshare.FrameShare, "_directory", close_meanwhile)
    with pytest.raises(RuntimeError, match="closed"):
        share.dump(_frame())
    assert list(tmp_path.iterdir()) == []


def test_the_next_table_replaces_what_is_left_of_the_last(share) -> None:
    first = share.dump(_frame())
    second = share.dump(_frame())
    assert not first.exists()
    assert second.exists()


def test_falls_back_to_the_next_directory(tmp_path, monkeypatch) -> None:
    small, big = tmp_path / "small", tmp_path / "big"
    small.mkdir()
    big.mkdir()
    usage = frameshare.shutil.disk_usage(tmp_path)
    monkeypatch.setattr(
        frameshare.shutil, "disk_usage", lambda p: usage._replace(free=10 if p == small else 10**9)
    )
    share = frameshare.FrameShare([tmp_path / "missing", small, big])
    assert share.dump(_frame()).is_relative_to(big)
    with pytest.raises(OSError, match="No space"):
        frameshare.FrameShare([small]).dump(_frame())
    share.close()
    with pytest.raises(RuntimeError, match="closed"):
        share.dump(_frame())
