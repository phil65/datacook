"""No value changes or gets lost without a word: readers, writers, column types."""

import gzip
import json
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from datacook.engine import Session, parser, probe
from datacook.engine.ops import OpRecord, sources
from datacook.engine.ops.base import OpError


if TYPE_CHECKING:
    import pathlib


SNOWFLAKE = 1234567890123456789
"""An id as Discord and X use them: more digits than a 64-bit float holds."""


def compute(session: Session, record: OpRecord, *parents: Any) -> pd.DataFrame:
    """The step's frame, after checking that its code gives the same and is read back."""
    node = session.add(record, [parent.id for parent in parents])
    frame = session.materialize(node.id)
    code = session.code([node.id])
    namespace: dict[str, Any] = {}
    exec(code, namespace)
    pd.testing.assert_frame_equal(namespace["df"], frame)
    assert parser.parse(code, session.registry).records[-1] == record
    return frame


# --- JSON import --------------------------------------------------------------------------

REPLIES = [{"id": 1, "reply_to": None}, {"id": 2, "reply_to": SNOWFLAKE}, {"id": SNOWFLAKE}]


@pytest.mark.parametrize("lines", [False, True])
@pytest.mark.parametrize("backend", ["pyarrow", "numpy_nullable"])
def test_json_ids_keep_their_digits(
    session: Session, tmp_path: pathlib.Path, lines: bool, backend: str
) -> None:
    path = tmp_path / ("m.jsonl" if lines else "m.json")
    text = "\n".join(map(json.dumps, REPLIES)) if lines else json.dumps(REPLIES)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(OpError, match=f"'reply_to': {SNOWFLAKE} would become .*PyArrow"):
        session.materialize(
            session.add(
                sources.ReadJson.record(path=str(path), lines=lines, dtype_backend=backend)
            ).id
        )
    detected = probe.detected_params(probe.detect_json(path))
    assert detected["engine"] == "pyarrow"
    record = sources.ReadJson.record(path=str(path), dtype_backend=backend, **detected)
    frame = compute(session, record)
    assert frame["id"].tolist() == [1, 2, SNOWFLAKE]
    assert frame["reply_to"].isna().tolist() == [True, False, True]
    assert int(frame["reply_to"].iloc[1]) == SNOWFLAKE


@pytest.mark.parametrize(
    ("data", "orient"),
    [
        ({"id": [SNOWFLAKE, None]}, None),
        ({"id": {"a": SNOWFLAKE, "b": None}}, "columns"),
        ({"a": {"id": SNOWFLAKE}, "b": {"id": None}}, "index"),
        ({"columns": ["id"], "data": [[SNOWFLAKE], [None]]}, "split"),
    ],
)
def test_json_layouts_never_round_ids(
    session: Session, tmp_path: pathlib.Path, data: Any, orient: str | None
) -> None:
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    node = session.add(sources.ReadJson.record(path=str(path), orient=orient))
    with pytest.raises(OpError, match="would become"):
        session.materialize(node.id)


def test_json_numbers_a_float_holds_are_read_as_before(
    session: Session, tmp_path: pathlib.Path
) -> None:
    """Long numbers that are exact, or in columns without gaps, are no reason to refuse."""
    path = tmp_path / "ok.json"
    rows = [{"id": SNOWFLAKE, "ns": 1_700_000_000_000_000_000}, {"id": SNOWFLAKE + 1, "ns": None}]
    path.write_text(json.dumps(rows), encoding="utf-8")
    frame = compute(session, sources.ReadJson.record(path=str(path)))
    assert frame["id"].tolist() == [SNOWFLAKE, SNOWFLAKE + 1]
    assert int(frame["ns"].iloc[0]) == 1_700_000_000_000_000_000


def test_json_records_through_arrow_with_encoding_and_compression(
    session: Session, tmp_path: pathlib.Path
) -> None:
    rows = [{"name": "Łukasz", "id": None}, {"name": "Müller", "id": SNOWFLAKE}]
    text = json.dumps(rows, ensure_ascii=False)
    utf16 = tmp_path / "utf16.json"
    utf16.write_text(text, encoding="utf-16")
    zipped = tmp_path / "zipped.json.gz"
    zipped.write_bytes(gzip.compress(text.encode()))
    for record in (
        sources.ReadJson.record(path=str(utf16), engine="pyarrow", encoding="utf-16"),
        sources.ReadJson.record(path=str(zipped), engine="pyarrow"),
        sources.ReadJson.record(path=str(zipped), engine="pyarrow", compression="gzip"),
    ):
        result = compute(session, record)
        assert result["name"].tolist() == ["Łukasz", "Müller"]
        assert int(result["id"].iloc[1]) == SNOWFLAKE


def test_json_engine_is_proposed_for_long_ids_only(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "x.json"
    for rows, engine in (
        ([{"a": 1}, {"a": 1.2345678901234567890}], "ujson"),
        ([{"a": "1234567890123456789"}], "ujson"),
        ([{"a": 2**63 + 1}], "ujson"),  # more than Arrow's integers hold
        ([{"a": -SNOWFLAKE}], "pyarrow"),
    ):
        path.write_text(json.dumps(rows), encoding="utf-8")
        assert probe.detect_json(path).engine == engine, rows
