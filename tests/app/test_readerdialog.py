"""Tests for `ParamsForm` and the upgraded `ReaderDialog` (dropdowns, sniffing, preview)."""

import gzip
import pathlib
import sqlite3
import threading
from typing import TYPE_CHECKING

import pandas as pd
from prettyqt.custom_widgets.pydanticform import (
    ChoiceEditor,
    MultiChoiceEditor,
    NullableSpinBox,
    StringListEditor,
)
from prettyqt.qt import QtWidgets
import pytest

from datacook import i18n
from datacook.app.controllers import AppController
from datacook.app.controllers.project import ProjectController, _WriterParamsDialog
from datacook.app.settings import AppSettings
from datacook.app.widgets import readerdialog
from datacook.app.widgets.columnchooser import form_factories
from datacook.app.widgets.paramsform import (
    FileColumnsEditor,
    HeaderRowEditor,
    NullableJsonEditor,
    ParamsForm,
    SheetEditor,
)
from datacook.app.widgets.readerdialog import ReaderDialog
from datacook.app.widgets.sampledialog import SampleDatasetDialog
from datacook.engine import probe
from datacook.engine.formats import WriteCsv, WriteJson
from datacook.engine.ops import dates, sources, stats
from datacook.engine.ops.base import MORE_OPTIONS
from tests.app.conftest import drain


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def real_app(qapp) -> Iterator[AppController]:
    settings = AppSettings(selection_debounce_ms=0, preview_debounce_ms=0, preview_rows=5)
    controller = AppController(settings=settings)
    yield controller
    controller.close()


def test_params_form_unwraps_type_aliases(qtbot) -> None:
    """PEP 695 `type X = Literal[...]` renders as ChoiceEditor / MultiChoiceEditor."""
    factories = form_factories(lambda _i: [])
    corr_form = ParamsForm(
        stats.Correlation.Params,
        debounce_ms=0,
        widget_factories=factories,
        translate=i18n.translate,
    )
    qtbot.addWidget(corr_form)
    assert isinstance(corr_form.get_editor("method"), ChoiceEditor)

    parts_form = ParamsForm(
        dates.DatetimeParts.Params,
        debounce_ms=0,
        widget_factories=factories,
        translate=i18n.translate,
    )
    qtbot.addWidget(parts_form)
    assert isinstance(parts_form.get_editor("parts"), MultiChoiceEditor)

    pq_form = ParamsForm(
        sources.ReadParquet.Params,
        debounce_ms=0,
        widget_factories=factories,
        translate=i18n.translate,
    )
    qtbot.addWidget(pq_form)
    assert isinstance(pq_form.get_editor("dtype_backend"), ChoiceEditor)


def test_read_csv_widgets_and_values(qtbot) -> None:
    form = ParamsForm(
        sources.ReadCsv.Params,
        debounce_ms=0,
        widget_factories=form_factories(lambda _i: []),
        translate=i18n.translate,
    )
    qtbot.addWidget(form)
    assert isinstance(form.get_editor("sep"), ChoiceEditor)
    assert isinstance(form.get_editor("decimal"), ChoiceEditor)
    assert isinstance(form.get_editor("encoding"), ChoiceEditor)
    assert isinstance(form.get_editor("header"), HeaderRowEditor)
    assert isinstance(form.get_editor("skiprows"), NullableSpinBox)
    assert isinstance(form.get_editor("dtype_backend"), ChoiceEditor)
    assert isinstance(form.get_editor("thousands"), ChoiceEditor)
    assert isinstance(form.get_editor("nrows"), NullableSpinBox)
    assert isinstance(form.get_editor("usecols"), StringListEditor)
    assert isinstance(form.get_editor("on_bad_lines"), ChoiceEditor)
    assert [section.get_modified_count() for section in form.sections()] == [0]
    assert not form.get_section(MORE_OPTIONS).is_expanded()

    # the spin boxes' minimum is None ("None" / "No limit"), as is an empty list
    skiprows = form.get_editor("skiprows")
    assert isinstance(skiprows, NullableSpinBox)
    assert skiprows.minimum() == 0
    assert skiprows.get_value() is None
    form.set_raw_value({"path": "x.csv", "usecols": ["a"]})
    form.get_editor("usecols").set_value([])
    assert form.get_raw_value()["usecols"] is None

    # Custom encoding typed into editable dropdown; empty text is the None choice
    enc_editor = form.get_editor("encoding")
    assert isinstance(enc_editor, ChoiceEditor)
    enc_editor.setEditText("cp1250")
    assert enc_editor.get_value() == "cp1250"
    enc_editor.setEditText("")
    params = form.get_value()
    assert params is not None
    assert params.encoding is None
    form.get_editor("sep").setEditText("")
    params = form.get_value()
    assert params is not None
    assert params.sep is None

    # Header editor cycles between infer, None, and custom row int
    header_editor = form.get_editor("header")
    assert isinstance(header_editor, HeaderRowEditor)
    assert header_editor.get_value() == "infer"
    header_editor.set_value(None)
    assert header_editor.get_value() is None
    header_editor.set_value(2)
    assert header_editor.get_value() == 2

    # Loading a non-default advanced option opens the "More options" section
    form.set_raw_value({"path": "x.csv", "na_values": ["-", "?"], "nrows": 20})
    assert form.get_section(MORE_OPTIONS).is_expanded()
    assert form.get_section(MORE_OPTIONS).get_modified_count() == 2
    params = form.get_value()
    assert isinstance(params, sources.ReadCsv.Params)
    assert params.na_values == ["-", "?"]
    assert params.nrows == 20


def test_reader_dialog_auto_detects_german_csv_and_shows_raw(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    csv_path = tmp_path / "erp.csv"
    csv_path.write_bytes(
        "# metadata\nProdukt;Menge;Preis\nÄpfel;10;1,99\nÖl;3;12,50\n".encode("cp1252")
    )
    dialog = ReaderDialog(real_app, sources.ReadCsv, str(csv_path))
    qtbot.addWidget(dialog)
    try:
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        df = dialog.viewer.holder.df
        assert list(df.columns) == ["Produkt", "Menge", "Preis"]
        assert df["Produkt"].tolist() == ["Äpfel", "Öl"]
        assert df["Preis"].tolist() == [1.99, 12.5]

        params = dialog.params()
        assert isinstance(params, sources.ReadCsv.Params)
        assert params.sep == ";"
        assert params.decimal == ","
        assert params.encoding == "iso-8859-1"
        assert params.comment == "#"
        assert dialog.form.get_section(MORE_OPTIONS).is_expanded()

        assert dialog.preview_tabs is not None
        assert dialog.raw_preview is not None
        raw_text = dialog.raw_preview.toPlainText()
        assert "0 | # metadata" in raw_text
        assert "Äpfel" in raw_text
    finally:
        dialog.stop()


def test_reader_dialog_proposes_parsing_iso_timestamps(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    csv_path = tmp_path / "events.csv"
    csv_path.write_text(
        "id,ts,day\n1,2024-01-01 10:00:00,2024-01-01\n2,2024-01-02 11:30:00,2024-01-02\n",
        encoding="utf-8",
    )
    dialog = ReaderDialog(real_app, sources.ReadCsv, str(csv_path))
    qtbot.addWidget(dialog)
    try:
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        params = dialog.params()
        assert isinstance(params, sources.ReadCsv.Params)
        assert params.parse_dates == ["ts"]  # date-only columns stay text
        assert pd.api.types.is_datetime64_any_dtype(dialog.viewer.holder.df["ts"])
    finally:
        dialog.stop()


def test_reader_dialog_preview_caps_nrows_without_altering_record(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    csv_path = tmp_path / "many.csv"
    pd.DataFrame({"a": range(30), "b": [f"r{i}" for i in range(30)]}).to_csv(csv_path, index=False)
    dialog = ReaderDialog(real_app, sources.ReadCsv, str(csv_path))
    qtbot.addWidget(dialog)
    try:
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        # settings.preview_rows == 5 in the fixture
        assert len(dialog.viewer.holder.df) == 5
        record = dialog.record()
        assert record is not None
        assert isinstance(record.params, sources.ReadCsv.Params)
        assert record.params.nrows is None
    finally:
        dialog.stop()


def test_reader_dialog_binary_format_has_no_raw_tab(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    pq_path = tmp_path / "data.parquet"
    pd.DataFrame({"a": [1, 2]}).to_parquet(pq_path, index=False)
    dialog = ReaderDialog(real_app, sources.ReadParquet, str(pq_path))
    qtbot.addWidget(dialog)
    try:
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        assert dialog.preview_tabs is None
        assert dialog.detect_button is None
        assert isinstance(dialog.form.get_editor("dtype_backend"), QtWidgets.QComboBox)
    finally:
        dialog.stop()


def test_params_form_retranslates_to_german(qtbot) -> None:
    form = ParamsForm(
        sources.ReadCsv.Params,
        debounce_ms=0,
        widget_factories=form_factories(lambda _i: []),
        translate=i18n.translate,
    )
    qtbot.addWidget(form)
    try:
        i18n.set_language("de")
        form.retranslate()
        enc = form.get_editor("encoding")
        assert isinstance(enc, ChoiceEditor)
        assert enc.itemText(0) == "Automatisch (UTF-8)"
        assert enc.get_value() is None

        header = form.get_editor("header")
        assert isinstance(header, HeaderRowEditor)
        assert header.combo.itemText(0) == "Erste Zeile"
        assert header.combo.itemText(1) == "Keine Kopfzeile"

        skip = form.get_editor("skiprows")
        assert isinstance(skip, NullableSpinBox)
        assert skip.specialValueText() == "Keine"

        dtype = form.get_editor("dtype_backend")
        assert isinstance(dtype, ChoiceEditor)
        assert dtype.itemText(0) == "PyArrow (empfohlen)"
        assert dtype.get_value() == "pyarrow"
    finally:
        i18n.set_language(None)


def test_reader_dialog_auto_detects_json_and_compressed_csv(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    # Split JSON (non-lines) must auto-detect orient="split" and preview without nrows error
    df_src = pd.DataFrame({"city": ["Kiel", "Munich"], "pop": [250_000, 1_500_000]})
    split_path = tmp_path / "split.json"
    df_src.to_json(split_path, orient="split")
    dialog = ReaderDialog(real_app, sources.ReadJson, str(split_path))
    qtbot.addWidget(dialog)
    try:
        assert dialog.detect_button is not None
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        df = dialog.viewer.holder.df
        assert list(df.columns) == ["city", "pop"]
        assert df["city"].tolist() == ["Kiel", "Munich"]
        params = dialog.params()
        assert isinstance(params, sources.ReadJson.Params)
        assert params.orient == "split"
        assert params.lines is False
    finally:
        dialog.stop()

    # Compressed CSV: both table preview and raw preview show decompressed data
    gz_path = tmp_path / "sales.csv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write("item;price\nApple;1,50\nPear;2,25\n")
    gz_dialog = ReaderDialog(real_app, sources.ReadCsv, str(gz_path))
    qtbot.addWidget(gz_dialog)
    try:
        qtbot.waitUntil(lambda: gz_dialog.viewer.holder.df is not None, timeout=5000)
        assert gz_dialog.viewer.holder.df["price"].tolist() == [1.5, 2.25]
        assert gz_dialog.raw_preview is not None
        assert "0 | item;price" in gz_dialog.raw_preview.toPlainText()
    finally:
        gz_dialog.stop()


def test_reader_dialog_auto_detects_excel_sheets_and_preamble(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    import openpyxl

    xp = tmp_path / "report.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Summary"
    ws.append(["Quarterly Summary"])
    ws.append([])
    ws.append(["region", "sales"])
    ws.append(["North", 10])
    ws.append(["South", 20])
    ws2 = wb.create_sheet("Details")
    ws2.append(["id", "val"])
    ws2.append([1, 99])
    wb.save(xp)

    dialog = ReaderDialog(real_app, sources.ReadExcel, str(xp))
    qtbot.addWidget(dialog)
    try:
        assert dialog.detect_button is not None
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        sheet_ed = dialog.form.get_editor("sheet_name")
        assert isinstance(sheet_ed, SheetEditor)
        assert sheet_ed.count() == 2
        assert "Summary" in sheet_ed.itemText(0)
        assert sheet_ed.itemText(1) == "Details"
        assert isinstance(dialog.form.get_editor("header"), HeaderRowEditor)
        assert isinstance(dialog.form.get_editor("usecols"), NullableJsonEditor)
        assert list(dialog.viewer.holder.df.columns) == ["region", "sales"]
        params = dialog.params()
        assert isinstance(params, sources.ReadExcel.Params)
        assert params.skiprows == 2
        assert params.sheet_name == 0
    finally:
        dialog.stop()


def test_reader_dialog_probes_parquet_columns_and_sqlite_tables(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    pq_path = tmp_path / "items.parquet"
    pd.DataFrame({"a": range(12), "b": [f"v{i}" for i in range(12)], "c": range(12)}).to_parquet(
        pq_path, index=False
    )
    pq_dialog = ReaderDialog(real_app, sources.ReadParquet, str(pq_path))
    qtbot.addWidget(pq_dialog)
    try:
        qtbot.waitUntil(lambda: pq_dialog.viewer.holder.df is not None, timeout=5000)
        col_ed = pq_dialog.form.get_editor("columns")
        assert isinstance(col_ed, FileColumnsEditor)
        assert col_ed.columns() == ["a", "b", "c"]
        assert col_ed.get_value() is None
        assert "12" in pq_dialog.status.text()
    finally:
        pq_dialog.stop()

    db_path = tmp_path / "shop.sqlite"
    with sqlite3.connect(db_path) as con:
        con.execute("CREATE TABLE alpha (id INTEGER, name TEXT)")
        con.execute("INSERT INTO alpha VALUES (1, 'one')")
        con.execute("CREATE TABLE beta (x INTEGER)")
        con.execute("INSERT INTO beta VALUES (42)")
    con.close()

    sql_dialog = ReaderDialog(real_app, sources.ReadSqlite, str(db_path))
    qtbot.addWidget(sql_dialog)
    try:
        qtbot.waitUntil(lambda: sql_dialog.viewer.holder.df is not None, timeout=5000)
        assert sql_dialog.table_selector is not None
        assert [
            sql_dialog.table_selector.itemText(i) for i in range(sql_dialog.table_selector.count())
        ] == ["alpha", "beta"]
        assert list(sql_dialog.viewer.holder.df.columns) == ["id", "name"]

        sql_dialog.table_selector.setCurrentText("beta")
        qtbot.waitUntil(
            lambda: (
                sql_dialog.viewer.holder.df is not None
                and list(sql_dialog.viewer.holder.df.columns) == ["x"]
            ),
            timeout=5000,
        )
        assert sql_dialog.viewer.holder.df["x"].tolist() == [42]
    finally:
        sql_dialog.stop()


def test_writer_params_dialog_uses_params_form(real_app: AppController, qtbot) -> None:
    ctl = ProjectController(real_app)
    seen: list[_WriterParamsDialog] = []

    def capture(dialog: QtWidgets.QDialog) -> bool:
        assert isinstance(dialog, _WriterParamsDialog)
        seen.append(dialog)
        return True

    ctl.exec_dialog = capture
    assert ctl.ask_writer_params(WriteCsv, pathlib.Path("x.csv")) == WriteCsv.Params()
    assert isinstance(seen[-1].form.get_editor("sep"), ChoiceEditor)

    assert ctl.ask_writer_params(WriteJson, pathlib.Path("x.json")) == WriteJson.Params()
    indent = seen[-1].form.get_editor("indent")
    assert isinstance(indent, NullableSpinBox)
    assert indent.specialValueText() == "Compact"
    # the extension of the chosen file sets the options it stands for
    assert ctl.ask_writer_params(WriteCsv, pathlib.Path("x.tsv")) == WriteCsv.Params(sep="\t")
    lines = ctl.ask_writer_params(WriteJson, pathlib.Path("x.jsonl.gz"))
    assert lines == WriteJson.Params(lines=True)


@pytest.mark.parametrize("writer", [WriteCsv, WriteJson])
def test_writer_options_are_one_more_options_section(writer, qtbot) -> None:
    """The less used options fold into one "More options" section (none nested in it)."""
    i18n.set_language("de")
    try:
        form = ParamsForm(writer.Params, debounce_ms=0, translate=i18n.translate)
        qtbot.addWidget(form)
        [section] = form.sections()
        assert section is form.get_section(MORE_OPTIONS)
        toggles = section.findChildren(QtWidgets.QToolButton)
        assert [t.text() for t in toggles if t.isCheckable()] == ["Weitere Optionen"]
    finally:
        i18n.set_language(None)


def test_sample_dataset_dialog_filters_previews_and_imports(real_app: AppController, qtbot) -> None:
    if not sources.ReadVegaDataset.available():
        pytest.skip("vega-datasets extra not installed")
    ctl = ProjectController(real_app)

    def run(dialog: QtWidgets.QDialog) -> bool:
        assert isinstance(dialog, SampleDatasetDialog)
        all_count = dialog.table.rowCount()
        assert all_count > 30
        dialog.offline_only.setChecked(True)
        offline_count = dialog.table.rowCount()
        assert 15 <= offline_count < all_count

        dialog.search_edit.setText("seattle-weather")
        assert dialog.table.rowCount() == 1
        assert dialog.selected_dataset() == "seattle-weather"
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        assert "weather" in dialog.viewer.holder.df.columns
        return True

    ctl.exec_dialog = run
    node_id = ctl.open_sample_dataset()
    assert node_id is not None
    node = real_app.session.get(node_id)
    assert node is not None
    assert node.op_id == "read_vega_dataset"
    assert node.name == "seattle-weather"
    assert node.comment  # description populated as node comment
    assert real_app.state.current == node_id
    real_app.commands.undo()
    assert node_id not in real_app.session


def test_reader_dialog_probes_off_the_gui_thread_and_reads_text_once(
    real_app: AppController, tmp_path: pathlib.Path, qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detection and the raw preview share one read of the file, on a worker.

    An encoding change decodes the same sample again without reading the file.
    """
    csv_path = tmp_path / "erp.csv"
    csv_path.write_bytes("Produkt;Preis\nÄpfel;1,99\nÖl;12,50\n".encode("cp1252"))
    reads: list[bool] = []
    original = probe.read_binary_sample

    def spy(path, max_bytes=probe.SAMPLE_BYTES):
        reads.append(threading.current_thread() is threading.main_thread())
        return original(path, max_bytes)

    monkeypatch.setattr(probe, "read_binary_sample", spy)
    dialog = ReaderDialog(real_app, sources.ReadCsv, str(csv_path))
    qtbot.addWidget(dialog)
    try:
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        assert reads == [False]
        assert dialog.viewer.holder.df["Preis"].tolist() == [1.99, 12.5]
        assert dialog.raw_preview is not None
        assert "Äpfel" in dialog.raw_preview.toPlainText()

        dialog.form.set_value({"encoding": "utf-8"})  # as if the user chose it
        qtbot.waitUntil(lambda: "�pfel" in dialog.raw_preview.toPlainText(), timeout=5000)
        assert dialog.raw_warning is not None
        assert not dialog.raw_warning.isHidden()
        assert reads == [False]
    finally:
        dialog.stop()


class _GatedProbe:
    """`probe_file` that waits for `release(path)` before returning (worker thread)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.gates: dict[str, threading.Event] = {}
        self.started: list[str] = []
        original = readerdialog.probe_file

        def gated(op_id, path, sheet_name=0):
            self.started.append(path)
            self.gates.setdefault(path, threading.Event()).wait(10)
            return original(op_id, path, sheet_name)

        monkeypatch.setattr(readerdialog, "probe_file", gated)

    def release(self, path: pathlib.Path) -> None:
        self.gates.setdefault(str(path), threading.Event()).set()


def _ok_button(dialog: ReaderDialog) -> QtWidgets.QPushButton:
    button = dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    assert button is not None
    return button


def test_reader_dialog_keeps_edits_made_while_probing(
    real_app: AppController, tmp_path: pathlib.Path, qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "semi.csv"
    csv_path.write_text("a;b\n1;2.5\n3;4.5\n")
    gate = _GatedProbe(monkeypatch)
    dialog = ReaderDialog(real_app, sources.ReadCsv, str(csv_path))
    qtbot.addWidget(dialog)
    try:
        qtbot.waitUntil(lambda: gate.started == [str(csv_path)], timeout=5000)
        assert not _ok_button(dialog).isEnabled()  # Import waits for the detected params
        dialog.form.set_value({"decimal": ","})  # the user's edit while probing
        qtbot.wait(50)
        assert dialog.viewer.holder.df is None  # the preview waits for the probe
        gate.release(csv_path)
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        params = dialog.params()
        assert isinstance(params, sources.ReadCsv.Params)
        assert params.sep == ";"  # detected
        assert params.decimal == ","  # the user's, not the detected "."
        assert dialog.viewer.holder.df["b"].tolist() == ["2.5", "4.5"]
        assert _ok_button(dialog).isEnabled()
    finally:
        dialog.stop()


def test_reader_dialog_drops_a_superseded_probe(
    real_app: AppController, tmp_path: pathlib.Path, qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.csv"
    first.write_text("a;b\n1;2\n")
    second = tmp_path / "second.csv"
    second.write_text("x|y|z\n1|2|3\n")
    gate = _GatedProbe(monkeypatch)
    dialog = ReaderDialog(real_app, sources.ReadCsv, str(first))
    qtbot.addWidget(dialog)
    try:
        qtbot.waitUntil(lambda: gate.started == [str(first)], timeout=5000)
        dialog.form.set_value({"path": str(second)})  # another file while probing
        qtbot.waitUntil(lambda: gate.started == [str(first), str(second)], timeout=5000)
        gate.release(second)
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        assert list(dialog.viewer.holder.df.columns) == ["x", "y", "z"]
        gate.release(first)  # finishes late: its result must not replace the second's
        qtbot.wait(100)
        drain(real_app)
        params = dialog.params()
        assert isinstance(params, sources.ReadCsv.Params)
        assert params.sep == "|"
        assert list(dialog.viewer.holder.df.columns) == ["x", "y", "z"]
        assert dialog.raw_preview is not None
        assert "x|y|z" in dialog.raw_preview.toPlainText()
    finally:
        dialog.stop()
