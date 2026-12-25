"""ProjectController: project files, opening data files, exports (File menu).

- **Project**: New / Open / Save / Save As of the engine's JSON project format
  (`engine.project`). Opening = loading the file into a scratch `Session` first (a file that
  fails leaves the open project and its path as they were), then `app.new_project()` + adding
  the file's nodes directly to the session (not undoable: the undo history starts empty);
  the clean state of the undo stack is the saved state (`dirty`). Recent files live in
  `AppSettings.recent_files` (projects) and `recent_data_files` (data files read through the
  reader dialog); File > Open recent lists both.
- **Open data**: file chooser with the reader formats of the format registry -> the reader
  op's Params form with a preview of the first rows (`ReaderDialog`, "reader-preview" job
  slot) -> an undoable `add_node` of the reader record (a new root), which becomes current.
- **Export**: the current node's frame through the CSV / Parquet / Excel writers (on the
  view pool, so a large write does not block the GUI), the generated script of the
  current node (`session.render_code`), or the whole tree as a marimo / Jupyter notebook
  (`engine.notebooks`).
- **Import notebook or script**: a marimo / Jupyter notebook, py:percent or plain script
  (`notebooks.parse`) -> its steps added as new roots and branches, one undo step. Its code
  is not approved: like a project, unapproved code asks first (`ask_code_trust`); "Open
  without running" adds the steps with their code blocked.

- **Close**: `close_requested()` (asked by the main window) offers Save / Discard / Cancel
  when the project has unsaved changes. Close, New and Open first ask about options that
  were set in the open form but not applied (`PreviewController.may_discard`).
- **Code from files** (`engine.trust`, `app.trust`): a project with custom code the user
  has not approved (`AppSettings.trusted_code`) asks first (`ask_code_trust`: the code;
  Run code / Open without running / Cancel). Without running, its code steps are blocked in
  the session (`Session.block_code`): they and the steps after them show "Code not run
  yet" until `run_blocked_code()` (`app.code_review_requested`: the data view's "Check
  code…") runs them. Saving a
  project without blocked steps approves its code.

Every dialog is a replaceable hook (`ask_open_path`, `ask_save_path`, `confirm_discard`,
`ask_save_changes`, `exec_dialog`, `ask_writer_params`, `ask_code_trust`), so tests drive
the controller without modal dialogs.
"""

import pathlib
from typing import TYPE_CHECKING, Any, Literal, cast
lazy import json
lazy import uuid

from prettyqt.qt import QtCore, QtGui, QtWidgets

from datacook import i18n
from datacook.app import trust as app_trust
from datacook.i18n import _
lazy from datacook.app.docks.nodetree import node_label
lazy from datacook.app.widgets.codetrust import ask_code_trust
lazy from datacook.app.widgets.paramsform import ParamsForm
lazy from datacook.app.widgets.readerdialog import ReaderDialog
lazy from datacook.app.widgets.sampledialog import SampleDatasetDialog
lazy from datacook.engine import edits, files, notebooks, project, trust
lazy from datacook.engine.formats import COMPRESSION_EXTENSIONS, FormatRegistry
lazy from datacook.engine.ops.sources import ReadVegaDataset
lazy from datacook.engine.session import Session


if TYPE_CHECKING:
    from collections.abc import Callable
    import concurrent.futures

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.widgets.codetrust import TrustChoice
    from datacook.engine import Params
    from datacook.engine.formats import NotebookWriter, Writer


PROJECT_SUFFIX = ".datacook"
MAX_RECENT = 10
EXPORT_WRITERS = ("csv", "json", "parquet", "feather", "excel")
EXPORT_SLOT = "export"
NOTEBOOK_WRITERS = ("marimo", "ipynb")
NOTEBOOK_SUFFIXES = (".ipynb", ".py")

type SaveChoice = Literal["save", "discard", "cancel"]


def _filter(title: object, extensions: tuple[str, ...]) -> str:
    patterns = " ".join(f"*{ext}" for ext in extensions)
    return f"{title} ({patterns})"


class ProjectController(QtCore.QObject):
    path_changed = QtCore.Signal(object)
    """(pathlib.Path | None) the project file (None: not saved yet)."""
    exported = QtCore.Signal(object)
    """(pathlib.Path) an export finished."""

    def __init__(self, app: AppController, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("project-controller")
        self.app = app
        self.formats = FormatRegistry(app.session.registry)
        self.path: pathlib.Path | None = None
        self._active_exports: set[pathlib.Path] = set()
        # dialog hooks (replace in tests)
        self.confirm_discard: Callable[[], bool] = self._confirm_discard
        self.ask_save_changes: Callable[[], SaveChoice] = self._ask_save_changes
        self.ask_open_path: Callable[[str, str], str | None] = self._ask_open_path
        self.ask_save_path: Callable[[str, str], str | None] = self._ask_save_path
        self.exec_dialog: Callable[[QtWidgets.QDialog], bool] = self._exec_dialog
        self.ask_writer_params: Callable[[type[Writer], pathlib.Path], Params | None] = (
            self._ask_writer_params
        )
        self.ask_code_trust: Callable[[list[trust.CodeStep], str, bool], TrustChoice] = (
            self._ask_code_trust
        )
        app.code_review_requested.connect(self.run_blocked_code)

    def parent_widget(self) -> QtWidgets.QWidget | None:
        """The main window (not stored: no Python reference cycle with it)."""
        parent = self.parent()
        return parent if isinstance(parent, QtWidgets.QWidget) else None

    # --- state -------------------------------------------------------------------------
    @property
    def dirty(self) -> bool:
        """Unsaved changes (the undo stack is not at its clean state)."""
        return not self.app.commands.is_clean()

    def _set_path(self, path: pathlib.Path | None) -> None:
        self.path = path
        self.path_changed.emit(path)

    def recent_files(self) -> tuple[str, ...]:
        return self.app.state.settings.recent_files

    def _add_recent(self, path: pathlib.Path) -> None:
        entry = str(path)
        recent = (entry, *(p for p in self.recent_files() if p != entry))[:MAX_RECENT]
        self.app.state.update_settings(recent_files=recent)

    def recent_data_files(self) -> tuple[str, ...]:
        return self.app.state.settings.recent_data_files

    def _add_recent_data(self, path: pathlib.Path) -> None:
        entry = str(path.absolute())
        recent = (entry, *(p for p in self.recent_data_files() if p != entry))[:MAX_RECENT]
        self.app.state.update_settings(recent_data_files=recent)

    def _fail(self, text: object, path: object, error: BaseException) -> None:
        self.app.notify(str(text).format(path=path, error=error), "error")

    # --- project -----------------------------------------------------------------------
    def close_requested(self) -> bool:
        """Window close: True if it may close (saved, discarded or nothing to save)."""
        if not self.app.preview.may_discard():
            return False
        if not self.dirty:
            return True
        match self.ask_save_changes():
            case "save":
                return self.save()
            case "discard":
                return True
            case _:
                return False

    def _may_replace(self) -> bool:
        """New / Open: asks about a changed form and unsaved changes."""
        return self.app.preview.may_discard() and (not self.dirty or self.confirm_discard())

    def new(self) -> bool:
        if not self._may_replace():
            return False
        self.app.new_project()
        self._set_path(None)
        return True

    def open(self, path: str | pathlib.Path | None = None) -> bool:
        """Open a project file (asks for one if `path` is None)."""
        if path is None:
            filters = _filter(_("DataCook project"), (PROJECT_SUFFIX,))
            chosen = self.ask_open_path(str(_("Open project")), filters)
            if not chosen:
                return False
            path = chosen
        if not self._may_replace():
            return False
        path = pathlib.Path(path)
        if (checked := self._check_file(path)) is None:
            return False
        data, code, converted = checked
        errors = (project.ProjectError, KeyError, TypeError, ValueError)
        choice: TrustChoice = "run"
        if not app_trust.is_trusted(self.app.state.settings, code):
            choice = self.ask_code_trust(code, path.name, True)
            if choice == "cancel":
                return False
        self.app.new_project()
        try:
            # project files carry their node ids; opening is not an undoable step
            project.from_dict(cast("Session", self.app.session), data)
            if choice == "hold":  # before anything is selected (and so computed)
                self.app.session.block_code(step.key for step in code)
        except errors as e:
            self.app.new_project()
            self._set_path(None)  # Save must not overwrite the old file with an empty project
            self.app.notify(
                str(_("Cannot open {path}: {error}")).format(path=path, error=e), "error"
            )
            return False
        self.app.commands.clear()
        self.app.commands.set_clean()
        if choice == "run" and code:
            self._remember(code)
        nodes = self.app.session.nodes()
        if nodes:
            self.app.state.current = nodes[-1].id
        self._set_path(path)
        self._add_recent(path)
        self.app.notify(str(_("Opened {path}")).format(path=path.name))
        if converted:
            names = ", ".join(node_label(self.app.session, nid) for nid in converted)
            msg = _(
                "These filters or formulas do more than calculate with columns and were "
                "turned into code steps: {names}"
            )
            self.app.notify(str(msg).format(names=names), "warning", converted[0])
        if choice == "hold":
            msg = _("The code in this project did not run. Select a code step to check and run it.")
            self.app.notify(msg, "warning")
        return True

    def _check_file(self, path: pathlib.Path) -> tuple[Any, list[trust.CodeStep], list[str]] | None:
        """The file's JSON, code steps and steps loaded as code, if it loads.

        The open project stays as it is (a scratch session checks the file).
        """
        registry = self.app.session.registry
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            with Session(registry=registry) as scratch:
                converted = project.from_dict(scratch, data)
                return data, trust.session_code_steps(scratch.nodes(), registry), converted
        except (OSError, project.ProjectError, KeyError, TypeError, ValueError) as e:
            self.app.notify(
                str(_("Cannot open {path}: {error}")).format(path=path, error=e), "error"
            )
            return None

    def _remember(self, *step_lists: list[trust.CodeStep]) -> None:
        settings = self.app.state.settings
        self.app.state.update_settings(trusted_code=app_trust.remembered(settings, *step_lists))

    def blocked_code(self) -> list[trust.CodeStep]:
        """The code steps of the open project that did not run yet."""
        session = self.app.session
        return trust.session_code_steps(session.nodes(), session.registry, session.blocked_ids())

    def run_blocked_code(self) -> bool:
        """Show the code that did not run yet; run it if the user agrees."""
        code = self.blocked_code()
        if not code:
            return False
        name = self.path.name if self.path else str(_("this project"))
        if self.ask_code_trust(code, name, False) != "run":
            return False
        self._remember(code)
        # only what was shown: a deleted or edited step stays blocked for its undo
        self.app.session.unblock_code(step.key for step in code)
        return True

    def save(self) -> bool:
        if self.path is None:
            return self.save_as()
        return self._write_project(self.path)

    def save_as(self, path: str | pathlib.Path | None = None) -> bool:
        if path is None:
            filters = _filter(_("DataCook project"), (PROJECT_SUFFIX,))
            chosen = self.ask_save_path(str(_("Save project")), filters)
            if not chosen:
                return False
            path = pathlib.Path(chosen)
            if not path.suffix:
                path = path.with_suffix(PROJECT_SUFFIX)
        return self._write_project(pathlib.Path(path))

    def _write_project(self, path: pathlib.Path) -> bool:
        try:
            project.save(cast("Session", self.app.session), path)
        except OSError as e:
            self.app.notify(
                str(_("Cannot save {path}: {error}")).format(path=path, error=e), "error"
            )
            return False
        self.app.commands.set_clean()
        if not self.app.session.blocked_ids():  # code the user ran or wrote: approved
            self._remember(
                trust.session_code_steps(self.app.session.nodes(), self.app.session.registry)
            )
        self._set_path(path)
        self._add_recent(path)
        self.app.notify(str(_("Saved {path}")).format(path=path.name))
        return True

    # --- data files --------------------------------------------------------------------
    def reader_filters(self) -> str:
        parts = []
        all_exts: list[str] = []
        comp_exts = sorted(COMPRESSION_EXTENSIONS)
        for fmt in self.formats.formats():
            if fmt.reader is None or not getattr(fmt.reader, "extensions", ()):
                continue
            raw_exts = tuple(fmt.reader.extensions)  # ty: ignore[missing-attribute]
            exts = raw_exts
            if getattr(fmt.reader, "supports_file_compression", False):
                compressed = tuple(f"{ext}{c}" for ext in raw_exts for c in comp_exts)
                exts = (*raw_exts, *compressed)
            all_exts.extend(exts)
            available = fmt.reader.available()
            title = fmt.title if available else f"{fmt.title} ({_('needs')} {fmt.extra})"
            parts.append(_filter(title, exts))
        return ";;".join([_filter(_("All data files"), tuple(all_exts)), *parts])

    def open_data(self, path: str | pathlib.Path | None = None) -> str | None:
        """Reader dialog for a data file; returns the new root node id (or None)."""
        if path is None:
            path = self.ask_open_path(str(_("Open data file")), self.reader_filters())
            if not path:
                return None
        try:
            op = self.formats.reader_for(path)
        except KeyError:
            suffix = pathlib.Path(path).suffix or str(path)
            self.app.notify(str(_("No reader for {suffix} files")).format(suffix=suffix), "error")
            return None
        if not op.available():
            msg = str(_("{title} needs the extra {extra!r}")).format(title=op.title, extra=op.extra)
            self.app.notify(msg, "error")
            return None
        dialog = ReaderDialog(self.app, op, str(path), self.parent_widget())
        try:
            if not self.exec_dialog(dialog):
                return None
            record = dialog.record()
        finally:
            dialog.stop()
            dialog.deleteLater()
        if record is None:
            return None
        node_id = self.app.commands.add_node(record)
        self.app.state.current = node_id
        self._add_recent_data(pathlib.Path(path))
        return node_id

    def open_sample_dataset(self, dataset: str | None = None) -> str | None:
        """Open a Vega sample dataset (or show the searchable picker when `dataset` is None)."""
        if not ReadVegaDataset.available():
            msg = str(_("{title} needs the extra {extra!r}")).format(
                title=ReadVegaDataset.title, extra=ReadVegaDataset.extra
            )
            self.app.notify(msg, "error")
            return None
        name: str | None = dataset
        comment = ""
        if dataset is not None:
            record = ReadVegaDataset.record(dataset=dataset)
        else:
            dialog = SampleDatasetDialog(self.app, self.parent_widget())
            try:
                if not self.exec_dialog(dialog):
                    return None
                record = dialog.record()
                info = dialog.selected_info()
                if info is not None:
                    name = info.name
                    comment = info.description
            finally:
                dialog.stop()
                dialog.deleteLater()
        if record is None:
            return None
        node_id = self.app.commands.add_node(record, name=name, comment=comment or None)
        self.app.state.current = node_id
        return node_id

    # --- notebooks / scripts -----------------------------------------------------------
    def import_notebook(self, path: str | pathlib.Path | None = None) -> list[str]:
        """Add the steps of a notebook or script file (one undo step); returns their ids."""
        if path is None:
            filters = ";;".join([
                _filter(_("Notebooks and scripts"), NOTEBOOK_SUFFIXES),
                _filter(_("Jupyter notebook"), (".ipynb",)),
                _filter(_("marimo notebook or Python script"), (".py",)),
            ])
            chosen = self.ask_open_path(str(_("Import notebook or script")), filters)
            if not chosen:
                return []
            path = chosen
        path = pathlib.Path(path)
        session = self.app.session
        try:
            text = path.read_text(encoding="utf-8")
            steps = notebooks.parse(text, session.registry, path.suffix)
        except (OSError, UnicodeDecodeError, notebooks.NotebookError) as e:
            self.app.notify(
                str(_("Cannot import {path}: {error}")).format(path=path, error=e), "error"
            )
            return []
        if not steps:
            self.app.notify(str(_("No steps found in {path}")).format(path=path.name), "warning")
            return []
        adds = notebooks.add_steps(steps)
        code = trust.code_steps(((a.node_id, a.name, a.record) for a in adds), session.registry)
        choice: TrustChoice = "run"
        if not app_trust.is_trusted(self.app.state.settings, code):
            choice = self.ask_code_trust(code, path.name, True)
            if choice == "cancel":
                return []
        try:
            edits.apply_all(session, adds)
        except edits.EditError as e:
            msg = str(_("Cannot import {path}: {error}")).format(path=path, error=e.error)
            self.app.notify(msg, "error")
            return []
        if choice == "hold":  # before anything is selected (and so computed)
            session.block_code(step.key for step in code)
        elif code:
            self._remember(code)
        text_ = str(_("Import {name}")).format(name=path.name)
        self.app.commands.push_applied(adds, text_)
        ids = [a.node_id for a in adds]
        self.app.state.current = ids[-1]
        msg = _("Imported {count} steps from {path}")
        self.app.notify(str(msg).format(count=len(ids), path=path.name))
        if choice == "hold":
            msg = _("The imported code did not run. Select a code step to check and run it.")
            self.app.notify(msg, "warning")
        return ids

    def export_notebook(
        self, writer_id: str, path: str | pathlib.Path | None = None, *, whole_tree: bool = True
    ) -> bool:
        """Write the whole tree (or the path to the current step) as a notebook.

        `writer_id`: "marimo" (`.py`) or "ipynb".
        """
        writer = cast("type[NotebookWriter]", self.formats.writers.get(writer_id))
        node_id = self.app.state.current
        if not whole_tree and node_id is None:
            self.app.notify(_("Select a step to export."), "warning")
            return False
        if not self.app.session.nodes():
            self.app.notify(_("There are no steps to export."), "warning")
            return False
        if path is None:
            title = str(_("Export {title}")).format(title=writer.title)
            chosen = self.ask_save_path(title, _filter(writer.title, writer.extensions))
            if not chosen:
                return False
            path = pathlib.Path(chosen)
            if not path.suffix:
                path = path.with_suffix(writer.extensions[0])
        target = pathlib.Path(path)
        session = cast("Session", self.app.session)
        try:
            text = writer.text(session, None if whole_tree or node_id is None else [node_id])
            files.write_text(target, text)
        except OSError as e:
            msg = str(_("Export to {path} failed: {error}")).format(path=target, error=e)
            self.app.notify(msg, "error")
            return False
        self.app.notify(str(_("Exported {path}")).format(path=target.name), node_id=node_id)
        self.exported.emit(target)
        return True

    # --- export ------------------------------------------------------------------------
    def export_data(
        self,
        writer_id: str,
        path: str | pathlib.Path | None = None,
        params: Params | None = None,
    ) -> bool:
        """Write the current node's frame (CSV / Parquet / Excel) on the view pool."""
        node_id = self.app.state.current
        if node_id is None:
            self.app.notify(_("Select a step to export."), "warning")
            return False
        writer = self.formats.writers.get(writer_id)
        if not writer.available():
            msg = str(_("{title} needs the extra {extra!r}")).format(
                title=writer.title, extra=writer.extra
            )
            self.app.notify(msg, "error")
            return False
        if path is None:
            title = str(_("Export {title}")).format(title=writer.title)
            chosen = self.ask_save_path(title, _filter(writer.title, writer.extensions))
            if not chosen:
                return False
            path = pathlib.Path(chosen)
            if not path.suffix:
                path = path.with_suffix(writer.extensions[0])
        if params is None:
            params = self.ask_writer_params(writer, pathlib.Path(path))
            if params is None:
                return False
        target = pathlib.Path(path)
        resolved = target.resolve()
        if resolved in self._active_exports:
            self.app.notify(
                str(_("Export to {path} is already running.")).format(path=target.name),
                "warning",
                node_id,
            )
            return False
        self._active_exports.add(resolved)
        session = cast("Session", self.app.session)
        slot = f"{EXPORT_SLOT}:{uuid.uuid4().hex}"

        def done(future: concurrent.futures.Future[Any]) -> None:
            self._active_exports.discard(resolved)
            try:
                future.result()
            except Exception as e:  # noqa: BLE001 - reported to the user
                msg = str(_("Export to {path} failed: {error}")).format(path=target, error=e)
                self.app.notify(msg, "error", node_id)
                return
            self.app.notify(str(_("Exported {path}")).format(path=target.name), node_id=node_id)
            self.exported.emit(target)

        self.app.jobs.submit_view(
            slot, writer.write, session, node_id, target, params, on_done=done
        )
        return True

    def export_script(
        self, path: str | pathlib.Path | None = None, *, whole_tree: bool = False
    ) -> bool:
        """Write the generated Python script of the current node (or of the whole tree).

        Saved plots are included (matplotlib code after their step, `plt.show()` at the end).
        """
        node_id = self.app.state.current
        if node_id is None and not whole_tree:
            self.app.notify(_("Select a step to export."), "warning")
            return False
        if path is None:
            chosen = self.ask_save_path(
                str(_("Export script")), _filter(_("Python script"), (".py",))
            )
            if not chosen:
                return False
            path = pathlib.Path(chosen)
            if not path.suffix:
                path = path.with_suffix(".py")
        target = pathlib.Path(path)
        script = self.app.session.render_code(None if whole_tree else [node_id], plots=True)  # ty: ignore[invalid-argument-type]
        try:
            files.write_text(target, script.text)
        except OSError as e:
            msg = str(_("Export to {path} failed: {error}")).format(path=target, error=e)
            self.app.notify(msg, "error")
            return False
        self.app.notify(str(_("Exported {path}")).format(path=target.name), node_id=node_id)
        self.exported.emit(target)
        return True

    # --- default dialogs ---------------------------------------------------------------
    def _confirm_discard(self) -> bool:
        answer = QtWidgets.QMessageBox.question(
            self.parent_widget(),
            "DataCook",
            str(_("Discard the unsaved changes of this project?")),
            QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Cancel,
        )
        return answer == QtWidgets.QMessageBox.StandardButton.Discard

    def _ask_save_changes(self) -> SaveChoice:
        buttons = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self.parent_widget(),
            "DataCook",
            str(_("Save the changes of this project before closing?")),
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if answer == buttons.Save:
            return "save"
        return "discard" if answer == buttons.Discard else "cancel"

    def _start_dir(self) -> str:
        recent = self.recent_files()
        return str(pathlib.Path(recent[0]).parent) if recent else ""

    def _ask_open_path(self, title: str, filters: str) -> str | None:
        path, _filter_used = QtWidgets.QFileDialog.getOpenFileName(
            self.parent_widget(), title, self._start_dir(), filters
        )
        return path or None

    def _ask_save_path(self, title: str, filters: str) -> str | None:
        path, _filter_used = QtWidgets.QFileDialog.getSaveFileName(
            self.parent_widget(), title, self._start_dir(), filters
        )
        return path or None

    @staticmethod
    def _exec_dialog(dialog: QtWidgets.QDialog) -> bool:
        return dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted

    def _ask_code_trust(
        self, steps: list[trust.CodeStep], source: str, allow_hold: bool
    ) -> TrustChoice:
        return ask_code_trust(self.parent_widget(), steps, source, allow_hold=allow_hold)

    def _ask_writer_params(self, writer: type[Writer], path: pathlib.Path) -> Params | None:
        if not writer.Params.model_fields:
            return writer.Params()
        dialog = _WriterParamsDialog(
            writer.Params,
            title=str(_("Export {title}")).format(title=writer.title),
            parent=self.parent_widget(),
        )
        if options := writer.options_for(path, {}):
            dialog.form.set_raw_value(options)
        try:
            params = dialog.get_value() if self.exec_dialog(dialog) else None
        finally:
            dialog.deleteLater()
        return params


class _WriterParamsDialog(QtWidgets.QDialog):
    """Export-options dialog backed by DataCook's `ParamsForm`."""

    def __init__(
        self,
        model: type[Params],
        *,
        title: str,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("writer-params-dialog")
        self.setWindowTitle(title)
        self.resize(440, 360)
        self.form = ParamsForm(model, debounce_ms=0, translate=i18n.translate)
        self.form.configure_layout(margins=(0, 4, 8, 4), vertical_spacing=8, horizontal_spacing=10)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        container = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.form)
        box.addStretch(1)
        scroll.setWidget(container)

        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        ok_button = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setProperty("primary", True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.form.errors_changed.connect(self._on_errors)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.buttons)
        self._on_errors(self.form.get_errors())

    def _on_errors(self, errors: dict[str, str]) -> None:
        button = self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        if button is not None:
            button.setEnabled(not errors)

    def get_value(self) -> Params | None:
        return cast("Params | None", self.form.get_value())

    def accept(self) -> None:
        if self.get_value() is not None:
            super().accept()


# --- menu --------------------------------------------------------------------------------


class ProjectMenu(QtCore.QObject):
    """File menu entries of a `ProjectController` (retranslated on language change)."""

    def __init__(self, controller: ProjectController, window: MainWindow):
        super().__init__(controller)
        self.controller = controller
        app = controller.app
        menu = window.menu("file")
        self._texts: dict[QtGui.QAction, object] = {}

        def action(text: object, slot: Callable[[], object], shortcut: str | None = None):
            act = QtGui.QAction(str(text), window)
            if shortcut:
                act.setShortcut(shortcut)
            act.triggered.connect(lambda _checked=False: slot())
            self._texts[act] = text
            return act

        self.new_action = action(_("&New project"), controller.new, "Ctrl+N")
        self.open_action = action(_("&Open project…"), controller.open, "Ctrl+O")
        self.recent_menu = QtWidgets.QMenu(str(_("Open &recent")), window)
        self.save_action = action(_("&Save project"), controller.save, "Ctrl+S")
        self.save_as_action = action(_("Save project &as…"), controller.save_as, "Ctrl+Shift+S")
        self.open_data_action = action(_("Open &data file…"), controller.open_data, "Ctrl+Shift+O")
        self.open_sample_action = action(_("Open &sample dataset…"), controller.open_sample_dataset)
        self.export_menu = QtWidgets.QMenu(str(_("&Export")), window)
        writers = controller.formats.writers
        for writer_id in EXPORT_WRITERS:
            if writer_id not in writers:
                continue
            writer = writers.get(writer_id)
            act = action(writer.title, lambda w=writer_id: controller.export_data(w))
            act.setObjectName(f"action-export-{writer_id}")
            self.export_menu.addAction(act)
        self.export_menu.addSeparator()
        self.script_action = action(_("Python script…"), controller.export_script)
        self.export_menu.addAction(self.script_action)
        notebook_texts = {"marimo": _("marimo notebook…"), "ipynb": _("Jupyter notebook…")}
        for writer_id in NOTEBOOK_WRITERS:
            if writer_id not in writers:
                continue
            act = action(
                notebook_texts[writer_id], lambda w=writer_id: controller.export_notebook(w)
            )
            act.setObjectName(f"action-export-{writer_id}")
            self.export_menu.addAction(act)
        self.import_action = action(_("&Import notebook or script…"), controller.import_notebook)
        menu.addAction(self.new_action)
        menu.addAction(self.open_action)
        menu.addMenu(self.recent_menu)
        menu.addAction(self.save_action)
        menu.addAction(self.save_as_action)
        menu.addSeparator()
        menu.addAction(self.open_data_action)
        menu.addAction(self.open_sample_action)
        menu.addAction(self.import_action)
        menu.addMenu(self.export_menu)
        menu.addSeparator()
        self._update_recent()
        app.state.settings_changed.connect(self._update_recent)
        app.state.language_changed.connect(self.retranslate)

    def retranslate(self, _language: object = None) -> None:
        for act, text in self._texts.items():
            act.setText(str(text))
        self.recent_menu.setTitle(str(_("Open &recent")))
        self.export_menu.setTitle(str(_("&Export")))
        self._update_recent()

    def _update_recent(self, _settings: object = None) -> None:
        self.recent_menu.clear()
        recent = self.controller.recent_files()
        for entry in recent:
            act = self.recent_menu.addAction(entry.replace("&", "&&"))
            act.triggered.connect(lambda _checked=False, p=entry: self.controller.open(p))
        data = self.controller.recent_data_files()
        if recent and data:
            self.recent_menu.addSeparator()
        for entry in data:
            act = self.recent_menu.addAction(entry.replace("&", "&&"))
            act.setObjectName("recent-data-file")
            act.triggered.connect(lambda _checked=False, p=entry: self.controller.open_data(p))
        self.recent_menu.setEnabled(bool(recent or data))


def install(app: AppController, window: MainWindow) -> None:
    controller = ProjectController(app, window)
    ProjectMenu(controller, window)
    window.project = controller
    controller.path_changed.connect(window.set_project_path)
