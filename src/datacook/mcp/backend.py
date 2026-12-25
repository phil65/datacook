"""Where the agent tools act: a headless session, or the running app (`app.agentserver`).

The tools (`mcp.tools`) read the engine `Session` directly (thread-safe) and compute on the
calling worker thread. Tree changes go through the backend:

- `call(fn)` runs `fn` where the tree may be changed: the headless backend runs it right
  away, the app's backend on the GUI thread (the tool's worker thread waits).
- `begin(applied, label)` (inside `call`): the batch's edits ran, now its steps compute.
- `commit(applied, label)` (inside `call`): their results were checked. Headless: nothing to
  do; the app puts the edits on its undo stack as one step.
- `discard(applied)` (inside `call`): a step failed, take the edits back. The app keeps them
  (returns False) if the user already works with them.
- `selection()`: the user's current step and column in the app (headless: none).
- `follow(node_id)`: the agent's last added step becomes the current one (the app selects
  it only while the user looks at that line of steps).
- `recipe_library()` / `recipes_changed()`: the recipe library (headless: the folder of the
  app's settings; the app: the Recipes dock's) and the note that the agent saved one.
- `plot_saved(node_id, index)` (inside `call`): the agent saved a plot (the app shows it in
  the Plot dock when that step is the current one); `render_plot(data, width, height)`: a
  PNG of prepared plot data (headless: matplotlib, `engine.plots.image`; the app: its own
  renderer on the GUI thread).
"""

from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING
lazy import json
lazy import pathlib

from datacook.engine import edits, project, trust
lazy from datacook.app.settings import AppSettings
lazy from datacook.core.application import DATA_DIR
lazy from datacook.engine.plots import image
lazy from datacook.engine.recipes import RecipeLibrary
lazy from datacook.engine.session import Session


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from datacook.engine.edits import Edit
    from datacook.engine.plots import PlotData
    from datacook.engine.registry import Registry
    from datacook.mcp.console import Console


@dataclass(frozen=True, slots=True)
class Selection:
    step: str | None = None
    column: str | None = None


@dataclass(frozen=True, slots=True)
class Opened:
    """A project opened by the agent: its steps, code steps not run yet, steps made code."""

    steps: int
    blocked: tuple[str, ...]
    converted: tuple[str, ...]


class Backend:
    """Base: the session plus the policy flags; subclasses decide where changes run."""

    session: Session
    can_open_projects: bool = True
    name: str = "headless"

    def __init__(self, *, allow_code: bool = True) -> None:
        self.batch_lock = threading.Lock()
        """One batch (apply, compute, commit or revert) at a time."""
        self._allow_code = allow_code

    @property
    def allow_code(self) -> bool:
        """Agents may add steps that run their own code (`Op.user_code`); `--no-code`: no."""
        return self._allow_code

    def call[T](self, fn: Callable[[], T]) -> T:
        raise NotImplementedError

    def post(self, fn: Callable[[], object]) -> None:
        """Run `fn` on the mutation thread without waiting (fallback revert on timeout)."""
        self.call(fn)

    def begin(self, applied: Sequence[Edit], label: str) -> None:
        """Inside `call`: the edits ran; `commit` or `discard` follows."""

    def discard(self, applied: Sequence[Edit]) -> bool:
        """Inside `call`: revert the applied edits; False if they have to stay."""
        edits.revert_all(self.session, applied)
        return True

    def commit(self, applied: Sequence[Edit], label: str) -> None:
        """Inside `call`: keep the applied edits (the app: one undo step)."""

    def selection(self) -> Selection:
        return Selection()

    def follow(self, node_id: str) -> None:
        """Inside `call`: the agent's newest step becomes the current one."""

    def current(self) -> str | None:
        """The step tools use when none is given."""
        return self.selection().step

    def approved(self, steps: Sequence[trust.CodeStep]) -> bool:
        """Code from a file the user approved (in the app: settings' `trusted_code`)."""
        return not steps

    def open_project(self, path: pathlib.Path) -> Opened:
        raise NotImplementedError

    def save_project(self, path: pathlib.Path) -> None:
        project.save(self.session, path)

    def console(self) -> Console | None:
        """The IPython console agents run code in; None without the `console` extra."""
        return None

    def recipe_library(self) -> RecipeLibrary:
        """The recipe library: `AppSettings.recipe_folder`, else `recipes` in the data dir."""
        folder = AppSettings.load().recipe_folder
        return RecipeLibrary(
            pathlib.Path(folder) if folder else DATA_DIR / "recipes", self.session.registry
        )

    def recipes_changed(self) -> None:
        """The agent saved a recipe in the library."""

    def plot_saved(self, node_id: str, index: int) -> None:
        """Inside `call`: the agent saved or changed plot `index` of the step."""

    def can_render_plots(self) -> bool:
        return image.available()

    def render_plot(self, data: PlotData, width: int, height: int) -> bytes:
        """A PNG of the plot data (matplotlib; ImportError without it)."""
        return image.render_png(data, width, height)

    def close(self) -> None:
        """The server ends: stop what it started (the console's kernel)."""


class HeadlessBackend(Backend):
    """A session of its own (`datacook-app mcp`); changes run on the tool's thread."""

    def __init__(
        self,
        session: Session | None = None,
        *,
        allow_code: bool = True,
        registry: Registry | None = None,
        recipe_folder: pathlib.Path | None = None,
    ) -> None:
        super().__init__(allow_code=allow_code)
        self.session = session if session is not None else Session(registry=registry)
        self.recipe_folder = recipe_folder
        """The recipe library (None: the app's, see `Backend.recipe_library`)."""
        self._lock = threading.RLock()
        self._current: str | None = None
        self._console: Console | None = None

    def console(self) -> Console | None:
        """A kernel of its own (started on first use); None without the `console` extra."""
        from datacook import kernel

        with self._lock:
            if self._console is None and kernel.available():
                from datacook.mcp.console import HeadlessConsole

                self._console = HeadlessConsole(self.session)
            return self._console

    def recipe_library(self) -> RecipeLibrary:
        if self.recipe_folder is None:
            return super().recipe_library()
        return RecipeLibrary(self.recipe_folder, self.session.registry)

    def close(self) -> None:
        with self._lock:
            console, self._console = self._console, None
        if console is not None:
            console.close()

    def call[T](self, fn: Callable[[], T]) -> T:
        with self._lock:
            return fn()

    def follow(self, node_id: str) -> None:
        self._current = node_id

    def current(self) -> str | None:
        if self._current is not None and self._current in self.session:
            return self._current
        nodes = self.session.nodes()
        return nodes[-1].id if nodes else None

    def approved(self, steps: Sequence[trust.CodeStep]) -> bool:
        """No code, or code the user approved in the app (its settings file)."""
        if not steps:
            return True
        settings = AppSettings.load()
        return trust.fingerprint(steps) in settings.trusted_code

    def open_project(self, path: pathlib.Path, *, run_code: bool = False) -> Opened:
        """Replace the tree with the project's steps; code not approved stays blocked.

        `run_code`: the user started the server with `--trust-project-code` for this file.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        registry = self.session.registry
        with Session(registry=registry) as scratch:  # a broken file leaves the tree alone
            converted = project.from_dict(scratch, data)
            code = trust.session_code_steps(scratch.nodes(), registry)
        hold = bool(code) and not run_code and not self.approved(code)

        def load() -> int:
            self.session.clear()
            project.from_dict(self.session, data)
            if hold:
                self.session.block_code(step.key for step in code)
            nodes = self.session.nodes()
            self._current = nodes[-1].id if nodes else None
            return len(nodes)

        count = self.call(load)
        return Opened(count, self.session.blocked_ids(), tuple(converted))


def is_project(path: str | pathlib.Path) -> bool:
    return pathlib.Path(path).suffix.lower() == project.SUFFIX
