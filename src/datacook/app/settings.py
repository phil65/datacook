"""App settings (pydantic, JSON in the platformdirs config dir; Qt-free)."""

import logging
import os
from typing import TYPE_CHECKING

import platformdirs
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from datacook.app.agentconfig import AgentEnvPolicy, CustomAgent


if TYPE_CHECKING:
    import pathlib


logger = logging.getLogger(__name__)


def default_path() -> pathlib.Path:
    return platformdirs.user_config_path("DataCook", appauthor=False) / "settings.json"


class AppSettings(BaseModel):
    """User settings; `AppState.settings` holds the active (frozen) instance."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    preview_rows: int = Field(200, ge=1)
    """Rows computed / shown for a params preview."""
    selection_debounce_ms: int = Field(80, ge=0)
    """Selecting a node that is not cached starts computing after this rest time."""
    preview_debounce_ms: int = Field(200, ge=0)
    """Debounce of the params form (`PydanticForm`) before a preview starts."""
    code_debounce_ms: int = Field(600, ge=0)
    memory_budget: int | None = None
    """Frame cache budget in bytes (`None`: engine default, 25 % of RAM)."""
    compute_threads: int = Field(default_factory=lambda: min(4, os.cpu_count() or 1), ge=1)
    view_threads: int = Field(2, ge=1)
    color_scale: bool = False
    """Colour numeric cells of the data view by value (View > Colour numbers by value).

    Replaces `color_values` (default on, no UI to change it): an old settings file's value
    is ignored, so every user starts with the plain table.
    """
    language: str | None = None
    """`None`: system language."""
    recent_files: tuple[str, ...] = ()
    """Recent project files, newest first (File > Open recent, start screen)."""
    recent_data_files: tuple[str, ...] = ()
    """Recent data files opened with the reader dialog, newest first."""
    window_geometry: str | None = None
    """Main window geometry (`QMainWindow.saveGeometry`, base64), saved on close."""
    window_state: str | None = None
    """Dock layout (`QMainWindow.saveState`, base64), saved on close."""
    recent_ops: tuple[str, ...] = ()
    """Op ids of the last added steps, newest first (operations panel: "Recently used")."""
    recipe_folder: str | None = None
    """Recipe library folder (`None`: `recipes` in the user data dir)."""
    agent_port: int = Field(8742, ge=0, le=65535)
    """Port of "Serve to agents" on 127.0.0.1 (0: a free one; taken: a free one too)."""
    agent_token: str | None = None
    """Bearer token agents send (made on the first start, kept so their config stays valid)."""
    agent_code: bool = True
    """Agents may run Python code: custom code steps and the console tools."""
    agent: str | None = None
    """The agent dock's agent: `"registry:<id>"` (ACP registry) or `"custom:<id>"`."""
    agent_name: str | None = None
    """Display name of a registry agent (its entry is fetched again when it starts)."""
    custom_agents: dict[str, CustomAgent] = Field(default_factory=dict)
    """Agents the user added (setup dialog "Custom…"): id -> command or URL."""
    agent_history: bool = True
    """The agent dock keeps each project's conversations (texts, tool names, no table data)
    in the user data dir (`app/agenthistory.py`); off: nothing new is kept."""
    agent_env: dict[str, AgentEnvPolicy] = Field(default_factory=dict)
    """Per agent (choice key `registry:<id>` / `custom:<id>`): environment variables a local
    agent does not get ("Use the agent's own login", "Don't pass these variables")."""
    plot_backend: str = "pyqtgraph"
    """Renderer of the Plot dock: `"pyqtgraph"` or `"fastplotlib"` (GPU, extra `gpuplots`)."""
    gpu_plot_points: int = Field(10_000_000, ge=0)
    """The GPU renderer draws lines / scatters with up to this many points unreduced (every
    row; more: reduced to the pixels like pyqtgraph). 0: always reduce."""
    trusted_code: tuple[str, ...] = ()
    """Fingerprints (`engine.trust.fingerprint`) of file code the user ran or saved, newest
    first: opening a project / applying a recipe with this code does not ask again."""

    @classmethod
    def load(cls, path: pathlib.Path | None = None) -> AppSettings:
        """Read the settings file; defaults if it is missing or invalid."""
        path = path or default_path()
        try:
            return cls.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return cls()
        except (OSError, ValidationError, ValueError) as e:
            logger.warning("ignoring invalid settings file %s: %s", path, e)
            return cls()

    def save(self, path: pathlib.Path | None = None) -> None:
        path = path or default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
