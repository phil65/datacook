"""App settings (pydantic, JSON in the platformdirs config dir; Qt-free)."""

import contextlib
import json
import logging
import os
from typing import TYPE_CHECKING, Any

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
        """Read the settings file; recover valid fields on partial errors, backup if damaged."""
        path = path or default_path()
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return cls()
        except OSError as e:
            logger.warning("ignoring unreadable settings file %s: %s", path, e)
            return cls()
        try:
            return cls.model_validate_json(raw)
        except ValidationError as e:
            return cls._recover(path, raw, e)
        except ValueError as e:
            _backup(path, raw)
            logger.warning("ignoring invalid settings file %s: %s", path, e)
            return cls()

    @classmethod
    def _recover(cls, path: pathlib.Path, raw: bytes, first_error: ValidationError) -> AppSettings:
        """Back up `path`, drop or clamp only invalid entries, and preserve valid settings."""
        _backup(path, raw)
        try:
            data = json.loads(raw)
        except ValueError, RecursionError:
            logger.warning("ignoring invalid settings file %s: %s", path, first_error)
            return cls()
        if not isinstance(data, dict):
            logger.warning("ignoring invalid settings file %s: %s", path, first_error)
            return cls()
        error: ValidationError | None = first_error
        dropped: list[str] = []
        for _ in range(10):
            if error is None:
                break
            changed = _strip_invalid(data, error, dropped)
            if not changed:
                break
            try:
                recovered = cls.model_validate(data)
            except ValidationError as next_error:
                error = next_error
            else:
                logger.warning(
                    "recovered settings from %s (backup saved; ignored %s)",
                    path,
                    ", ".join(dropped),
                )
                return recovered
        logger.warning("ignoring invalid settings file %s: %s", path, first_error)
        return cls()

    def save(self, path: pathlib.Path | None = None) -> None:
        path = path or default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")


def _backup(path: pathlib.Path, raw: bytes) -> None:
    """Save a copy of a damaged settings file next to it (best effort)."""
    backup = path.with_name(f"{path.name}.bak")
    with contextlib.suppress(OSError):
        backup.write_bytes(raw)


def _strip_invalid(data: dict[str, Any], error: ValidationError, dropped: list[str]) -> bool:
    """Remove or fail-close only the invalid entries named in `error`."""
    changed = False
    for err in error.errors():
        loc = err.get("loc", ())
        if not loc:
            continue
        field = loc[0]
        if not isinstance(field, str) or field not in data:
            continue
        if (
            field in {"custom_agents", "agent_env"}
            and len(loc) >= 2  # noqa: PLR2004
            and isinstance(data[field], dict)
        ):
            key = loc[1]
            if not isinstance(key, str) or key not in data[field]:
                continue
            entry = data[field][key]
            if (
                err.get("type") == "extra_forbidden"
                and len(loc) == 3  # noqa: PLR2004
                and isinstance(entry, dict)
                and isinstance(loc[2], str)
                and loc[2] in entry
            ):
                del entry[loc[2]]
                dropped.append(f"{field}.{key}.{loc[2]}")
                changed = True
            elif field == "agent_env":
                # Fail-closed: an unreadable env policy must not silently pass API keys on.
                if isinstance(entry, dict) and len(loc) > 2:  # noqa: PLR2004
                    entry.pop(str(loc[2]), None)  # what is valid stays, e.g. `drop`
                    entry["own_login"] = True
                else:
                    data[field][key] = {"own_login": True}
                dropped.append(f"{field}.{key}")
                changed = True
            else:
                del data[field][key]
                dropped.append(f"{field}.{key}")
                changed = True
            continue
        if field in {"agent_code", "agent_history"}:
            # Fail-closed: an invalid value must not silently switch these on again.
            data[field] = False
        elif field == "agent_env":  # not even a mapping: no agent we know gets API keys
            custom = data.get("custom_agents")
            known = [f"custom:{key}" for key in custom] if isinstance(custom, dict) else []
            if isinstance(agent := data.get("agent"), str):
                known.append(agent)
            data[field] = {key: {"own_login": True} for key in known}
        else:
            del data[field]
        dropped.append(field)
        changed = True
    return changed
