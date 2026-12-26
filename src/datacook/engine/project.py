"""Project files: the node tree as JSON (op records incl. reader specs, versioned).

```json
{"format": "datacook-project", "version": 1,
 "nodes": [{"id": "...", "op": "read_csv", "params": {...}, "parents": [],
            "name": null, "comment": null,
            "plots": [{"plot": "histogram", "params": {...}}]}, ...]}
```
`plots` (a node's saved plots, `plots.PlotRecord.to_json`) is left out when empty.
Loading creates nodes only; nothing is computed or executed until a frame is requested.
"""

import json
import pathlib
from typing import TYPE_CHECKING, Any

from datacook.engine import trust
from datacook.engine.plots import PlotRecord


if TYPE_CHECKING:
    from datacook.engine.session import Session

FORMAT = "datacook-project"
SUFFIX = ".datacook"
VERSION = 1


class ProjectError(ValueError):
    pass


def to_dict(session: Session) -> dict[str, Any]:
    nodes = [
        {
            "id": node.id,
            **node.record.to_json(),
            "parents": list(node.parents),
            "name": node.name,
            "comment": node.comment,
        }
        | ({"plots": [plot.to_json() for plot in node.plots]} if node.plots else {})
        for node in session.nodes()
    ]
    return {"format": FORMAT, "version": VERSION, "nodes": nodes}


def from_dict(session: Session, data: Any) -> list[str]:
    """Add the project's nodes; returns the ids of steps loaded as custom code.

    A filter or formula whose expression does more than compute on the table becomes a
    "Custom code" step with the same call (`trust.record_from_file`).
    """
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ProjectError("not a DataCook project")
    version = data.get("version")
    if type(version) is not int or not (1 <= version <= VERSION):
        msg = f"unsupported project version {version!r} (supported: <= {VERSION})"
        raise ProjectError(msg)
    nodes = data.get("nodes")
    if not isinstance(nodes, list):
        raise ProjectError("invalid project: 'nodes' must be a list")
    converted: list[str] = []
    for entry in nodes:
        if not isinstance(entry, dict):
            raise ProjectError("invalid project: each node entry must be an object")
        try:
            record, as_code = trust.record_from_file(entry, session.registry)
        except (KeyError, TypeError, ValueError) as e:
            msg = f"node {entry.get('id')!r}: {e}"
            raise ProjectError(msg) from e
        plots = entry.get("plots", [])
        try:
            if not isinstance(plots, list):
                raise TypeError("'plots' must be a list")  # noqa: TRY301
            plot_records = [PlotRecord.from_json(plot) for plot in plots]
        except (KeyError, TypeError, ValueError) as e:
            msg = f"node {entry.get('id')!r}: plot: {e}"
            raise ProjectError(msg) from e
        parents = entry.get("parents", [])
        if not isinstance(parents, list) or not isinstance(entry.get("id"), str):
            msg = f"node {entry.get('id')!r}: invalid 'id' or 'parents'"
            raise ProjectError(msg)
        session.add(
            record,
            parents,
            name=entry.get("name"),
            comment=entry.get("comment"),
            node_id=entry["id"],
            plots=plot_records,
        )
        if as_code:
            converted.append(entry["id"])
    return converted


def dumps(session: Session) -> str:
    return json.dumps(to_dict(session), indent=2, ensure_ascii=False)


def save(session: Session, path: str | pathlib.Path) -> None:
    pathlib.Path(path).write_text(dumps(session) + "\n", encoding="utf-8")


def read(path: str | pathlib.Path) -> Any:
    """The file's data for `from_dict`."""
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, RecursionError) as e:
        msg = f"not a DataCook project: {e}"
        raise ProjectError(msg) from e


def load(session: Session, path: str | pathlib.Path) -> list[str]:
    """Add the project's nodes to `session` (usually an empty one); see `from_dict`."""
    return from_dict(session, read(path))
