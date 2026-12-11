"""A pandas plotting backend that records the calls (tests of generated plot code).

`pd.options.plotting.backend = "tests.plot_backend"`: `df.plot.line(...)` and friends end
up in `plot(data, kind=..., **kwargs)`; no matplotlib needed.
"""

from typing import Any


CALLS: list[tuple[Any, str, dict[str, Any]]] = []


def plot(data: Any, kind: str, **kwargs: Any) -> str:
    CALLS.append((data, kind, kwargs))
    return "ax"
