"""Which code from files the user approved (`AppSettings.trusted_code`; Qt-free).

The fingerprints come from `engine.trust.fingerprint` (the code of the steps, not the
file). Approved: the user chose "Run code" for it, or saved it in this app (a project
without blocked steps, a recipe made from the session).
"""

from typing import TYPE_CHECKING

from datacook.engine import trust


if TYPE_CHECKING:
    from collections.abc import Sequence

    from datacook.app.settings import AppSettings
    from datacook.engine.trust import CodeStep


MAX_TRUSTED = 500
"""Fingerprints kept (the oldest are dropped)."""


def is_trusted(settings: AppSettings, steps: Sequence[CodeStep]) -> bool:
    """No code at all, or code the user approved before."""
    return not steps or trust.fingerprint(steps) in settings.trusted_code


def remembered(settings: AppSettings, *step_lists: Sequence[CodeStep]) -> tuple[str, ...]:
    """`settings.trusted_code` with the fingerprints of `step_lists` (newest first)."""
    new = [trust.fingerprint(steps) for steps in step_lists if steps]
    return tuple(dict.fromkeys([*new, *settings.trusted_code]))[:MAX_TRUSTED]
