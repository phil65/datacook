"""Session: the node tree plus on-demand materialisation under a memory budget.

Event and threading contract (the app's views build on this):

- **State.** The tree is a dict of immutable `Node` snapshots, replaced on every edit. All
  tree and cache state is guarded by one lock (`threading.RLock`); there is no module-level
  mutable state, so a session works the same with or without the GIL. Getters return
  snapshots (nodes, tuples), safe to keep on any thread.
- **Generations.** Each node has a `generation` that changes whenever its data changes
  (its params or an ancestor's params were edited). Generations come from one session-wide
  monotonic counter, so a value is never reused: a node removed and re-added with the same
  id (undo of a delete) gets a new one. Results are tagged with the generation they were
  computed for; a result whose generation is no longer current is *stale*: it is not cached
  and no `MATERIALIZED` event is sent for it. `Request.is_stale()` tells a view to drop a
  late result (for previews: if one of the parents changed).
- **Events.** `subscribe(callback)` registers a plain callable that receives `Event`s:
  ADDED, REMOVED (node + descendants), CHANGED (params/name/comment), MOVED (new parents,
  `reparent` / `remove_step`), INVALIDATED (edited or moved node + descendants),
  MATERIALIZED (node, generation), EVICTED (memory budget), ERROR (node, exception).
  Callbacks run synchronously on the thread that caused the event (a worker thread for
  materialisation) and never while the lock is held, so they may call back into the
  session. A GUI must marshal them to its own thread (e.g. a queued Qt signal).
  Exceptions in callbacks are logged, not raised.
- **Materialisation.** `materialize(node_id)` computes synchronously on the calling
  thread (parents first, from the cache where possible). Concurrent requests for the same
  node and generation share one computation (waiters get its frame or its exception).
  `request(node_id)` runs it on the session's executor and returns a `Request` (a future
  with cooperative cancellation: checked between steps of a chain, an op that already runs
  finishes first).
- **Code from files.** `block_code(ids)` keeps steps whose code the user has not approved
  from running (`engine.trust`): computing them, the steps after them or a preview of their
  record raises `trust.CodeBlocked` (an `OpError`, recorded and sent as ERROR like any
  failure) until `unblock_code()`, which invalidates them.
- **Lock scope.** The lock is held only for dict / cache bookkeeping, never while an op
  runs, a reader does IO, a frame is measured or code is generated, so getters (`get`,
  `summary`, `error`, `memory`, ...) stay O(1)-ish for a GUI thread while workers compute.
- **Freeing frames.** Frames leaving the cache (remove, edit, drop, eviction) are let go
  after the lock: by `release(frames)` if the session was given one, else on the calling
  thread. Freeing a large frame takes ~0.15 s per GiB (its buffers are unmapped) and
  releases the GIL, so the app passes a callable that frees them on a thread of its own:
  removing or editing steps on the GUI thread then never waits for it.
- **Cache.** LRU under `memory_budget` bytes; shared copy-on-write buffers are counted once.
  Pinned nodes (`pin`/`unpin`, e.g. the selected node and its parent) are not evicted.
  Summaries (shape, schema, bytes) survive eviction until the node's generation changes.
- **Previews.** `evaluate(record, parents)` computes a candidate op (e.g. a params form
  with unsaved edits) on committed parents without touching the tree;
  `request_evaluate` does the same on the executor; its `Request.is_stale()` is true once a
  parent was edited or removed after the request was made. With `head=n` only the first `n`
  rows are returned, and ops that can compute them without the rest (`Op.apply_head`:
  sort = top-k, filters = only the first matches taken, element-wise text / date ops on the
  first rows) do so: such a result is a head only and must never stand in for a node's
  full frame.
  The full result of the last evaluation (ops with inputs only) is kept while it fits in the
  budget without evicting anything: when a node with the same record on the same parents (same
  generations) is materialised next, i.e. the preview is committed, it is used instead of
  computing the op again. Only full results are kept, never a head from `apply_head`. It counts
  in `memory().used` (not as a cached node), is evicted first like any old frame, and
  `drop_evaluated()` releases it (preview closed, "Free memory").
"""

from dataclasses import dataclass
import logging
import os
import threading
from typing import TYPE_CHECKING, Any, Self
lazy import concurrent.futures

import pydantic

from datacook.engine.events import Event, EventKind
lazy from datacook.engine import codegen, frames, node as node_mod, parser, restructure, trust
lazy from datacook.engine.cache import FrameCache
lazy from datacook.engine.ops import OpError, default_ops


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from datacook.engine.frames import Frame, FrameSummary
    from datacook.engine.node import Node
    from datacook.engine.ops import Op, OpRecord, Params
    from datacook.engine.plots import PlotRecord
    from datacook.engine.registry import Registry


logger = logging.getLogger(__name__)

type Callback = Callable[[Event], Any]


class Cancelled(Exception):  # noqa: N818
    """A request was cancelled."""


def default_budget() -> int:
    """25 % of physical memory (2 GiB if it cannot be determined)."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError, ValueError, OSError:
        return 2 * 2**30
    return max(total // 4, 256 * 2**20)


@dataclass(frozen=True, slots=True)
class MemoryStats:
    used: int
    budget: int
    cached_nodes: int
    pinned_nodes: int


class _Token:
    """Cooperative cancellation flag."""

    __slots__ = ("_event",)

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise Cancelled


class Request:
    """Handle for an asynchronous materialisation (see `Session.request`)."""

    def __init__(
        self,
        session: Session,
        node_id: str | None,
        generation: int | None,
        future: concurrent.futures.Future[Frame],
        token: _Token,
        parent_generations: Mapping[str, int] | None = None,
    ) -> None:
        self.session = session
        self.node_id = node_id
        self.generation = generation
        self.parent_generations = dict(parent_generations or {})
        """For previews (`request_evaluate`): the parents' generations at request time."""
        self.future = future
        self._token = token

    def cancel(self) -> None:
        self._token.cancel()
        self.future.cancel()

    @property
    def cancelled(self) -> bool:
        return self._token.cancelled

    def done(self) -> bool:
        return self.future.done()

    def result(self, timeout: float | None = None) -> Frame:
        return self.future.result(timeout)

    def is_stale(self) -> bool:
        """True if the node (for previews: a parent) changed or was removed since the request."""
        expected = dict(self.parent_generations)
        if self.node_id is not None and self.generation is not None:
            expected[self.node_id] = self.generation
        current = self.session.generations(expected)
        return any(current.get(nid) != gen for nid, gen in expected.items())

    def add_done_callback(self, fn: Callable[[Request], Any]) -> None:
        # The future keeps its callbacks: a closure holding this request (and `fn`, which
        # often holds it too) would be a reference cycle future -> callback -> request ->
        # future, so the result frame would wait for the cyclic gc (in the app: on the GUI
        # thread). One-shot box: emptied when the callback runs.
        box: list[Any] = [self, fn]

        def call(_future: object) -> None:
            if box:
                request, callback = box
                box.clear()
                callback(request)

        self.future.add_done_callback(call)


_EVALUATED = "\0evaluated"
"""Cache key of the kept preview result (never a node id: those are generated)."""


@dataclass(frozen=True, slots=True)
class _Evaluated:
    """What the kept preview result was computed from (see `Session._keep_evaluated`)."""

    record: OpRecord
    parents: tuple[str, ...]
    generations: tuple[int, ...]


@dataclass(slots=True)
class _Inflight:
    """One running computation of a node; waiters read its outcome after `done`."""

    generation: int
    done: threading.Event
    frame: Frame | None = None
    error: BaseException | None = None


class _Lock:
    """The session's re-entrant lock, freeing frames after it.

    Frames the cache let go of while it was held are handed to `release` (or dropped) after
    the outermost `with` released it.
    """

    __slots__ = ("_cache", "_depth", "_lock", "_release")

    def __init__(self, cache: FrameCache, release: Callable[[list[Frame]], object] | None) -> None:
        self._lock = threading.RLock()
        self._cache = cache
        self._release = release
        self._depth = 0  # only changed while the lock is held

    def __enter__(self) -> None:
        self._lock.acquire()
        self._depth += 1

    def __exit__(self, *exc: object) -> None:
        self._depth -= 1
        released = self._cache.take_released() if self._depth == 0 else None
        self._lock.release()
        if released and self._release is not None:
            try:
                self._release(released)
            except Exception:
                logger.exception("cannot hand frames to the release callable")


def _same_value(a: Any, b: Any) -> bool:
    """Typed equality so `0` / `False` and `1` / `True` (and `0` / `0.0`) are distinct."""
    if isinstance(a, (bool, int, float)) and isinstance(b, (bool, int, float)):
        return type(a) is type(b) and bool(a == b)
    if isinstance(a, pydantic.BaseModel) and isinstance(b, pydantic.BaseModel):
        return type(a) is type(b) and all(
            _same_value(getattr(a, k), getattr(b, k)) for k in type(a).model_fields
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_same_value(x, y) for x, y in zip(a, b, strict=True))
        )
    return bool(a == b)


def _same_record(a: OpRecord, b: OpRecord) -> bool:
    return a.op_id == b.op_id and _same_value(a.params, b.params)


class Session:
    def __init__(
        self,
        *,
        memory_budget: int | None = None,
        registry: Registry[type[Op]] | None = None,
        executor: concurrent.futures.Executor | None = None,
        release: Callable[[list[Frame]], object] | None = None,
    ) -> None:
        """A session; `release(frames)` frees the frames that left the cache.

        For example on another thread (`frames.clear()` there); default: they are freed on
        the thread that dropped them, after the lock.
        """
        self.registry = registry if registry is not None else default_ops()
        self._nodes: dict[str, Node] = {}
        self._children: dict[str, list[str]] = {}
        self._cache = FrameCache(memory_budget if memory_budget is not None else default_budget())
        self._lock = _Lock(self._cache, release)
        self._summaries: dict[str, tuple[int, FrameSummary]] = {}
        self._errors: dict[str, tuple[int, BaseException]] = {}
        self._inflight: dict[str, _Inflight] = {}
        self._evaluated: _Evaluated | None = None
        self._blocked: dict[str, OpRecord] = {}  # node id -> the record whose code waits
        self._generation = 0  # session-wide counter, see `_next_generation`
        self._callbacks: tuple[Callback, ...] = ()
        self._executor = executor
        self._own_executor = False
        self._closed = False

    # --- lifecycle ---------------------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            self._closed = True
            executor, own = self._executor, self._own_executor
            self._executor, self._own_executor = None, False
        if executor is not None and own:
            executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            self._evaluated = None
            self._cache.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def executor(self) -> concurrent.futures.Executor:
        with self._lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="datacook-session"
                )
                self._own_executor = True
            return self._executor

    # --- events ------------------------------------------------------------------------
    def subscribe(self, callback: Callback) -> Callable[[], None]:
        """Register an event callback; returns a function that unsubscribes it."""
        with self._lock:
            self._callbacks = (*self._callbacks, callback)

        def unsubscribe() -> None:
            with self._lock:
                self._callbacks = tuple(c for c in self._callbacks if c is not callback)

        return unsubscribe

    def _emit(self, *events: Event) -> None:
        callbacks = self._callbacks
        for event in events:
            for callback in callbacks:
                try:
                    callback(event)
                except Exception:
                    logger.exception("session event callback failed: %s", event)

    # --- tree --------------------------------------------------------------------------
    def get(self, node_id: str) -> Node | None:
        with self._lock:
            return self._nodes.get(node_id)

    def generations(self, node_ids: Iterable[str]) -> dict[str, int]:
        """Current generation of each existing node in `node_ids` (one consistent snapshot)."""
        with self._lock:
            return {nid: n.generation for nid in node_ids if (n := self._nodes.get(nid))}

    def _next_generation(self) -> int:
        """A generation never handed out before in this session (call under the lock)."""
        self._generation += 1
        return self._generation

    def __getitem__(self, node_id: str) -> Node:
        with self._lock:
            return self._nodes[node_id]

    def __contains__(self, node_id: object) -> bool:
        with self._lock:
            return node_id in self._nodes

    def __len__(self) -> int:
        with self._lock:
            return len(self._nodes)

    def nodes(self) -> tuple[Node, ...]:
        """All nodes, parents before children (insertion order)."""
        with self._lock:
            return tuple(self._nodes.values())

    def roots(self) -> tuple[Node, ...]:
        with self._lock:
            return tuple(n for n in self._nodes.values() if not n.parents)

    def children(self, node_id: str) -> tuple[Node, ...]:
        with self._lock:
            return tuple(self._nodes[c] for c in self._children.get(node_id, ()))

    def descendants(self, node_id: str) -> tuple[str, ...]:
        """Ids of all nodes depending on `node_id` (breadth first, without it)."""
        with self._lock:
            return tuple(self._descendants(node_id))

    def _descendants(self, node_id: str) -> list[str]:
        seen: dict[str, None] = {}
        queue = list(self._children.get(node_id, ()))
        while queue:
            nid = queue.pop(0)
            if nid not in seen:
                seen[nid] = None
                queue.extend(self._children.get(nid, ()))
        return list(seen)

    def ancestors(self, node_id: str) -> tuple[Node, ...]:
        """The node and everything it depends on, parents before children."""
        with self._lock:
            order: dict[str, None] = {}

            def visit(nid: str) -> None:
                if nid in order:
                    return
                for p in self._nodes[nid].parents:
                    visit(p)
                order[nid] = None

            visit(node_id)
            return tuple(self._nodes[n] for n in order)

    def op(self, node: Node | str) -> type[Op]:
        record = (self[node] if isinstance(node, str) else node).record
        return self.registry[record.op_id]

    def add(
        self,
        record: OpRecord,
        parents: Sequence[Node | str] = (),
        *,
        name: str | None = None,
        comment: str | None = None,
        node_id: str | None = None,
        plots: Sequence[PlotRecord] = (),
    ) -> Node:
        op = self.registry[record.op_id]
        parent_ids = tuple(p if isinstance(p, str) else p.id for p in parents)
        if not op.takes(len(parent_ids)):
            msg = f"{op.id} takes {op.inputs_text()} input(s), got {len(parent_ids)}"
            raise ValueError(msg)
        if not isinstance(record.params, op.Params):
            msg = f"params of {op.id} must be {op.Params.__qualname__}"
            raise TypeError(msg)
        with self._lock:
            missing = [p for p in parent_ids if p not in self._nodes]
            if missing:
                msg = f"unknown parent node(s): {missing}"
                raise KeyError(msg)
            nid = node_id or node_mod.new_id()
            if nid in self._nodes:
                msg = f"node id {nid!r} exists"
                raise ValueError(msg)
            node = node_mod.Node(
                nid,
                record,
                parent_ids,
                name=name,
                comment=comment,
                generation=self._next_generation(),
                plots=tuple(plots),
            )
            self._nodes[nid] = node
            self._children[nid] = []
            for p in dict.fromkeys(parent_ids):
                self._children[p].append(nid)
        self._emit(Event(EventKind.ADDED, (nid,), node.generation))
        return node

    def update(
        self,
        node_id: str,
        record: OpRecord | None = None,
        *,
        params: Params | None = None,
        name: str | None = None,
        comment: str | None = None,
        plots: Sequence[PlotRecord] | None = None,
    ) -> Node:
        """Edit a node. New params invalidate it and all its descendants."""
        events: list[Event] = []
        with self._lock:
            node = self._nodes[node_id]
            if params is not None:
                record = type(node.record)(node.record.op_id, params)
            changes: dict[str, Any] = {}
            if name is not None:
                changes["name"] = name or None
            if comment is not None:
                changes["comment"] = comment or None
            if plots is not None and tuple(plots) != node.plots:
                changes["plots"] = tuple(plots)
            invalidated: list[str] = []
            if record is not None and not _same_record(record, node.record):
                op = self.registry[record.op_id]
                if not op.takes(len(node.parents)) or not isinstance(record.params, op.Params):
                    msg = f"record does not fit node {node_id} ({op.id})"
                    raise ValueError(msg)
                changes["record"] = record
                invalidated = [node_id, *self._descendants(node_id)]
            if not changes:
                return node
            self._invalidate(invalidated)
            node = self._nodes[node_id].evolve(**changes)
            self._nodes[node_id] = node
            events.append(Event(EventKind.CHANGED, (node_id,), node.generation))
            if invalidated:
                events.append(Event(EventKind.INVALIDATED, tuple(invalidated), node.generation))
        self._emit(*events)
        return node

    def _invalidate(self, node_ids: Iterable[str]) -> None:
        """New generations, nothing cached (lock held; the caller emits INVALIDATED)."""
        for nid in node_ids:
            n = self._nodes[nid]
            self._nodes[nid] = n.evolve(generation=self._next_generation())
            self._cache.discard(nid)
            self._summaries.pop(nid, None)
            self._errors.pop(nid, None)

    def remove(self, node_id: str) -> tuple[str, ...]:
        """Remove a node and all its descendants; returns the removed ids."""
        with self._lock:
            removed = (node_id, *self._descendants(node_id))
            for nid in removed:
                node = self._nodes.pop(nid)
                self._children.pop(nid, None)
                for p in dict.fromkeys(node.parents):
                    if p in self._children:
                        self._children[p].remove(nid)
                self._cache.discard(nid)
                self._summaries.pop(nid, None)
                self._errors.pop(nid, None)
        self._emit(Event(EventKind.REMOVED, removed))
        return removed

    def reparent(self, node_id: str, parents: Sequence[Node | str]) -> Node:
        """Give a node new parents (as many as before); invalidates it and its descendants.

        The node and its descendants move behind their new parents in `nodes()` order if
        needed, so "parents before children" still holds.
        """
        parent_ids = tuple(p if isinstance(p, str) else p.id for p in parents)
        with self._lock:
            node = self._nodes[node_id]
            if len(parent_ids) != len(node.parents):
                msg = f"{node.op_id} takes {len(node.parents)} input(s), got {len(parent_ids)}"
                raise ValueError(msg)
            missing = [p for p in parent_ids if p not in self._nodes]
            if missing:
                msg = f"unknown parent node(s): {missing}"
                raise KeyError(msg)
            descendants = self._descendants(node_id)
            if node_id in parent_ids or set(parent_ids) & set(descendants):
                msg = f"re-parenting {node_id} would create a cycle"
                raise ValueError(msg)
            if parent_ids == node.parents:
                return node
            for p in dict.fromkeys(node.parents):
                self._children[p] = [c for c in self._children[p] if c != node_id]
            for p in dict.fromkeys(parent_ids):
                self._children[p].append(node_id)
            self._nodes[node_id] = node.evolve(parents=parent_ids)
            invalidated = [node_id, *descendants]
            self._move_behind_parents(node_id, invalidated)
            for nid in invalidated:
                self._nodes[nid] = self._nodes[nid].evolve(generation=self._next_generation())
                self._cache.discard(nid)
                self._summaries.pop(nid, None)
                self._errors.pop(nid, None)
            node = self._nodes[node_id]
        self._emit(
            Event(EventKind.MOVED, (node_id,), node.generation),
            Event(EventKind.INVALIDATED, tuple(invalidated), node.generation),
        )
        return node

    def _move_behind_parents(self, node_id: str, subtree: Sequence[str]) -> None:
        """Keep insertion order topological: move `subtree` to the end if a parent is later."""
        order = {nid: i for i, nid in enumerate(self._nodes)}
        if all(order[p] < order[node_id] for p in self._nodes[node_id].parents):
            return
        members = set(subtree)
        for nid in [n for n in self._nodes if n in members]:  # keeps their relative order
            self._nodes[nid] = self._nodes.pop(nid)

    def remove_step(self, node_id: str) -> Node:
        """Delete one step and hand its children to its parent; returns the removed node.

        Raises `restructure.StepError` for sources, merges and (when the parent's schema is
        known) children that use columns the parent does not have.
        """
        parent = restructure.check_remove_step(self, node_id)
        node = self[node_id]
        for child in self.children(node_id):
            self.reparent(child.id, [parent if p == node_id else p for p in child.parents])
        self.remove(node_id)
        return node

    def clear(self) -> None:
        for root in self.roots():
            if root.id in self:
                self.remove(root.id)
        self.unblock_code()

    # --- code from files (`engine.trust`) ----------------------------------------------
    def block_code(self, node_ids: Iterable[str]) -> None:
        """Do not compute these steps with their current records until `unblock_code`.

        Computing a blocked step (or a step after it) raises `trust.CodeBlocked`; so does
        `evaluate` of its record (a preview). The id stays blocked when the step is edited
        (an edit of code the user has not approved is not an approval) or removed (undo
        re-adds the same id). Results already computed for them are dropped. Ids not in the
        tree are ignored.
        """
        with self._lock:
            ids = [nid for nid in node_ids if nid in self._nodes]
            for nid in ids:
                self._blocked[nid] = self._nodes[nid].record
            invalidated = list(
                dict.fromkeys(i for nid in ids for i in (nid, *self._descendants(nid)))
            )
            self._invalidate(invalidated)
            self._evaluated = None
            self._cache.discard(_EVALUATED)
            generation = self._generation
        if invalidated:
            self._emit(Event(EventKind.INVALIDATED, tuple(invalidated), generation))

    def unblock_code(self, node_ids: Iterable[str] | None = None) -> tuple[str, ...]:
        """Allow blocked steps (default: all); they and the steps after them recompute.

        Returns the ids of the steps in the tree that were blocked.
        """
        with self._lock:
            ids = list(self._blocked) if node_ids is None else list(node_ids)
            released = [nid for nid in ids if self._is_blocked(nid)]
            for nid in ids:
                self._blocked.pop(nid, None)
            invalidated = list(
                dict.fromkeys(i for nid in released for i in (nid, *self._descendants(nid)))
            )
            self._invalidate(invalidated)
            generation = self._generation
        if invalidated:
            self._emit(Event(EventKind.INVALIDATED, tuple(invalidated), generation))
        return tuple(released)

    def blocked_ids(self) -> tuple[str, ...]:
        """Steps in the tree whose code waits for `unblock_code` (tree order)."""
        with self._lock:
            return tuple(nid for nid in self._nodes if self._is_blocked(nid))

    def blocked_records(self) -> tuple[OpRecord, ...]:
        """The records whose code waits, also of blocked steps removed meanwhile (undo)."""
        with self._lock:
            return tuple(self._blocked.values())

    def _is_blocked(self, node_id: str) -> bool:
        return node_id in self._blocked and node_id in self._nodes

    def _check_blocked(self, node: Node | None, record: OpRecord) -> None:
        with self._lock:
            blocked = (
                node.id in self._blocked
                if node is not None
                else record in self._blocked.values()
                or any(self._nodes[nid].record == record for nid in self.blocked_ids())
            )
        if blocked:
            msg = f"{record.op_id}: the code of this step from a file was not run yet"
            raise trust.CodeBlocked(msg)

    # --- cache -------------------------------------------------------------------------
    @property
    def memory_budget(self) -> int:
        return self._cache.budget

    def set_memory_budget(self, budget: int) -> None:
        with self._lock:
            evicted = self._cache.set_budget(budget)
        self._emit_evicted(evicted)

    def memory(self) -> MemoryStats:
        with self._lock:
            keys = self._cached_node_ids()
            pinned = sum(1 for k in self._nodes if self._cache.is_pinned(k))
            return MemoryStats(self._cache.used, self._cache.budget, len(keys), pinned)

    def cached_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._cached_node_ids())

    def _cached_node_ids(self) -> list[str]:
        keys = self._cache.keys()
        if _EVALUATED in keys:
            keys.remove(_EVALUATED)
        return keys

    def drop_evaluated(self) -> None:
        """Release the kept result of the last preview evaluation (see "Previews")."""
        with self._lock:
            self._evaluated = None
            self._cache.discard(_EVALUATED)

    def is_cached(self, node_id: str) -> bool:
        with self._lock:
            node = self._nodes.get(node_id)
            return node is not None and self._cache.has(node_id, node.generation)

    def pin(self, node_id: str) -> None:
        """Keep the node's frame in the cache (counted pins)."""
        with self._lock:
            self._cache.pin(node_id)

    def unpin(self, node_id: str) -> None:
        with self._lock:
            evicted = self._cache.unpin(node_id)
        self._emit_evicted(evicted)

    def drop(self, *node_ids: str) -> None:
        """Drop the nodes' cached frames (recomputed on demand), all under one lock hold."""
        with self._lock:
            dropped = [nid for nid in node_ids if self._cache.discard(nid)]
        self._emit_evicted(dropped)

    def _emit_evicted(self, evicted: Sequence[str]) -> None:
        evicted = [k for k in evicted if k != _EVALUATED]
        if evicted:
            self._emit(Event(EventKind.EVICTED, tuple(evicted)))

    # --- results -----------------------------------------------------------------------
    def summary(self, node_id: str) -> FrameSummary | None:
        """Shape, schema and size of the node's frame, if it was computed (no compute)."""
        with self._lock:
            node = self._nodes.get(node_id)
            entry = self._summaries.get(node_id)
            if node is None or entry is None or entry[0] != node.generation:
                return None
            return entry[1]

    def error(self, node_id: str) -> BaseException | None:
        """The exception of the last failed computation of the node's current generation."""
        with self._lock:
            node = self._nodes.get(node_id)
            entry = self._errors.get(node_id)
            if node is None or entry is None or entry[0] != node.generation:
                return None
            return entry[1]

    def window(
        self,
        node_id: str,
        start: int,
        stop: int,
        columns: Sequence[str] | None = None,
    ) -> Frame:
        """Rows `start:stop` of the node's frame (computes it if needed)."""
        return frames.window(self.materialize(node_id), start, stop, columns)

    def materialize(self, node_id: str) -> Frame:
        """The node's frame, from the cache or computed on this thread."""
        return self._materialize(node_id, None)

    def _materialize(self, node_id: str, token: _Token | None) -> Frame:
        while True:
            with self._lock:
                node = self._nodes[node_id]
                frame = self._cache.get(node_id, node.generation)
                if frame is not None:
                    return frame
                inflight = self._inflight.get(node_id)
                if inflight is None or inflight.generation != node.generation:
                    inflight = _Inflight(node.generation, threading.Event())
                    self._inflight[node_id] = inflight
                    break
            # another thread computes the same node and generation: wait for its outcome
            while not inflight.done.wait(0.05):
                if token is not None:
                    token.check()
            if inflight.frame is not None:
                return inflight.frame
            if isinstance(inflight.error, OpError):
                # a new exception per waiter: tracebacks are not shared between threads
                raise type(inflight.error)(*inflight.error.args) from inflight.error
            if inflight.error is not None:
                raise inflight.error
            # the computing thread was cancelled: look again (and maybe compute ourselves)
        completed = False
        try:
            try:
                frame = self._compute(node, token)
                # measure outside the lock (walks every column / buffer)
                buffers = frames.buffers(frame)
                summary = frames.summary(frame, buffers)
            except Cancelled:
                self._abandon(node_id, inflight)
                completed = True
                raise
            except Exception as e:
                with self._lock:
                    fresh = self._is_current(node)
                    if fresh:
                        self._errors[node_id] = (node.generation, e)
                    inflight.error = e
                    self._release(node_id, inflight)
                inflight.done.set()
                completed = True
                if fresh:
                    self._emit(Event(EventKind.ERROR, (node_id,), node.generation, e))
                raise
            except BaseException:  # SystemExit from custom code, KeyboardInterrupt, ...
                self._abandon(node_id, inflight)
                completed = True
                raise
            evicted: list[str] = []
            with self._lock:
                # cache the result *before* waiters wake up, in one locked section with
                # releasing the in-flight entry, so nobody sees neither and computes again
                fresh = self._is_current(node)
                if fresh:
                    evicted = self._cache.put(node_id, node.generation, frame, buffers)
                    self._summaries[node_id] = (node.generation, summary)
                    self._errors.pop(node_id, None)
                inflight.frame = frame
                self._release(node_id, inflight)
            inflight.done.set()
            completed = True
            if fresh:
                self._emit(Event(EventKind.MATERIALIZED, (node_id,), node.generation))
            self._emit_evicted(evicted)
            return frame
        finally:
            if not completed:
                self._abandon(node_id, inflight)

    def _compute(self, node: Node, token: _Token | None) -> Frame:
        self._check_blocked(node, node.record)
        if (kept := self._take_evaluated(node)) is not None:
            return kept
        inputs = [self._materialize(p, token) for p in node.parents]
        if token is not None:
            token.check()
        return self._apply(node.record, inputs)

    def _is_current(self, node: Node) -> bool:
        if self._closed:
            return False
        current = self._nodes.get(node.id)
        return current is not None and current.generation == node.generation

    def _abandon(self, node_id: str, inflight: _Inflight) -> None:
        """End a computation without an outcome: waiters look again (and may compute)."""
        with self._lock:
            self._release(node_id, inflight)
        inflight.done.set()

    def _release(self, node_id: str, inflight: _Inflight) -> None:
        if self._inflight.get(node_id) is inflight:
            del self._inflight[node_id]

    def _apply(self, record: OpRecord, inputs: Sequence[Frame]) -> Frame:
        op = self.registry[record.op_id]
        args = [frames.ensure_backend(f, op.backend) for f in inputs]
        try:
            return op.apply(record.params, *args)
        except OpError:
            raise
        except Exception as e:
            raise OpError(f"{op.id}: {type(e).__name__}: {e}") from e

    def _apply_head(self, record: OpRecord, inputs: Sequence[Frame], n: int) -> Frame | None:
        """The op's first `n` rows via `Op.apply_head`; None: compute the full op."""
        op = self.registry[record.op_id]
        args = [frames.ensure_backend(f, op.backend) for f in inputs]
        try:
            return op.apply_head(record.params, n, *args)
        except OpError:
            raise
        except Exception as e:
            raise OpError(f"{op.id}: {type(e).__name__}: {e}") from e

    def _take_evaluated(self, node: Node) -> Frame | None:
        """The kept preview result if it was computed for exactly this node's inputs."""
        with self._lock:
            kept = self._evaluated
            if (
                kept is None
                or not _same_record(kept.record, node.record)
                or kept.parents != node.parents
            ):
                return None
            generations = tuple(
                n.generation if (n := self._nodes.get(p)) else -1 for p in node.parents
            )
            frame = self._cache.get(_EVALUATED, 0) if generations == kept.generations else None
            self._evaluated = None
            self._cache.discard(_EVALUATED)
            return frame

    def _keep_evaluated(
        self, record: OpRecord, parents: Sequence[str], generations: Mapping[str, int], frame: Frame
    ) -> None:
        """Keep a preview's full result for its commit, if it fits without evicting."""
        if not parents or len(generations) != len(set(parents)):
            return  # readers (the file may change) / a parent was removed meanwhile
        buffers = frames.buffers(frame)  # outside the lock
        with self._lock:
            self._evaluated = None
            self._cache.discard(_EVALUATED)
            if self._closed or not self._cache.fits(buffers):
                return
            current = tuple(n.generation if (n := self._nodes.get(p)) else -1 for p in parents)
            expected = tuple(generations[p] for p in parents)
            if current != expected:
                return  # a parent changed while the op ran: the result is already stale
            self._cache.put(_EVALUATED, 0, frame, buffers)
            self._evaluated = _Evaluated(record, tuple(parents), expected)

    def request(self, node_id: str) -> Request:
        """Materialise on the executor; returns a cancellable handle."""
        with self._lock:
            generation = self._nodes[node_id].generation
        token = _Token()
        future = self.executor.submit(self._materialize, node_id, token)
        return Request(self, node_id, generation, future, token)

    def evaluate(
        self,
        record: OpRecord,
        parents: Sequence[Node | str] = (),
        *,
        head: int | None = None,
    ) -> Frame:
        """Compute a candidate op on committed parents (preview); see "Previews"."""
        return self._evaluate(record, parents, head, None)

    def _evaluate(
        self,
        record: OpRecord,
        parents: Sequence[Node | str],
        head: int | None,
        token: _Token | None,
    ) -> Frame:
        ids = [p if isinstance(p, str) else p.id for p in parents]
        self._check_blocked(None, record)
        generations = self.generations(ids)  # before the inputs: see `_keep_evaluated`
        inputs = [self._materialize(p, token) for p in ids]
        if token is not None:
            token.check()
        if head is not None and (part := self._apply_head(record, inputs, head)) is not None:
            self.drop_evaluated()  # an older full result is not this evaluation's
            return part  # a head only: never kept or reused as a node's full frame
        result = self._apply(record, inputs)
        if token is None or not token.cancelled:
            self._keep_evaluated(record, ids, generations, result)
        if head is None:
            return result
        sliced = frames.window(result, 0, head)
        return frames.compact(sliced) if len(result) > head else sliced

    def request_evaluate(
        self,
        record: OpRecord,
        parents: Sequence[Node | str] = (),
        *,
        head: int | None = None,
    ) -> Request:
        ids = [p if isinstance(p, str) else p.id for p in parents]
        with self._lock:
            missing = [p for p in ids if p not in self._nodes]
            if missing:
                msg = f"unknown parent node(s): {missing}"
                raise KeyError(msg)
            generations = {p: self._nodes[p].generation for p in ids}
        token = _Token()
        future = self.executor.submit(self._evaluate, record, ids, head, token)
        return Request(self, None, None, future, token, generations)

    # --- code --------------------------------------------------------------------------
    def code(self, node_ids: Iterable[str] | None = None, *, plots: bool = False) -> str:
        """Python script computing the given nodes (default: the whole tree).

        `plots`: with the nodes' saved plots (matplotlib), ending in `plt.show()`.
        """
        return self.render_code(node_ids, plots=plots).text

    def render_code(
        self, node_ids: Iterable[str] | None = None, *, plots: bool = False
    ) -> codegen.Script:
        """Script plus the line span of each node's block (`codegen.render`)."""
        with self._lock:
            nodes = dict(self._nodes)
        return codegen.render(nodes, self.registry, targets=node_ids, plots=plots)

    def import_script(self, text: str) -> list[Node]:
        """Parse a script (see `parser.parse`) and add its steps as new nodes."""
        parsed = parser.parse(text, self.registry)
        created: list[Node] = []
        for step in parsed.steps:
            parents = [created[i] for i in step.parents]
            created.append(self.add(step.record, parents, name=step.name))
        return created
