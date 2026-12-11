"""Fakes for LangfuseTracer tests: record a call tree, no server, no network."""

from __future__ import annotations

import contextlib
import itertools
import threading

_seq = itertools.count(1)
_stack: list[dict] = []  # active fake_propagate attributes


@contextlib.contextmanager
def fake_propagate(**kw):
    _stack.append(kw)
    try:
        yield
    finally:
        _stack.pop()


def _active_propagate() -> dict:
    merged: dict = {}
    for d in _stack:
        merged.update(d)
    return merged


class FakeObservation:
    def __init__(self, kw: dict, parent: FakeObservation | None = None, owner=None):
        self.kw = kw
        self.parent = parent
        self.owner = owner
        self.children: list[FakeObservation] = []
        self.updates: list[dict] = []
        self.trace_io: list[dict] = []
        self.created_seq = next(_seq)
        self.ended_seq: int | None = None
        self.propagated = _active_propagate()

    @property
    def name(self):
        return self.kw["name"]

    @property
    def as_type(self):
        return self.kw.get("as_type")

    @property
    def ended(self) -> bool:
        return self.ended_seq is not None

    def merged(self) -> dict:
        out = dict(self.kw)
        for u in self.updates:
            out.update(u)
        return out

    def start_observation(self, **kw):
        child = FakeObservation(kw, parent=self, owner=self.owner)
        self.children.append(child)
        self.owner.all.append(child)
        return child

    def update(self, **kw):
        self.updates.append(kw)
        return self

    def set_trace_io(self, **kw):
        self.trace_io.append(kw)
        return self

    def end(self, **kw):
        self.ended_seq = next(_seq)


class FakeLangfuse:
    def __init__(self):
        self.roots: list[FakeObservation] = []
        self.all: list[FakeObservation] = []
        self.scores: list[dict] = []
        self.flushes = 0
        self.shutdowns = 0
        self.fail_start = False
        self.flush_block: threading.Event | None = None

    def start_observation(self, **kw):
        if self.fail_start:
            raise RuntimeError("langfuse down")
        obs = FakeObservation(kw, owner=self)
        self.roots.append(obs)
        self.all.append(obs)
        return obs

    def create_score(self, **kw):
        self.scores.append(kw)

    def flush(self):
        self.flushes += 1
        if self.flush_block is not None:
            self.flush_block.wait(10)

    def shutdown(self):
        self.shutdowns += 1
