"""Shared fixtures for the iterate run tests."""

import pytest

from tests.loop.iterate._fixtures import (
    FakeBench,
    install_fake_bench,
    stub_improved_samples,
    write_iterate_session,
)
from tests.loop.iterate._hooks import HookScripts
from tests.session.records._fixtures import settled_history


@pytest.fixture
def fake_bench(monkeypatch: pytest.MonkeyPatch) -> FakeBench:
    """A fake bench process that fails any command until the test sets what it reports."""
    return install_fake_bench(monkeypatch)


@pytest.fixture
def open_repo(repo: str) -> str:
    """A fresh open session on disk, no history, what the bench reports left to the test."""
    write_iterate_session(repo)
    return repo


@pytest.fixture
def settled(repo: str, fake_bench: FakeBench) -> str:
    """A settled session on disk — one kept iteration — with the bench reporting an improvement."""
    write_iterate_session(repo, settled_history())
    stub_improved_samples(fake_bench, repo)
    return repo


@pytest.fixture
def hooks_setup(settled: str) -> tuple[str, str, HookScripts]:
    """A settled session, its experiment worktree, and a hook-script builder scoped to it."""
    hooks = HookScripts(settled)
    return settled, hooks.experiment_dir, hooks
