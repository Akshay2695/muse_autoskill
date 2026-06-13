"""Unit tests for SandboxHandle — mocked Docker, no real daemon required."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch, call
import pytest

from sandbox.sandbox import SandboxHandle


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_handle(container_id: str = "abc123def456", holds_semaphore: bool = False) -> SandboxHandle:
    """Build a SandboxHandle backed by a fully-mocked Docker container."""
    container = MagicMock()
    container.id = container_id
    return SandboxHandle(
        sandbox_id="testsandbox",
        container=container,
        _holds_semaphore=holds_semaphore,
    )


# ---------------------------------------------------------------------------
# C4 regression: close() must always attempt remove even when stop() fails
# ---------------------------------------------------------------------------

def test_close_calls_stop_then_remove():
    handle = make_handle()
    handle.close()
    handle.container.stop.assert_called_once_with(timeout=5)
    handle.container.remove.assert_called_once_with(force=True)


def test_close_attempts_remove_when_stop_raises():
    handle = make_handle()
    handle.container.stop.side_effect = RuntimeError("container not running")

    handle.close()  # must not raise

    # remove() must still be attempted despite stop() failing
    handle.container.remove.assert_called_once_with(force=True)


def test_close_uses_lowlevel_api_when_remove_raises():
    handle = make_handle(container_id="deadbeef0000")
    handle.container.stop.return_value = None
    handle.container.remove.side_effect = RuntimeError("device busy")

    mock_docker_client = MagicMock()

    with patch("sandbox.sandbox._get_docker_client", return_value=mock_docker_client):
        handle.close()

    # Low-level force-remove must be attempted with the correct container ID
    mock_docker_client.api.remove_container.assert_called_once_with(
        "deadbeef0000", force=True
    )


def test_close_is_idempotent():
    """Calling close() twice must not trigger stop/remove a second time."""
    handle = make_handle()
    handle.close()
    handle.close()  # second call should be a no-op

    handle.container.stop.assert_called_once()
    handle.container.remove.assert_called_once()


def test_close_skips_remove_when_remove_false():
    handle = make_handle()
    handle.close(remove=False)

    handle.container.stop.assert_called_once()
    handle.container.remove.assert_not_called()


def test_close_does_not_raise_when_both_stop_and_remove_fail():
    handle = make_handle(container_id="cafe1234")
    handle.container.stop.side_effect = RuntimeError("boom")
    handle.container.remove.side_effect = RuntimeError("also boom")

    mock_docker_client = MagicMock()
    # Even the low-level API fails
    mock_docker_client.api.remove_container.side_effect = RuntimeError("truly broken")

    with patch("sandbox.sandbox._get_docker_client", return_value=mock_docker_client):
        handle.close()  # must not raise — errors are logged, never propagated

    assert handle._closed is True


def test_closed_flag_set_before_cleanup_prevents_reentry():
    """_closed is set before stop/remove so re-entrant close() calls are no-ops."""
    calls: list[str] = []

    handle = make_handle()

    def _stop_and_reenter(**kwargs):
        calls.append("stop")
        handle.close()  # re-entrant — should be a no-op immediately

    handle.container.stop.side_effect = _stop_and_reenter

    handle.close()

    assert calls == ["stop"]
    # remove() should still have been called from the original close()
    handle.container.remove.assert_called_once()


# ---------------------------------------------------------------------------
# H3 regression: process-global semaphore limits concurrent containers
# ---------------------------------------------------------------------------

def test_close_releases_semaphore_when_holds_semaphore_true():
    """close() must release the semaphore when _holds_semaphore is True."""
    import sandbox.sandbox as sb_mod

    sem = threading.Semaphore(1)
    sem.acquire()  # exhaust the semaphore so release brings it back to 1

    handle = make_handle(holds_semaphore=True)

    with patch.object(sb_mod, "_SANDBOX_SEMAPHORE", sem):
        handle.close()

    # After release, a new acquire must succeed immediately (non-blocking)
    acquired = sem.acquire(blocking=False)
    assert acquired, "Semaphore was not released by close()"
    sem.release()


def test_close_does_not_release_semaphore_when_holds_semaphore_false():
    """close() must not release the semaphore when _holds_semaphore is False."""
    import sandbox.sandbox as sb_mod

    release_calls: list[str] = []
    mock_sem = MagicMock()
    mock_sem.release.side_effect = lambda: release_calls.append("released")

    handle = make_handle(holds_semaphore=False)

    with patch.object(sb_mod, "_SANDBOX_SEMAPHORE", mock_sem):
        handle.close()

    assert release_calls == [], "Semaphore released even though _holds_semaphore was False"


def test_close_releases_semaphore_exactly_once_on_double_close():
    """Double-closing a handle must release the semaphore only once."""
    import sandbox.sandbox as sb_mod

    release_calls: list[str] = []
    mock_sem = MagicMock()
    mock_sem.release.side_effect = lambda: release_calls.append("released")

    handle = make_handle(holds_semaphore=True)

    with patch.object(sb_mod, "_SANDBOX_SEMAPHORE", mock_sem):
        handle.close()
        handle.close()  # second call — must be a no-op

    assert len(release_calls) == 1, (
        f"Expected semaphore released exactly once; got {len(release_calls)}"
    )


def test_semaphore_released_when_stop_fails():
    """Semaphore must still be released even when stop() raises."""
    import sandbox.sandbox as sb_mod

    release_calls: list[str] = []
    mock_sem = MagicMock()
    mock_sem.release.side_effect = lambda: release_calls.append("released")

    handle = make_handle(holds_semaphore=True)
    handle.container.stop.side_effect = RuntimeError("container not running")

    with patch.object(sb_mod, "_SANDBOX_SEMAPHORE", mock_sem):
        handle.close()

    assert release_calls == ["released"]


def test_create_sandbox_respects_semaphore_limit(tmp_path):
    """create_sandbox must block when the semaphore is exhausted (capacity=1)."""
    import sandbox.sandbox as sb_mod

    # Patch semaphore to capacity 1 and acquire it manually so it's already full.
    blocking_sem = threading.Semaphore(1)
    blocking_sem.acquire()  # pre-acquire → next acquire will block

    mock_container = MagicMock()
    mock_container.id = "deadbeef"

    mock_docker = MagicMock()
    mock_docker.containers.run.return_value = mock_container
    mock_docker.networks.get.return_value.disconnect.return_value = None

    create_was_called = threading.Event()
    handle_holder: list = []

    def _do_create():
        with patch.object(sb_mod, "_SANDBOX_SEMAPHORE", blocking_sem), \
             patch.object(sb_mod, "_get_docker_client", return_value=mock_docker), \
             patch.object(sb_mod.SandboxHandle, "run", return_value=MagicMock(exit_code=0, stdout="", stderr="")):
            h = sb_mod.create_sandbox()
            handle_holder.append(h)
            create_was_called.set()

    t = threading.Thread(target=_do_create, daemon=True)
    t.start()

    # The thread should block because the semaphore is exhausted.
    # Wait briefly — if it sets the event too quickly the semaphore guard is broken.
    finished_early = create_was_called.wait(timeout=0.15)
    assert not finished_early, "create_sandbox() returned before the semaphore was released"

    # Release the semaphore — the thread should proceed now.
    blocking_sem.release()
    finished = create_was_called.wait(timeout=5.0)
    assert finished, "create_sandbox() never unblocked after semaphore release"

    t.join(timeout=2.0)
    if handle_holder:
        h = handle_holder[0]
        h._holds_semaphore = False  # prevent double-release during GC

