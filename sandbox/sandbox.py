"""
Docker sandbox lifecycle abstraction.

The paper (§3.2, Appendix C) isolates every skill execution and test run in
its own sandbox.  Each sandbox is an ephemeral Docker container with:

  /sandbox/inputs/   — files uploaded by the agent
  /sandbox/outputs/  — files produced by scripts (pulled back by download)

Public API mirrors the tool names the agent uses in its ReAct loop:
  create_sandbox()      → SandboxHandle
  sandbox_run()         → SandboxRunResult
  sandbox_upload()      → uploads a file into /sandbox/inputs/
  sandbox_download()    → pulls a file from /sandbox/outputs/
  close_sandbox()       → stops + removes the container

All methods are synchronous; Docker SDK calls are blocking.
"""

from __future__ import annotations

import io
import logging
import os
import tarfile
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import docker  # docker-py
from docker.errors import DockerException, NotFound
from docker.models.containers import Container

from config import (
    EXEC_CODE_TIMEOUT_SECONDS,
    MAX_CONCURRENT_SANDBOXES,
    SANDBOX_IMAGE,
    SANDBOX_INPUT_DIR,
    SANDBOX_OUTPUT_DIR,
    SANDBOX_WORK_DIR,
    TERMINAL_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)

# Process-global semaphore that caps the number of simultaneously live Docker
# containers.  Acquired before a container is created; released in close().
# Prevents runaway skill_create calls from exhausting Docker resources.
_SANDBOX_SEMAPHORE: threading.Semaphore = threading.Semaphore(MAX_CONCURRENT_SANDBOXES)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class SandboxRunResult:
    """Outcome of a single sandbox_run() call."""
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def success(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def __str__(self) -> str:
        status = "OK" if self.success else f"FAIL(exit={self.exit_code})"
        if self.timed_out:
            status = "TIMEOUT"
        out = self.stdout.strip()
        err = self.stderr.strip()
        parts = [f"[{status}]"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# SandboxHandle
# ---------------------------------------------------------------------------

@dataclass
class SandboxHandle:
    """
    Handle to a running Docker sandbox container.

    Do not construct directly — use create_sandbox() instead.
    """
    sandbox_id: str
    container: Container
    image: str = SANDBOX_IMAGE
    _closed: bool = field(default=False, repr=False)
    # True when this handle holds one slot of _SANDBOX_SEMAPHORE.
    # Released exactly once in close(); never released by direct construction.
    _holds_semaphore: bool = field(default=False, repr=False)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(
        self,
        command: str,
        *,
        workdir: str = SANDBOX_WORK_DIR,
        timeout: int = EXEC_CODE_TIMEOUT_SECONDS,
        env: Optional[dict[str, str]] = None,
    ) -> SandboxRunResult:
        """
        Execute *command* inside the container via exec_run.

        Parameters
        ----------
        command : shell command string (passed to /bin/sh -c)
        workdir : working directory inside the container
        timeout : seconds before the exec is forcibly killed
        env     : additional environment variables
        """
        self._require_open()
        logger.debug("sandbox_run [%s]: %s", self.sandbox_id[:8], command[:120])

        env_list: Optional[list[str]] = (
            [f"{k}={v}" for k, v in env.items()] if env else None
        )

        def _exec():
            return self.container.exec_run(
                cmd=["/bin/sh", "-c", command],
                workdir=workdir,
                environment=env_list,
                demux=True,
            )

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_exec)
                try:
                    exit_code, output = future.result(timeout=timeout)
                except FuturesTimeout:
                    logger.warning(
                        "sandbox_run timed out after %ds: %s", timeout, command[:80]
                    )
                    return SandboxRunResult(
                        exit_code=1, stdout="", stderr="Command timed out.", timed_out=True
                    )
            stdout_bytes, stderr_bytes = output if output else (b"", b"")
            stdout = (stdout_bytes or b"").decode("utf-8", errors="replace")
            stderr = (stderr_bytes or b"").decode("utf-8", errors="replace")
            return SandboxRunResult(exit_code=exit_code, stdout=stdout, stderr=stderr)
        except Exception as exc:
            logger.error("sandbox_run error: %s", exc)
            return SandboxRunResult(
                exit_code=1, stdout="", stderr=str(exc), timed_out=False
            )

    def run_with_timeout(
        self,
        command: str,
        timeout: int = EXEC_CODE_TIMEOUT_SECONDS,
        **kwargs,
    ) -> SandboxRunResult:
        """
        Wrap the command in the shell `timeout` utility for hard time-boxing.
        Falls back gracefully if `timeout` is not available in the image.
        """
        wrapped = f"timeout {timeout} /bin/sh -c {_shell_quote(command)}"
        result = self.run(wrapped, timeout=timeout + 5, **kwargs)
        if result.exit_code == 124:
            result.timed_out = True
        return result

    # ------------------------------------------------------------------
    # Upload / download
    # ------------------------------------------------------------------

    def upload(self, local_path: Path, *, remote_name: Optional[str] = None) -> str:
        """
        Upload *local_path* into /sandbox/inputs/ inside the container.

        Returns the full remote path the file was placed at.
        """
        self._require_open()
        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(f"upload: local file not found: {local_path}")

        remote_name = remote_name or local_path.name
        remote_path = f"{SANDBOX_INPUT_DIR}/{remote_name}"

        # Ensure the inputs directory exists
        self.run(f"mkdir -p {SANDBOX_INPUT_DIR}")

        # Build an in-memory tar archive containing the single file
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            tar.add(str(local_path), arcname=remote_name)
        buf.seek(0)

        self.container.put_archive(SANDBOX_INPUT_DIR, buf.read())
        logger.debug("Uploaded %s → %s", local_path, remote_path)
        return remote_path

    def upload_content(self, content: str, remote_name: str) -> str:
        """
        Write *content* (a string) to *remote_name* inside the container.

        *remote_name* may be a plain filename or an absolute path.
        The parent directory is created automatically.
        Returns the full remote path.
        """
        import base64
        import posixpath
        self._require_open()

        remote_path = remote_name if remote_name.startswith("/") else f"{SANDBOX_INPUT_DIR}/{remote_name}"
        parent_dir = posixpath.dirname(remote_path)

        # Ensure parent directory exists
        self.run(f"mkdir -p {parent_dir}")

        # Write via base64 to avoid shell quoting issues with arbitrary content
        b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
        self.run(f"echo {_shell_quote(b64)} | base64 -d > {_shell_quote(remote_path)}")

        logger.debug("Uploaded content → %s (%d bytes)", remote_path, len(content))
        return remote_path

    def download(self, remote_path: str, local_dir: Path) -> Path:
        """
        Pull *remote_path* from the container into *local_dir*.

        Returns the path of the downloaded file on the host.
        """
        self._require_open()
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)

        try:
            bits, stat = self.container.get_archive(remote_path)
        except NotFound:
            raise FileNotFoundError(
                f"download: remote path not found in container: {remote_path}"
            )

        buf = io.BytesIO(b"".join(bits))
        with tarfile.open(fileobj=buf) as tar:
            tar.extractall(path=str(local_dir))

        filename = Path(remote_path).name
        local_path = local_dir / filename
        logger.debug("Downloaded %s → %s", remote_path, local_path)
        return local_path

    # ------------------------------------------------------------------
    # Install packages on the fly
    # ------------------------------------------------------------------

    def pip_install(self, *packages: str) -> SandboxRunResult:
        """Install one or more Python packages inside the sandbox."""
        pkg_str = " ".join(packages)
        return self.run(
            f"pip install --quiet {pkg_str}",
            timeout=TERMINAL_TIMEOUT_SECONDS,
        )

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------

    def close(self, *, remove: bool = True) -> None:
        """Stop and optionally remove the container.

        Stop and remove are attempted as *independent* operations so that a
        failure in ``stop()`` never prevents a ``remove()`` attempt.  If
        ``remove()`` also fails, a last-ditch force-remove via the low-level
        Docker API is attempted so the container is never left dangling.
        The global ``_SANDBOX_SEMAPHORE`` slot is released in a ``finally``
        block so it is freed regardless of stop/remove failures.
        """
        if self._closed:
            return
        # Mark closed immediately — if any call below re-enters close(), it
        # becomes a no-op rather than starting a second cleanup cycle.
        self._closed = True

        try:
            self.container.stop(timeout=5)
        except Exception as exc:
            logger.warning(
                "sandbox stop() failed for %s: %s — attempting remove anyway.",
                self.sandbox_id[:8],
                exc,
            )

        if not remove:
            logger.debug("Closed sandbox %s (container kept)", self.sandbox_id[:8])
            self._release_semaphore()
            return

        container_id = self.container.id
        try:
            self.container.remove(force=True)
            logger.debug("Closed sandbox %s", self.sandbox_id[:8])
        except Exception as exc:
            logger.warning(
                "sandbox remove() failed for %s: %s — attempting low-level force-remove.",
                self.sandbox_id[:8],
                exc,
            )
            try:
                _get_docker_client().api.remove_container(container_id, force=True)
                logger.debug(
                    "Force-removed container %s via low-level API.", container_id[:12]
                )
            except Exception as api_exc:
                logger.error(
                    "Low-level force-remove also failed for container %s: %s — "
                    "container may leak.",
                    container_id[:12],
                    api_exc,
                )
        finally:
            self._release_semaphore()

    def _release_semaphore(self) -> None:
        """Release the global semaphore slot exactly once."""
        if self._holds_semaphore:
            self._holds_semaphore = False
            _SANDBOX_SEMAPHORE.release()

    def __enter__(self) -> "SandboxHandle":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ------------------------------------------------------------------
    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                f"Sandbox {self.sandbox_id[:8]} is already closed."
            )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_sandbox(
    *,
    image: str = SANDBOX_IMAGE,
    sandbox_id: Optional[str] = None,
    extra_mounts: Optional[list[dict]] = None,
    allow_network: bool = False,
) -> SandboxHandle:
    """
    Spin up a new Docker container and return a SandboxHandle.

    The container starts with an idle command (/bin/sh sleeping) so it
    remains alive for multiple exec_run calls until close_sandbox() is
    called.

    Parameters
    ----------
    image          : Docker image to use (default: SANDBOX_IMAGE from config)
    sandbox_id     : optional identifier; a UUID hex is generated if not provided
    extra_mounts   : list of Docker volume mount dicts to pass to run()
    allow_network  : if True, the container gets outbound internet access.
                     Use only for skills that must reach external URLs (e.g.
                     download-file). Defaults to False (network_mode="none").
    """
    sandbox_id = sandbox_id or uuid.uuid4().hex
    client = _get_docker_client()

    volumes = extra_mounts or []

    # Acquire the process-global semaphore before creating the container.
    # This blocks if MAX_CONCURRENT_SANDBOXES containers are already running,
    # preventing unbounded Docker resource consumption under parallel skill_create
    # calls.  The slot is released in SandboxHandle.close() via _release_semaphore().
    _SANDBOX_SEMAPHORE.acquire()

    # Always start with bridge networking so that pip install can reach PyPI.
    # Network isolation for test execution is applied AFTER pip install by
    # disconnecting the container from the bridge network (see below).
    startup_cmd = (
        f"/bin/sh -c 'mkdir -p {SANDBOX_INPUT_DIR} {SANDBOX_OUTPUT_DIR} && sleep infinity'"
    )

    try:
        container: Container = client.containers.run(
            image=image,
            command=startup_cmd,
            detach=True,
            remove=False,  # we remove explicitly in close()
            name=f"autoskill-{sandbox_id[:12]}",
            volumes=volumes,
            # Security: drop capabilities; network handled below
            cap_drop=["ALL"],
            network_mode="bridge",
            mem_limit="512m",
            cpu_period=100_000,
            cpu_quota=50_000,   # 50% of one CPU
        )
    except DockerException as exc:
        _SANDBOX_SEMAPHORE.release()
        raise RuntimeError(f"Failed to create sandbox container: {exc}") from exc

    handle = SandboxHandle(
        sandbox_id=sandbox_id,
        container=container,
        image=image,
        _holds_semaphore=True,
    )

    try:
        # Belt-and-suspenders: ensure dirs exist
        handle.run(f"mkdir -p {SANDBOX_INPUT_DIR} {SANDBOX_OUTPUT_DIR}", workdir="/tmp")

        # Pre-install pytest and requests while network is available.
        pip_result = handle.run(
            "pip install --quiet pytest requests", workdir="/tmp", timeout=120
        )
        if pip_result.exit_code != 0:
            logger.warning(
                "pip install failed in sandbox %s (exit=%d): %s",
                sandbox_id[:8],
                pip_result.exit_code,
                (pip_result.stdout + pip_result.stderr)[:300],
            )

        # Isolate from the network for test execution unless the skill explicitly
        # needs outbound access.  Disconnecting AFTER pip install means packages
        # are available but test code cannot reach the internet.
        if not allow_network:
            try:
                client.networks.get("bridge").disconnect(container)
                logger.debug(
                    "Disconnected sandbox %s from bridge network.", sandbox_id[:8]
                )
            except Exception as exc:
                logger.warning(
                    "Could not disconnect sandbox %s from network: %s — "
                    "continuing with network enabled.",
                    sandbox_id[:8],
                    exc,
                )
    except Exception:
        # If any setup step raises unexpectedly, guarantee the container is
        # cleaned up (which also releases the semaphore slot via close()).
        handle.close()
        raise

    logger.info("Created sandbox %s (image=%s)", sandbox_id[:8], image)
    return handle


# ---------------------------------------------------------------------------
# Module-level helpers used by the agent's built-in tools
# ---------------------------------------------------------------------------

def sandbox_run(
    handle: SandboxHandle,
    command: str,
    *,
    timeout: int = EXEC_CODE_TIMEOUT_SECONDS,
) -> SandboxRunResult:
    """Convenience wrapper — calls handle.run_with_timeout."""
    return handle.run_with_timeout(command, timeout=timeout)


def sandbox_upload(handle: SandboxHandle, local_path: Path) -> str:
    """Convenience wrapper — calls handle.upload."""
    return handle.upload(local_path)


def sandbox_download(handle: SandboxHandle, remote_path: str, local_dir: Path) -> Path:
    """Convenience wrapper — calls handle.download."""
    return handle.download(remote_path, local_dir)


def close_sandbox(handle: SandboxHandle) -> None:
    """Convenience wrapper — calls handle.close."""
    handle.close()


# ---------------------------------------------------------------------------
# Docker client singleton
# ---------------------------------------------------------------------------

_docker_client: Optional[docker.DockerClient] = None


def _get_docker_client() -> docker.DockerClient:
    global _docker_client
    if _docker_client is None:
        try:
            _docker_client = docker.from_env()
            _docker_client.ping()
        except DockerException as exc:
            raise RuntimeError(
                "Docker is not available. Make sure Docker is running and "
                "the current user has permission to access the Docker socket."
            ) from exc
    return _docker_client


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shell_quote(s: str) -> str:
    """Minimal shell quoting for wrapping a command in timeout."""
    return "'" + s.replace("'", "'\\''") + "'"
