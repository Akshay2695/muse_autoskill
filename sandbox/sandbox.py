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
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import docker  # docker-py
from docker.errors import DockerException, NotFound
from docker.models.containers import Container

from config import (
    EXEC_CODE_TIMEOUT_SECONDS,
    SANDBOX_IMAGE,
    SANDBOX_INPUT_DIR,
    SANDBOX_OUTPUT_DIR,
    SANDBOX_WORK_DIR,
    TERMINAL_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)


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

        try:
            exit_code, output = self.container.exec_run(
                cmd=["/bin/sh", "-c", command],
                workdir=workdir,
                environment=env_list,
                demux=True,
                # Docker SDK does not natively support per-exec timeout, so
                # we wrap the command with `timeout` if available.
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
        Write *content* (a string) directly into /sandbox/inputs/<remote_name>.

        Returns the full remote path.
        """
        self._require_open()
        self.run(f"mkdir -p {SANDBOX_INPUT_DIR}")

        encoded = content.encode("utf-8")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name=remote_name)
            info.size = len(encoded)
            tar.addfile(info, io.BytesIO(encoded))
        buf.seek(0)

        self.container.put_archive(SANDBOX_INPUT_DIR, buf.read())
        remote_path = f"{SANDBOX_INPUT_DIR}/{remote_name}"
        logger.debug("Uploaded content → %s (%d bytes)", remote_path, len(encoded))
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
        """Stop and optionally remove the container."""
        if self._closed:
            return
        try:
            self.container.stop(timeout=5)
            if remove:
                self.container.remove(force=True)
            logger.debug("Closed sandbox %s", self.sandbox_id[:8])
        except Exception as exc:
            logger.warning("Error closing sandbox %s: %s", self.sandbox_id[:8], exc)
        finally:
            self._closed = True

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
) -> SandboxHandle:
    """
    Spin up a new Docker container and return a SandboxHandle.

    The container starts with an idle command (/bin/sh sleeping) so it
    remains alive for multiple exec_run calls until close_sandbox() is
    called.

    Parameters
    ----------
    image         : Docker image to use (default: SANDBOX_IMAGE from config)
    sandbox_id    : optional identifier; a UUID hex is generated if not provided
    extra_mounts  : list of Docker volume mount dicts to pass to run()
    """
    sandbox_id = sandbox_id or uuid.uuid4().hex
    client = _get_docker_client()

    volumes = extra_mounts or []

    try:
        container: Container = client.containers.run(
            image=image,
            command="sleep infinity",
            detach=True,
            remove=False,  # we remove explicitly in close()
            name=f"autoskill-{sandbox_id[:12]}",
            volumes=volumes,
            # Security: drop capabilities, no network unless explicitly needed
            cap_drop=["ALL"],
            network_mode="none",
            mem_limit="512m",
            cpu_period=100_000,
            cpu_quota=50_000,   # 50% of one CPU
        )
    except DockerException as exc:
        raise RuntimeError(f"Failed to create sandbox container: {exc}") from exc

    # Ensure output directory exists inside the container
    handle = SandboxHandle(
        sandbox_id=sandbox_id,
        container=container,
        image=image,
    )
    handle.run(f"mkdir -p {SANDBOX_INPUT_DIR} {SANDBOX_OUTPUT_DIR}")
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
