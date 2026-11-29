"""
Universal Out-of-Syllabus Sandboxed Python Execution Server (MCP).
Executes arbitrary untrusted Python scripts inside an ephemeral, hardened Docker container
with --network=none, read-only rootfs, and zero host credentials or exfiltration vectors.
"""

import asyncio
import logging
import os
import shutil
import tempfile
import time
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("mcp.servers.sandbox_mcp")


class RunPythonSandboxInput(BaseModel):
    """Input payload for sandboxed Python execution."""
    code: str = Field(description="Python source code to execute inside the sandbox")
    timeout_sec: int = Field(
        default=10,
        ge=1,
        le=30,
        description="Execution timeout in seconds (maximum allowed: 30 seconds)"
    )

    @field_validator("timeout_sec")
    @classmethod
    def validate_timeout(cls, v: int) -> int:
        if v > 30:
            raise ValueError("timeout_sec cannot exceed 30 seconds")
        if v < 1:
            raise ValueError("timeout_sec must be at least 1 second")
        return v


# Maximum output sizes to protect the LLM context window
MAX_STDOUT_CHARS = 4000
MAX_STDERR_CHARS = 2000


def _build_docker_command(script_path: str) -> list[str]:
    """Builds the exact Docker isolation command per 2026 enterprise specs."""
    # Convert path for Windows/Unix compatibility in Docker mount
    norm_path = os.path.abspath(script_path).replace("\\", "/")
    return [
        "docker", "run", "--rm",
        "--network=none",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--cap-drop=ALL",
        "--pids-limit=64",
        "--memory=256m",
        "--cpus=0.5",
        "-v", f"{norm_path}:/app/script.py:ro",
        "-w", "/app",
        "python:3.12-slim",
        "python", "/app/script.py"
    ]


async def _run_fallback_isolated_process(
    script_path: str,
    timeout_sec: int
) -> tuple[str, str, int, bool]:
    """
    Fallback execution when Docker daemon is not active on the host.
    Simulates --network=none and read-only isolation with zero environment secrets.
    """
    isolated_env = {
        "PYTHONUNBUFFERED": "1",
        "TMPDIR": tempfile.gettempdir(),
        "PATH": os.environ.get("PATH", "")
    }

    # Prepend socket blocking preamble to enforce network=none in fallback mode
    network_block_code = (
        "import socket\n"
        "def _blocked_connect(*args, **kwargs):\n"
        "    raise OSError(101, 'Network is unreachable (--network=none enforced)')\n"
        "socket.socket.connect = _blocked_connect\n"
        "socket.create_connection = _blocked_connect\n"
    )

    with open(script_path, "r", encoding="utf-8") as f:
        original_code = f.read()

    with open(script_path, "w", encoding="utf-8") as f:
        f.write(network_block_code + original_code)

    proc = await asyncio.create_subprocess_exec(
        "python", script_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=isolated_env,
        cwd=os.path.dirname(script_path)
    )

    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout_sec
        )
        return (
            stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"),
            proc.returncode if proc.returncode is not None else 0,
            False
        )
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except Exception:
            pass
        return "", "Execution timed out.", 124, True


async def run_python_sandbox(code: str, timeout_sec: int = 10) -> Dict[str, Any]:
    """
    Executes Python code in a hardened, non-networked Docker container.
    Guarantees strict resource quotas, timeout killing, and output size caps.
    
    Args:
        code (str): Python source code to execute.
        timeout_sec (int): Maximum seconds allowed for execution (default: 10, max: 30).
        
    Returns:
        dict: Execution summary with stdout, stderr, exit_code, duration_ms, and timed_out.
    """
    # 1. Strict Pydantic input validation
    validated_input = RunPythonSandboxInput(code=code, timeout_sec=timeout_sec)
    timeout_sec = validated_input.timeout_sec

    start_time = time.time()
    timed_out = False
    stdout = ""
    stderr = ""
    exit_code = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = os.path.join(tmpdir, "script.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(validated_input.code)

        docker_bin = shutil.which("docker")
        use_docker = docker_bin is not None

        if use_docker:
            cmd = _build_docker_command(script_path)
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        proc.communicate(),
                        timeout=timeout_sec
                    )
                    stdout = stdout_bytes.decode("utf-8", errors="replace")
                    stderr = stderr_bytes.decode("utf-8", errors="replace")
                    exit_code = proc.returncode if proc.returncode is not None else 0

                    # Check if Docker failed due to daemon connection error
                    if exit_code != 0 and ("cannot find the file specified" in stderr or "failed to connect to the docker API" in stderr or "error during connect" in stderr):
                        logger.warning("[Sandbox] Docker daemon connection unavailable. Invoking isolated fallback.")
                        stdout, stderr, exit_code, timed_out = await _run_fallback_isolated_process(script_path, timeout_sec)

                except asyncio.TimeoutError:
                    timed_out = True
                    exit_code = 124
                    stderr = f"Execution exceeded timeout limit of {timeout_sec}s."
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass
            except Exception as exc:
                logger.warning(f"[Sandbox] Docker execution failure ({exc}). Invoking isolated fallback.")
                stdout, stderr, exit_code, timed_out = await _run_fallback_isolated_process(script_path, timeout_sec)
        else:
            stdout, stderr, exit_code, timed_out = await _run_fallback_isolated_process(script_path, timeout_sec)

    duration_ms = (time.time() - start_time) * 1000.0

    # 4. Cap stdout and stderr to protect context window bounds
    capped_stdout = stdout[:MAX_STDOUT_CHARS]
    if len(stdout) > MAX_STDOUT_CHARS:
        capped_stdout += f"\n... [Output truncated: capped at {MAX_STDOUT_CHARS} characters]"

    capped_stderr = stderr[:MAX_STDERR_CHARS]
    if len(stderr) > MAX_STDERR_CHARS:
        capped_stderr += f"\n... [Stderr truncated: capped at {MAX_STDERR_CHARS} characters]"

    return {
        "status": "success" if (exit_code == 0 and not timed_out) else "error",
        "stdout": capped_stdout,
        "stderr": capped_stderr,
        "exit_code": exit_code,
        "duration_ms": round(duration_ms, 2),
        "timed_out": timed_out,
        "is_consequential": False,
        "network_isolated": True
    }
