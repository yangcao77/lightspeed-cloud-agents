"""SubprocessExecutor — spawn: local step execution in a child process.

Runs an LLM call or pydantic-ai Agent (with tools) in a forked subprocess
for process-level isolation. The child process dies on crash/timeout/memory
leak without affecting the workflow runner.

Uses asyncio.create_subprocess_exec to spawn a child that runs the
agent logic and returns results via stdout (JSON serialized).

No temporalio imports.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from cloud_agents.runtime.tracing import inject_traceparent
from cloud_agents.workflow.executor.step.base import (
    StepExecutor,
    StepInput,
    StepResult,
    StreamEvent,
)

logger = logging.getLogger(__name__)

_CHILD_MODULE = "cloud_agents.workflow.executor.step.subprocess_child"


def _step_input_to_dict(step_input: StepInput) -> dict[str, Any]:
    """Serialize StepInput to a JSON-safe dict for subprocess transfer.

    Parameters:
        step_input: Step execution input.

    Returns:
        JSON-serializable dict.
    """
    return {
        "prompt": step_input.prompt,
        "system_prompt": step_input.system_prompt,
        "output_schema": step_input.output_schema,
        "tools": step_input.tools,
        "tools_module": step_input.tools_module,
        "context": step_input.context,
        "execution_context": step_input.execution_context,
        "provider": step_input.provider,
        "timeout_seconds": step_input.timeout_seconds,
        "sandbox_image": step_input.sandbox_image,
        "mcp_servers": step_input.mcp_servers,
        "allowed_skills": step_input.allowed_skills,
        "workflow_id": step_input.workflow_id,
        "step_name": step_input.step_name,
        "output_key": step_input.output_key,
        "attempt": step_input.attempt,
    }


def _child_env() -> dict[str, str]:
    """Propagate the active trace into the child process."""
    env = os.environ.copy()

    # Inject OTEL traceparent for distributed trace propagation
    trace_headers: dict[str, str] = {}
    inject_traceparent(trace_headers)
    if "traceparent" in trace_headers:
        env["TRACEPARENT"] = trace_headers["traceparent"]

    return env


async def _run_in_subprocess(
    step_input_dict: dict[str, Any],
    timeout_seconds: int = 600,
) -> dict[str, Any]:
    """Run the agent logic in a child process.

    The child process executes subprocess_child module that:
    1. Reads the step input from stdin (JSON)
    2. Calls the LLM with pydantic-ai model_request
    3. Writes the result to stdout (JSON)

    Parameters:
        step_input_dict: Serialized step input.
        timeout_seconds: Maximum execution time before hard kill.

    Returns:
        Result dict with status, output, transcript, tokens.

    Raises:
        asyncio.TimeoutError: If child process exceeds timeout.
        RuntimeError: If child process crashes or returns invalid output.
    """
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        _CHILD_MODULE,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_child_env(),
    )

    input_bytes = json.dumps(step_input_dict).encode()

    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=input_bytes),
            timeout=timeout_seconds,
        )
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise

    if proc.returncode != 0:
        error_msg = stderr.decode().strip() if stderr else "Unknown error"
        raise RuntimeError(f"Child process exited with code {proc.returncode}: {error_msg}")

    stderr_text = stderr.decode("utf-8", errors="replace").strip() if stderr else ""
    if stderr_text:
        logger.warning(
            "SubprocessExecutor child stderr for step '%s': %s",
            step_input_dict.get("step_name", "unknown"),
            stderr_text,
        )

    try:
        return json.loads(stdout.decode())
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Child process returned invalid JSON: {stdout.decode()[:500]}") from exc


class SubprocessExecutor(StepExecutor):
    """Execute steps in a forked subprocess for process-level isolation.

    This is the spawn: local implementation. The agent runs in a
    disposable child process — crashes, memory leaks, and timeouts
    are contained. The child process is hard-killed on timeout.
    """

    async def run(self, step_input: StepInput) -> StepResult:
        """Execute a step in a subprocess.

        Parameters:
            step_input: Step execution input.

        Returns:
            StepResult with status, output, transcript, and metrics.
        """
        start_ms = time.monotonic_ns() // 1_000_000

        try:
            step_dict = _step_input_to_dict(step_input)

            result = await _run_in_subprocess(
                step_dict,
                timeout_seconds=step_input.timeout_seconds,
            )

            duration_ms = (time.monotonic_ns() // 1_000_000) - start_ms

            logger.info(
                "SubprocessExecutor completed step '%s' (%d input, %d output tokens, %dms)",
                step_input.step_name,
                result.get("input_tokens", 0),
                result.get("output_tokens", 0),
                duration_ms,
            )

            return StepResult(
                status=result.get("status", "failed"),
                output=result.get("output"),
                error=result.get("error"),
                transcript=result.get("transcript", []),
                input_tokens=result.get("input_tokens", 0),
                output_tokens=result.get("output_tokens", 0),
                duration_ms=duration_ms,
            )

        except asyncio.TimeoutError:
            duration_ms = (time.monotonic_ns() // 1_000_000) - start_ms
            error = (
                f"Step '{step_input.step_name}' timed out after "
                f"{step_input.timeout_seconds}s — child process killed"
            )
            logger.error("SubprocessExecutor timeout: %s", error)
            return StepResult(
                status="failed",
                error=error,
                duration_ms=duration_ms,
            )

        except Exception as exc:
            duration_ms = (time.monotonic_ns() // 1_000_000) - start_ms
            logger.error(
                "SubprocessExecutor failed for step '%s': %s",
                step_input.step_name,
                exc,
            )
            return StepResult(
                status="failed",
                error=str(exc),
                duration_ms=duration_ms,
            )

    async def run_stream(self, step_input: StepInput) -> AsyncIterator[StreamEvent]:
        """Forward flushed child events and reap the child on cancellation or timeout."""
        start = time.monotonic()
        proc = None
        timer = None
        timed_out = False

        def kill_on_timeout() -> None:
            nonlocal timed_out
            if proc is not None and proc.returncode is None:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()

        try:
            payload = _step_input_to_dict(step_input)
            if step_input.metadata is not None:
                payload["metadata"] = asdict(step_input.metadata)
            input_bytes = json.dumps(payload).encode()
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                _CHILD_MODULE,
                "--stream",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=_child_env(),
                # Terminal frames contain both the output and its canonical transcript.
                limit=8 * 1024 * 1024,
            )
            timer = asyncio.get_running_loop().call_later(
                step_input.timeout_seconds, kill_on_timeout
            )
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(input_bytes)
            await proc.stdin.drain()
            proc.stdin.close()

            terminal = None
            while line := await proc.stdout.readline():
                frame = json.loads(line)
                if terminal is not None:
                    raise ValueError("Unexpected event after terminal result")
                if frame["type"] == "token" and isinstance(frame["data"]["delta"], str):
                    yield StreamEvent(type="token", data={"delta": frame["data"]["delta"]})
                elif frame["type"] in ("complete", "error"):
                    result = StepResult(**frame["result"])
                    terminal = StreamEvent(type=frame["type"], data=frame["data"], result=result)
                else:
                    raise ValueError("Unknown child stream event")

            if await proc.wait() != 0 or terminal is None:
                raise ValueError("Child exited without a successful stream")
            assert terminal.result is not None
            terminal.result.duration_ms = int((time.monotonic() - start) * 1000)
        except Exception:
            # Child stderr and malformed protocol frames can contain prompts or credentials.
            error = (
                f"Step '{step_input.step_name}' timed out after "
                f"{step_input.timeout_seconds}s — child process killed"
                if timed_out
                else "Child process failed to return a valid step stream"
            )
            terminal = StreamEvent(
                type="error",
                data={"error": error},
                result=StepResult(
                    status="failed", error=error, duration_ms=int((time.monotonic() - start) * 1000)
                ),
            )
        finally:
            if timer is not None:
                timer.cancel()
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                # Drain any pending output so a full pipe cannot stall process cleanup.
                await proc.communicate()

        yield terminal
