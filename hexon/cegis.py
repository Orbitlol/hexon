"""Counterexample-guided refinement helpers for explicitly supplied Python tests.

The checker runs code in a separate, resource-limited Python process. This is
useful for local development but is NOT a hardened security sandbox; only use
it with code and tests you are willing to execute on this machine.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Sequence


def extract_code(text: str) -> str:
    """Return a Python fenced block, or the whole response if no fence exists."""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.I | re.S)
    return match.group(1).strip() if match else text.strip()


def check_python_candidate(candidate: str, tests: Sequence[str], timeout_s: float = 2.0) -> Dict[str, Any]:
    """Compile and run user-provided assertion snippets against a candidate.

    Test snippets are appended verbatim and can inspect candidate globals (for
    example, call ``is_prime(7)``). Results are kept concise and suitable as a
    synthesis counterexample. Process/resource limits are best-effort only.
    """
    source = extract_code(candidate)
    if not source:
        return {"passed": False, "counterexample": "No Python candidate was produced.", "stdout": ""}
    try:
        ast.parse(source)
    except SyntaxError as exc:
        return {"passed": False, "counterexample": f"SyntaxError line {exc.lineno}: {exc.msg}", "stdout": ""}

    script = source + "\n\n# User-supplied CEGIS assertions\n" + "\n".join(tests)
    with tempfile.TemporaryDirectory(prefix="hexon-cegis-") as temp_dir:
        script_path = Path(temp_dir) / "candidate.py"
        script_path.write_text(script, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}

        def limit_resources() -> None:
            try:
                import resource
                resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
                resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))
                if hasattr(resource, "RLIMIT_AS"):
                    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
            except (ImportError, OSError, ValueError):
                pass

        try:
            run = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=temp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=max(0.1, min(float(timeout_s), 5.0)),
                preexec_fn=limit_resources if os.name == "posix" else None,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "counterexample": "Checker timed out; candidate exceeded the time limit.", "stdout": ""}
        output = (run.stdout + run.stderr)[-2000:]
        if run.returncode == 0:
            return {"passed": True, "counterexample": None, "stdout": output}
        return {"passed": False, "counterexample": output.strip() or f"Candidate process exited {run.returncode}.", "stdout": output}
