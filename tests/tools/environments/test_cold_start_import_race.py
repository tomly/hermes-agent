"""Cold-start concurrent-import race regression (Bug 2569 / run 110082).

Worker threads racing their first imports of the ``tools.environments`` cluster against the
function-level lazy ``sandbox_scope`` imports spread across the tool stack used to deadlock
CPython 3.14's import machinery: ``base_processes`` imported ``sandbox_scope`` at module level,
so a thread holding the ``tools.environments``/``base``/``base_processes`` lock chain blocked on
``_ModuleLock('tools.environments.sandbox_scope')`` while another thread ran that module's body,
and the deadlock detector killed the process with ``_frozen_importlib._DeadlockError`` (exit 1).
The fix removes the two module-level edges (``base_processes``, ``sandbox_conformance``) so the
package chain no longer pulls ``sandbox_scope``; every entry point also pre-imports the chain on
the startup thread (``hermes_bootstrap``), which closes the sibling stdlib-level race where two
concurrent module bodies meet inside a partially initialized ``typing``.

Each case spawns fresh interpreters: the race only exists on a cold import graph, never once
``sys.modules`` is warm.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]

# One cold interpreter, 4 barrier-released threads importing the cluster's entry points —
# the same shape as the archived probe_import_race.py repro and the dev-diagnose crash.
_CHILD_RACE = r'''
import json, sys, threading
repo, mode = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
targets = [
    "tools.environments",
    "tools.environments.sandbox_scope",
    "hermes_scope",
    "tools.environments.base",
]
if mode == "prewarmed":
    import tools.environments  # the hermes_bootstrap startup-thread pre-import
barrier = threading.Barrier(len(targets))
errors = []

def attempt(target):
    try:
        barrier.wait(timeout=60)
        __import__(target)
    except BaseException as exc:
        errors.append({"target": target, "type": type(exc).__name__})

threads = [threading.Thread(target=attempt, args=(t,), daemon=True) for t in targets]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(90)
print("PROBE-" + json.dumps(errors))
'''

_CHILD_DECOUPLE = r'''
import sys
sys.path.insert(0, sys.argv[1])
import tools.environments
assert "tools.environments.sandbox_scope" not in sys.modules, (
    "importing tools.environments pulled sandbox_scope back onto the module-level chain"
)
print("DECOUPLED")
'''


def _run_child(code: str, *args: str, timeout: int = 180) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HERMES_", "PYTHON"))}
    env.update(HERMES_HOME=tempfile.mkdtemp(prefix="hermes-import-race-"),
               PYTHONDONTWRITEBYTECODE="1")
    # check=False on purpose: the race child reports failures on stdout, the decouple child's
    # assert makes its own exit nonzero, and both carry their verdict in the output.
    proc = subprocess.run([sys.executable, "-c", code, str(_REPO_ROOT), *args],
                          capture_output=True, text=True, timeout=timeout, env=env, check=False)
    return proc.stdout


def _probe_errors(mode: str, rounds: int) -> list[dict]:
    seen: list[dict] = []
    for _ in range(rounds):
        line = next((l for l in _run_child(_CHILD_RACE, mode).splitlines()
                     if l.startswith("PROBE-")), None)
        assert line is not None, "race child produced no probe line"
        seen.extend(json.loads(line[len("PROBE-"):]))
    return seen


def test_cold_start_concurrent_imports_raise_no_module_lock_deadlock() -> None:
    """Locks the Bug 2569 defect behaviour: cold-start threads importing the
    tools.environments cluster concurrently raised _frozen_importlib._DeadlockError anchored at
    _ModuleLock('tools.environments.sandbox_scope') and killed the process. Fails on the
    unfixed pin, passes once the module-level edge is gone."""
    errors = _probe_errors("cold", rounds=10)
    deadlocks = [e for e in errors if "_DeadlockError" in e["type"]]
    assert not deadlocks, f"module-lock deadlock still reproducible: {deadlocks}"


def test_prewarm_shape_concurrent_imports_are_fully_clean() -> None:
    """Locks the prewarm contract: after the startup-thread pre-import (hermes_bootstrap's
    fallback), no thread sees any import failure — neither the module-lock deadlock nor the
    sibling 'partially initialized module' race."""
    errors = _probe_errors("prewarmed", rounds=4)
    assert not errors, f"imports failed even with the startup pre-import: {errors}"


def test_importing_environments_does_not_pull_sandbox_scope() -> None:
    """Locks the decoupling invariant: ``import tools.environments`` must not load
    sandbox_scope as a side effect — the proof that the race edge was removed rather than
    masked. Fails on the unfixed pin, where base_processes imported it at module level."""
    out = _run_child(_CHILD_DECOUPLE)
    assert "DECOUPLED" in out, f"decoupling assertion failed: {out}"
