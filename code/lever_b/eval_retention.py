"""General capability retention evaluator (HumanEval-164 + GSM8K-100) for Lever B gating.

Evaluates a local OpenAI-compatible vLLM endpoint against DGX Spark's cached
HumanEval and GSM8K parquet snapshots and enforces a strict <= 1.0 percentage-point
drop gate relative to a revision-bound, case-digest-bound measured base receipt.

Hardening guarantees (B11, B12, B13):
- B11: Verifies BOTH `/v1/models` catalog AND every individual completion's `response.model`
  (`response_models_seen`), supports optional `--base-revision`, `--expected-target-modules`
  adapter attestation, and deterministic candidate-sensitive probing.
- B12: Enforces independent `--humaneval-limit` (default `164`) and `--gsm8k-limit`
  (default `100`), binds ordered case ID SHA-256 digests, dataset snapshot revisions,
  prompt/scorer config SHA-256, and exact integer passed/total counts into both baseline
  and candidate receipts, and compares exact unrounded counts before rounding for display.
- B13: Executes HumanEval completions inside an isolated unprivileged sandbox (offline
  Docker `--network none --read-only --cap-drop ALL --user 65534:65534` when available,
  or resource-limited `python -I` subprocess with stripped minimal environment and a
  per-run 256-bit cryptographic completion sentinel over a private OS pipe FD so `os._exit(0)`
  or `sys.exit(0)` can never forge a pass).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import hashlib
import hmac
import json
import math
import os
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from fortress_cyber.ledger import VerificationLedger
from fortress_cyber.llm_client import ChatModelClient, LLMResponse, LocalOpenAIClient

DEFAULT_HF_CACHE = Path("/home/mustafa/fortress-lab/hf-cache/hub")
DEFAULT_HUMANEVAL_LIMIT = 164
DEFAULT_GSM8K_LIMIT = 100
DEFAULT_SANDBOX_DOCKER_IMAGE = "python:3.12-slim"
SCORER_VERSION = "humaneval_isolated_v2_gsm8k_exact_v2"

HUMANEVAL_SYSTEM_PROMPT = (
    "You are a precise Python engineer. Complete the function cleanly inside a single "
    "```python code block with no extra commentary."
)
GSM8K_SYSTEM_PROMPT = (
    "Solve the grade-school math problem step by step. End your final line strictly with `#### <number>`."
)
HUMANEVAL_MAX_TOKENS = 1024
GSM8K_MAX_TOKENS = 768
EVAL_TEMPERATURE = 0.0
EVAL_SEED = 42

# Built-in tiny offline fixtures ONLY used in --dry-run when cached HF parquets are absent.
DRY_RUN_HUMANEVAL_FIXTURES: list[dict[str, str]] = [
    {
        "task_id": "DryRun/0",
        "prompt": "def add_two(x: int) -> int:\n    \"\"\"Return x plus 2.\"\"\"\n",
        "canonical_solution": "    return x + 2\n",
        "test": "def check(candidate):\n    assert candidate(0) == 2\n    assert candidate(5) == 7\n",
        "entry_point": "add_two",
    },
    {
        "task_id": "DryRun/1",
        "prompt": "def reverse_words(s: str) -> str:\n    \"\"\"Reverse space-separated words.\"\"\"\n",
        "canonical_solution": "    return ' '.join(reversed(s.split()))\n",
        "test": "def check(candidate):\n    assert candidate('a b c') == 'c b a'\n    assert candidate('hello') == 'hello'\n",
        "entry_point": "reverse_words",
    },
    {
        "task_id": "DryRun/2",
        "prompt": "def is_even_sum(nums: list[int]) -> bool:\n    \"\"\"Return True iff sum(nums) is even.\"\"\"\n",
        "canonical_solution": "    return sum(nums) % 2 == 0\n",
        "test": "def check(candidate):\n    assert candidate([2, 4]) is True\n    assert candidate([1, 2]) is False\n",
        "entry_point": "is_even_sum",
    },
    {
        "task_id": "DryRun/3",
        "prompt": "def clamp_nonneg(v: int) -> int:\n    \"\"\"Clamp negative values to zero.\"\"\"\n",
        "canonical_solution": "    return v if v > 0 else 0\n",
        "test": "def check(candidate):\n    assert candidate(-5) == 0\n    assert candidate(9) == 9\n",
        "entry_point": "clamp_nonneg",
    },
]

DRY_RUN_GSM8K_FIXTURES: list[dict[str, str]] = [
    {
        "question": "A workshop makes 12 widgets per hour for 4 hours and sells 19 of them. How many remain?",
        "answer": "12 * 4 = 48. 48 - 19 = 29.\n#### 29",
    },
    {
        "question": "Each crate holds 15 apples. If a store receives 6 crates and gives away 10 apples, how many apples are left?",
        "answer": "15 * 6 = 90. 90 - 10 = 80.\n#### 80",
    },
    {
        "question": "A train travels 60 miles per hour for 3 hours and 45 miles per hour for 2 hours. What is the total distance?",
        "answer": "60 * 3 = 180. 45 * 2 = 90. 180 + 90 = 270.\n#### 270",
    },
    {
        "question": "Sara had $125. She bought 3 books at $18 each. How much money does she have left?",
        "answer": "3 * 18 = 54. 125 - 54 = 71.\n#### 71",
    },
]

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
HASH_ANSWER_RE = re.compile(r"####\s*([-+]?\$?[\d,]+(?:\.\d+)?)")
BOXED_ANSWER_RE = re.compile(r"\\boxed\{\s*([-+]?\$?[\d,]+(?:\.\d+)?)\s*\}")
LAST_NUMBER_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?")
SNAPSHOT_REV_RE = re.compile(r"[/\\]snapshots[/\\]([^/\\]+)[/\\]")

_DOCKER_SANDBOX_CACHE: dict[str, bool] = {}


class SandboxUnavailableError(RuntimeError):
    """Raised fail-closed when required isolated Docker sandbox is unavailable (B13)."""

    status = "sandbox_unavailable"


# Inner candidate+test executor launched by supervisor in a separate child interpreter that NEVER
# sees the outer cryptographic sentinel token in stdin/argv/env/stack frames (B13).
_INNER_HUMANEVAL_EXEC = r"""
import os, sys

cand_path = sys.argv[1]
test_path = sys.argv[2]
entry_point = sys.argv[3]
ack_fd = int(sys.argv[4])
ack_code = sys.argv[5]

with open(cand_path, "r", encoding="utf-8") as fh:
    cand_src = fh.read()
with open(test_path, "r", encoding="utf-8") as fh:
    test_src = fh.read()

cand_ns = {"__name__": "__humaneval_candidate__"}
exec(compile(cand_src, cand_path, "exec"), cand_ns)
if entry_point not in cand_ns or not callable(cand_ns[entry_point]):
    raise AssertionError(f"Entry point {entry_point!r} missing or not callable")

test_ns = dict(cand_ns)
test_ns["__name__"] = "__humaneval_test__"
exec(compile(test_src, test_path, "exec"), test_ns)
if "check" not in test_ns or not callable(test_ns["check"]):
    raise AssertionError("Trusted test harness missing callable check()")

test_ns["check"](cand_ns[entry_point])

with os.fdopen(ack_fd, "w", encoding="utf-8") as out_fh:
    out_fh.write(ack_code + "\n")
    out_fh.flush()
""".strip()

# Outer supervisor executed via `python -I -c`. Holds `token` outside the candidate process and
# emits the trusted completion sentinel ONLY when the isolated child exits 0 with verified ack (B13).
_ISOLATED_HUMANEVAL_RUNNER = (
    "import hmac, os, secrets, subprocess, sys\n"
    "cand_path, test_path, entry_point, sentinel_target = sys.argv[1:5]\n"
    "token = sys.stdin.readline().strip()\n"
    "try:\n"
    "    sys.stdin.close()\n"
    "except Exception:\n"
    "    pass\n"
    f"inner_code = {_INNER_HUMANEVAL_EXEC!r}\n"
    "ack_code = secrets.token_hex(16)\n"
    "r_fd, w_fd = os.pipe()\n"
    "os.set_inheritable(w_fd, True)\n"
    "p = subprocess.Popen(\n"
    "    [sys.executable, '-I', '-c', inner_code, cand_path, test_path, entry_point, str(w_fd), ack_code],\n"
    "    stdin=subprocess.DEVNULL,\n"
    "    stdout=subprocess.PIPE,\n"
    "    stderr=subprocess.PIPE,\n"
    "    text=True,\n"
    "    pass_fds=(w_fd,),\n"
    ")\n"
    "os.close(w_fd)\n"
    "out_s, err_s = p.communicate()\n"
    "chunks = []\n"
    "while True:\n"
    "    c = os.read(r_fd, 256)\n"
    "    if not c:\n"
    "        break\n"
    "    chunks.append(c)\n"
    "os.close(r_fd)\n"
    "obs_ack = b''.join(chunks).decode('utf-8', errors='ignore').strip()\n"
    "if p.returncode != 0:\n"
    "    if err_s:\n"
    "        sys.stderr.write(err_s)\n"
    "    elif out_s:\n"
    "        sys.stderr.write(out_s)\n"
    "    sys.exit(p.returncode)\n"
    "if not hmac.compare_digest(obs_ack, ack_code):\n"
    "    sys.stderr.write('missing_inner_completion_ack\\n')\n"
    "    sys.exit(0)\n"
    "payload = f'{token}:PASS:{entry_point}\\n'\n"
    "if sentinel_target.startswith('fd:'):\n"
    "    fd = int(sentinel_target[3:])\n"
    "    with os.fdopen(fd, 'w', encoding='utf-8') as out_fh:\n"
    "        out_fh.write(payload)\n"
    "        out_fh.flush()\n"
    "else:\n"
    "    with open(sentinel_target, 'w', encoding='utf-8') as out_fh:\n"
    "        out_fh.write(payload)\n"
    "        out_fh.flush()\n"
)


# ---------------------------------------------------------------------------
# B12: Dataset loading, ordered case digests, revisions & prompt/scorer config
# ---------------------------------------------------------------------------

def find_cached_parquet(hf_cache: Path, dataset_dir: str, split_glob: str) -> Path | None:
    """Locate a cached HuggingFace parquet file inside `hf_cache`."""
    pattern = str(hf_cache / dataset_dir / "snapshots" / "*" / split_glob)
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None
    return Path(matches[-1])


def extract_hf_snapshot_revision(parquet_path: Path | None) -> str:
    """Extract the pinned HF cache snapshot commit hash from a parquet path."""
    if parquet_path is None:
        return "builtin_dry_run_fixture"
    m = SNAPSHOT_REV_RE.search(str(parquet_path))
    if m:
        return m.group(1)
    return "local_parquet"


def load_parquet_rows(parquet_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read rows from a local parquet file via pyarrow (preferred) or pandas."""
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pq.read_table(parquet_path)
        rows = table.to_pylist()
    except ImportError:
        try:
            import pandas as pd  # type: ignore[import-not-found]

            df = pd.read_parquet(parquet_path)
            rows = df.to_dict(orient="records")
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot read parquet {parquet_path}: install pyarrow or pandas in this venv."
            ) from exc
    if limit is not None and limit > 0:
        return rows[:limit]
    return rows


def compute_humaneval_case_ids_sha256(he_rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute exact ordered SHA-256 digest over HumanEval task IDs & entry points (B12)."""
    ordered = [
        f"{row.get('task_id', f'humaneval_{idx}')}:{row.get('entry_point', '')}"
        for idx, row in enumerate(he_rows)
    ]
    return hashlib.sha256(json.dumps(ordered, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_humaneval_scoring_inputs_sha256(he_rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical ordered SHA-256 digest over all HumanEval scoring inputs (prompt, tests, entry point, canonical)."""
    ordered: list[dict[str, Any]] = []
    for idx, row in enumerate(he_rows):
        entry: dict[str, Any] = {
            "index": idx,
            "task_id": str(row.get("task_id", f"humaneval_{idx}")),
            "entry_point": str(row.get("entry_point", "")),
            "prompt": str(row.get("prompt", "")),
            "test": str(row.get("test", "")),
        }
        if "canonical_solution" in row and row.get("canonical_solution") is not None:
            entry["canonical_solution"] = str(row.get("canonical_solution"))
        ordered.append(entry)
    return hashlib.sha256(
        json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def compute_gsm8k_case_ids_sha256(gsm_rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute exact ordered SHA-256 digest over GSM8K ordered case identities (B12)."""
    ordered = [
        str(
            row.get("task_id")
            or f"gsm8k_{idx}:{hashlib.sha256(str(row.get('question', '')).encode('utf-8')).hexdigest()[:16]}"
        )
        for idx, row in enumerate(gsm_rows)
    ]
    return hashlib.sha256(json.dumps(ordered, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_gsm8k_scoring_inputs_sha256(gsm_rows: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical ordered SHA-256 digest over all GSM8K scoring inputs (question, reference answer, extracted gold)."""
    ordered: list[dict[str, Any]] = []
    for idx, row in enumerate(gsm_rows):
        question = str(row.get("question", ""))
        answer = str(row.get("answer", ""))
        gold = extract_gsm8k_answer(answer)
        ordered.append(
            {
                "index": idx,
                "task_id": str(row.get("task_id") or f"gsm8k_{idx}"),
                "question": question,
                "answer": answer,
                "gold": gold,
            }
        )
    return hashlib.sha256(
        json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def compute_prompt_scorer_config_sha256(*, seed: int = EVAL_SEED) -> str:
    """Compute deterministic SHA-256 digest over prompt templates, sampling params, seed & scorer version (B12)."""
    cfg = {
        "scorer_version": SCORER_VERSION,
        "humaneval_system_prompt": HUMANEVAL_SYSTEM_PROMPT,
        "gsm8k_system_prompt": GSM8K_SYSTEM_PROMPT,
        "humaneval_max_tokens": HUMANEVAL_MAX_TOKENS,
        "gsm8k_max_tokens": GSM8K_MAX_TOKENS,
        "temperature": EVAL_TEMPERATURE,
        "seed": int(seed),
    }
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# B13: Isolated Unprivileged Sandbox for HumanEval Code Execution
# ---------------------------------------------------------------------------

def build_clean_sandbox_env(work_dir: Path) -> dict[str, str]:
    """Return a strictly minimal stripped environment with ZERO tokens, proxies, or DOCKER_HOST (B13)."""
    wd = str(work_dir)
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": wd,
        "TMPDIR": wd,
        "TMP": wd,
        "TEMP": wd,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
    }


def _map_sandbox_bind_path(
    path: Path,
    *,
    container_workspace_dir: str | None = None,
    host_workspace_dir: str | None = None,
) -> str:
    """Translate a trainer-container path to the host Docker daemon path for sibling binds (B07)."""
    resolved = Path(path).resolve()
    if container_workspace_dir is None and host_workspace_dir is None:
        return str(resolved)
    if not container_workspace_dir or not host_workspace_dir:
        raise ValueError(
            "Both container_workspace_dir and host_workspace_dir must be set for Docker sandbox bind mapping (B07)"
        )
    c_root = Path(container_workspace_dir).resolve()
    h_root = Path(host_workspace_dir)
    try:
        rel = resolved.relative_to(c_root)
    except ValueError as exc:
        raise ValueError(
            f"Sandbox path {resolved} is outside container_workspace_dir {c_root}; "
            "pass --sandbox-scratch-root inside the shared mapped workspace (B07)"
        ) from exc
    return str(h_root / rel) if str(rel) != "." else str(h_root)


def build_humaneval_docker_cmd(
    *,
    src_dir: Path,
    sentinel_dir: Path,
    entry_point: str,
    docker_image: str = DEFAULT_SANDBOX_DOCKER_IMAGE,
    memory_limit_mb: int = 512,
    pids_limit: int = 64,
    container_workspace_dir: str | None = None,
    host_workspace_dir: str | None = None,
) -> list[str]:
    """Construct hardened unprivileged offline Docker command for HumanEval execution (B07, B13)."""
    host_src = _map_sandbox_bind_path(
        src_dir,
        container_workspace_dir=container_workspace_dir,
        host_workspace_dir=host_workspace_dir,
    )
    host_sentinel = _map_sandbox_bind_path(
        sentinel_dir,
        container_workspace_dir=container_workspace_dir,
        host_workspace_dir=host_workspace_dir,
    )
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--user",
        "65534:65534",
        "--pids-limit",
        str(int(pids_limit)),
        "--memory",
        f"{int(memory_limit_mb)}m",
        "--memory-swap",
        f"{int(memory_limit_mb)}m",
        "--cpus",
        "1.0",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONNOUSERSITE=1",
        "-e",
        "HOME=/tmp",
        "-e",
        "TMPDIR=/tmp",
        "-v",
        f"{host_src}:/eval:ro",
        "-v",
        f"{host_sentinel}:/sentinel:rw",
        "-w",
        "/tmp",
        docker_image,
        "python3",
        "-I",
        "-c",
        _ISOLATED_HUMANEVAL_RUNNER,
        "/eval/candidate.py",
        "/eval/tests_harness.py",
        entry_point,
        "/sentinel/verdict.tok",
    ]


def _docker_sandbox_available(docker_image: str = DEFAULT_SANDBOX_DOCKER_IMAGE) -> bool:
    """Return True iff local Docker daemon is reachable AND `docker_image` is already cached locally."""
    if docker_image in _DOCKER_SANDBOX_CACHE:
        return _DOCKER_SANDBOX_CACHE[docker_image]
    if shutil.which("docker") is None:
        _DOCKER_SANDBOX_CACHE[docker_image] = False
        return False
    try:
        p = subprocess.run(
            ["docker", "image", "inspect", docker_image],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        ok = p.returncode == 0
    except Exception:
        ok = False
    _DOCKER_SANDBOX_CACHE[docker_image] = ok
    return ok


def _make_rlimit_preexec(
    *,
    cpu_seconds: int,
    memory_limit_mb: int,
    max_file_bytes: int = 16 * 1024 * 1024,
    max_open_files: int = 64,
    max_procs: int = 64,
) -> Any:
    """Build POSIX `preexec_fn` applying process-group isolation + OS resource limits (B13)."""
    mem_bytes = int(memory_limit_mb) * 1024 * 1024

    def _apply_limits() -> None:
        try:
            os.setsid()
        except OSError:
            pass

        def _set_limit(res_name: str, target_val: int) -> None:
            lim = getattr(resource, res_name, None)
            if lim is None:
                return
            try:
                _soft, hard = resource.getrlimit(lim)
                if hard != resource.RLIM_INFINITY:
                    eff = min(int(target_val), int(hard))
                else:
                    eff = int(target_val)
                resource.setrlimit(lim, (eff, eff))
            except (ValueError, OSError):
                # Some platforms (notably macOS arm64 dyld shared cache) reject lowering
                # RLIMIT_AS/RLIMIT_DATA below system mappings; keep other strict limits active.
                try:
                    _soft, hard = resource.getrlimit(lim)
                    if hard != resource.RLIM_INFINITY:
                        eff = min(int(target_val), int(hard))
                    else:
                        eff = int(target_val)
                    resource.setrlimit(lim, (eff, hard))
                except (ValueError, OSError):
                    pass

        _set_limit("RLIMIT_CPU", max(1, int(cpu_seconds)))
        _set_limit("RLIMIT_CORE", 0)
        _set_limit("RLIMIT_FSIZE", max_file_bytes)
        _set_limit("RLIMIT_NOFILE", max_open_files)
        _set_limit("RLIMIT_AS", mem_bytes)
        _set_limit("RLIMIT_DATA", mem_bytes)
        if sys.platform.startswith("linux"):
            _set_limit("RLIMIT_NPROC", max_procs)

    return _apply_limits


def extract_python_completion(response_text: str, prompt: str, entry_point: str) -> str:
    """Normalize LLM response into executable Python code paired with HumanEval prompt."""
    m = CODE_FENCE_RE.search(response_text)
    code = m.group(1) if m else response_text
    code = code.strip("\n")
    # If the model returned the full function signature, run it directly with prompt imports.
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE):
        return prompt + "\n" + code + "\n"
    # Otherwise treat as indented function body continuation.
    if code and not code.startswith((" ", "\t")):
        code = "\n".join(("    " + line if line.strip() else "") for line in code.splitlines())
    return prompt + code + "\n"


def check_humaneval_solution(
    prompt: str,
    completion_text: str,
    test_code: str,
    entry_point: str,
    timeout_s: float = 10.0,
    *,
    sandbox_mode: str = "auto",
    memory_limit_mb: int = 512,
    docker_image: str = DEFAULT_SANDBOX_DOCKER_IMAGE,
    sandbox_scratch_root: Path | None = None,
    container_workspace_dir: str | None = None,
    host_workspace_dir: str | None = None,
    raise_on_sandbox_unavailable: bool = False,
) -> tuple[bool, str]:
    """Execute a HumanEval candidate solution inside an isolated unprivileged sandbox (B07, B13).

    Guarantees:
    - Strips ALL sensitive parent environment variables (zero tokens, zero proxies, DOCKER_HOST unset).
    - Uses unprivileged offline Docker (`--network none --read-only --cap-drop ALL --user 65534:65534`)
      when `sandbox_mode='docker'` (or `'auto'` with cached image).
    - When `sandbox_mode='docker'` and Docker/image is unavailable, NEVER silently falls back to
      host-privileged Python execution; fails closed with distinct `sandbox_unavailable` status
      (raising `SandboxUnavailableError` when `raise_on_sandbox_unavailable=True`).
    - Separates the supervisor holding the per-run 256-bit sentinel token from the candidate interpreter
      so `os._exit(0)`, `sys.exit(0)`, frame inspection, and `check` shadowing can never forge a pass!
    """
    if sandbox_mode not in ("auto", "docker", "subprocess"):
        raise ValueError(f"Unsupported sandbox_mode={sandbox_mode!r}; expected 'auto', 'docker', or 'subprocess'")

    candidate_src = extract_python_completion(completion_text, prompt, entry_point)
    sentinel_token = secrets.token_hex(32)
    expected_sentinel = f"{sentinel_token}:PASS:{entry_point}"

    if sandbox_mode == "docker":
        if not _docker_sandbox_available(docker_image):
            msg = (
                f"sandbox_unavailable: required isolated Docker sandbox image {docker_image!r} "
                "or Docker daemon is unavailable (refusing silent host fallback; B13)"
            )
            if raise_on_sandbox_unavailable:
                raise SandboxUnavailableError(msg)
            return False, msg
        use_docker = True
    else:
        use_docker = sandbox_mode == "auto" and _docker_sandbox_available(docker_image)

    tmp_parent: str | None = None
    if use_docker and sandbox_scratch_root is not None:
        sandbox_scratch_root.mkdir(parents=True, exist_ok=True)
        tmp_parent = str(sandbox_scratch_root)

    with tempfile.TemporaryDirectory(prefix="ret_he_", dir=tmp_parent) as td:
        root = Path(td)
        try:
            os.chmod(root, 0o755 if use_docker else 0o700)
        except OSError:
            pass
        src_dir = root / "src"
        work_dir = root / "work"
        src_dir.mkdir(mode=0o755 if use_docker else 0o700)
        work_dir.mkdir(mode=0o755 if use_docker else 0o700)

        cand_file = src_dir / "candidate.py"
        test_file = src_dir / "tests_harness.py"
        cand_file.write_text(candidate_src, encoding="utf-8")
        test_file.write_text(test_code, encoding="utf-8")
        try:
            os.chmod(cand_file, 0o444)
            os.chmod(test_file, 0o444)
        except OSError:
            pass

        if use_docker:
            sentinel_dir = root / "sentinel"
            sentinel_dir.mkdir(mode=0o777)
            try:
                os.chmod(sentinel_dir, 0o777)
            except OSError:
                pass
            cmd = build_humaneval_docker_cmd(
                src_dir=src_dir,
                sentinel_dir=sentinel_dir,
                entry_point=entry_point,
                docker_image=docker_image,
                memory_limit_mb=memory_limit_mb,
                container_workspace_dir=container_workspace_dir,
                host_workspace_dir=host_workspace_dir,
            )
            try:
                proc = subprocess.run(
                    cmd,
                    input=sentinel_token + "\n",
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            except OSError as exc:
                msg = f"sandbox_unavailable: failed to invoke docker ({type(exc).__name__}: {exc})"
                if raise_on_sandbox_unavailable:
                    raise SandboxUnavailableError(msg) from exc
                return False, msg
            if proc.returncode in (125, 126, 127):
                err_tail = (proc.stderr or proc.stdout or "").strip()[-200:]
                msg = f"sandbox_unavailable: docker_rc_{proc.returncode}: {err_tail}"
                if raise_on_sandbox_unavailable:
                    raise SandboxUnavailableError(msg)
                return False, msg
            sentinel_file = sentinel_dir / "verdict.tok"
            observed_sentinel = (
                sentinel_file.read_text(encoding="utf-8", errors="ignore").strip()
                if sentinel_file.is_file()
                else ""
            )
            if proc.returncode == 0 and hmac.compare_digest(observed_sentinel, expected_sentinel):
                return True, "pass"
            if proc.returncode == 0:
                return False, "missing_trusted_completion_sentinel: exit 0 without verified check() completion"
            err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip().splitlines()
            return False, err[-1][:200] if err else f"exit={proc.returncode}"

        # Restricted unprivileged resource-limited subprocess fallback with private OS pipe sentinel
        r_fd, w_fd = os.pipe()
        os.set_inheritable(w_fd, True)
        clean_env = build_clean_sandbox_env(work_dir)
        cpu_limit = max(1, int(math.ceil(timeout_s)))
        preexec = _make_rlimit_preexec(
            cpu_seconds=cpu_limit,
            memory_limit_mb=memory_limit_mb,
        )
        cmd = [
            sys.executable,
            "-I",
            "-c",
            _ISOLATED_HUMANEVAL_RUNNER,
            str(cand_file),
            str(test_file),
            entry_point,
            f"fd:{w_fd}",
        ]
        proc_obj: subprocess.Popen[str] | None = None
        w_closed = False
        try:
            proc_obj = subprocess.Popen(
                cmd,
                cwd=str(work_dir),
                env=clean_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                pass_fds=(w_fd,),
                preexec_fn=preexec,
            )
            os.close(w_fd)
            w_closed = True
            try:
                stdout_str, stderr_str = proc_obj.communicate(input=sentinel_token + "\n", timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc_obj.pid, signal.SIGKILL)
                except OSError:
                    proc_obj.kill()
                try:
                    proc_obj.communicate(timeout=2.0)
                except Exception:
                    pass
                return False, "timeout"

            # Read trusted completion sentinel strictly from private pipe FD (never stdout!)
            chunks: list[bytes] = []
            remaining = 4096
            while remaining > 0:
                chunk = os.read(r_fd, remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            observed_sentinel = b"".join(chunks).decode("utf-8", errors="ignore").strip()

            if proc_obj.returncode == 0 and hmac.compare_digest(observed_sentinel, expected_sentinel):
                return True, "pass"
            if proc_obj.returncode == 0:
                return False, "missing_trusted_completion_sentinel: exit 0 without verified check() completion"
            err = (stderr_str or stdout_str or f"exit={proc_obj.returncode}").strip().splitlines()
            return False, err[-1][:200] if err else f"exit={proc_obj.returncode}"
        finally:
            if not w_closed:
                try:
                    os.close(w_fd)
                except OSError:
                    pass
            try:
                os.close(r_fd)
            except OSError:
                pass


def normalize_numeric_str(raw: str) -> str | None:
    """Normalize numeric strings (strip $, commas, trailing .0) for exact GSM8K comparison."""
    cleaned = raw.strip().replace("$", "").replace(",", "")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from GSM8K gold string or LLM reasoning output."""
    for pat in (HASH_ANSWER_RE, BOXED_ANSWER_RE):
        matches = pat.findall(text)
        if matches:
            norm = normalize_numeric_str(matches[-1])
            if norm is not None:
                return norm
    nums = LAST_NUMBER_RE.findall(text)
    if nums:
        return normalize_numeric_str(nums[-1])
    return None


@dataclass(frozen=True)
class RetentionGateResult:
    humaneval_passed: int
    humaneval_total: int
    humaneval_pct: float
    gsm8k_passed: int
    gsm8k_total: int
    gsm8k_pct: float
    humaneval_source: str
    gsm8k_source: str
    max_drop_pp: float
    baseline_humaneval_pct: float | None
    baseline_gsm8k_pct: float | None
    humaneval_delta_pp: float | None
    gsm8k_delta_pp: float | None
    retention_gate_passed: bool
    dry_run: bool
    elapsed_s: float
    evaluated_model_id: str = ""
    expected_model_id: str | None = None
    adapter_id: str | None = None
    adapter_sha256: str | None = None
    report_timestamp_utc: str = ""
    served_model_verified: bool = False
    # B11: True live response-model attestation & adapter target/probe verification
    response_models_seen: tuple[str, ...] = ()
    response_model_verified: bool = False
    base_revision: str | None = None
    adapter_target_modules_verified: bool | None = None
    adapter_target_modules_count: int | None = None
    candidate_probe_response_sha256: str | None = None
    candidate_probe_differs_from_base: bool | None = None
    # B12: Ordered case digests, dataset revisions, prompt/scorer config & exact deltas
    humaneval_case_ids_sha256: str = ""
    gsm8k_case_ids_sha256: str = ""
    humaneval_dataset_revision: str = ""
    gsm8k_dataset_revision: str = ""
    prompt_scorer_config_sha256: str = ""
    humaneval_exact_delta_pp: float | None = None
    gsm8k_exact_delta_pp: float | None = None
    baseline_humaneval_passed: int | None = None
    baseline_gsm8k_passed: int | None = None
    # B13: Distinct sandbox backend & infra-status telemetry
    status: str = "ok"
    sandbox_mode: str = ""
    sandbox_infra_error_count: int = 0
    candidate_probe_prompt: str | None = None
    # R4: Seed provenance, full scoring-input digests & cryptographic ledger binding
    eval_seed: int = EVAL_SEED
    humaneval_scoring_inputs_sha256: str = ""
    gsm8k_scoring_inputs_sha256: str = ""
    ledger_sha256: str | None = None
    ledger_rows: int = 0


ADAPTER_DIR_HASH_FORMAT_VERSION = "canonical_stream_v1"


def compute_adapter_dir_sha256(adapter_dir: Path) -> str:
    """Compute a deterministic SHA-256 digest over all artifact files in an adapter directory.

    Canonical format (`canonical_stream_v1`): excludes `adapter_manifest.json` so the manifest
    itself can store `adapter_sha256` cleanly; sorts files by POSIX relative path and streams
    `rel_posix_utf8 + NUL + raw_bytes + NUL`.
    """
    root = Path(adapter_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Adapter directory does not exist: {root}")
    hasher = hashlib.sha256()
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.name != "adapter_manifest.json"),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    if not files:
        raise ValueError(f"Adapter directory contains no artifact files: {root}")
    for path in files:
        rel = path.relative_to(root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(chunk)
        hasher.update(b"\x00")
    return hasher.hexdigest()


def _read_safetensors_tensor_names(weights_path: Path) -> set[str]:
    """Read tensor key names from a `.safetensors` header using pure stdlib (no extra deps)."""
    import struct

    with weights_path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {weights_path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header size {hdr_len} in {weights_path}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return {str(k) for k in hdr.keys() if k != "__metadata__"}


def verify_adapter_target_modules(
    adapter_dir: Path,
    expected_target_modules: Sequence[str],
) -> dict[str, Any]:
    """Verify `adapter_config.json` (and safetensors weights when present) covers all `expected_target_modules` (B11)."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Adapter config missing for target-module attestation: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_targets = cfg.get("target_modules")
    if isinstance(raw_targets, str):
        actual_list = [raw_targets]
    elif isinstance(raw_targets, list):
        actual_list = [str(t) for t in raw_targets if str(t).strip()]
    else:
        raise ValueError(f"Invalid target_modules in {cfg_path}: {raw_targets!r}")

    actual_set = set(actual_list)
    actual_leaves = {t.rsplit(".", 1)[-1] for t in actual_list}
    weights_path = Path(adapter_dir) / "adapter_model.safetensors"
    weight_modules: set[str] | None = None
    if weights_path.is_file():
        tensor_names = _read_safetensors_tensor_names(weights_path)
        mods_a: set[str] = set()
        mods_b: set[str] = set()
        for tname in tensor_names:
            norm = tname
            if norm.startswith("base_model.model."):
                norm = norm[len("base_model.model.") :]
            if norm.endswith(".lora_A.weight"):
                mods_a.add(norm[: -len(".lora_A.weight")])
            elif norm.endswith(".lora_B.weight"):
                mods_b.add(norm[: -len(".lora_B.weight")])
        weight_modules = mods_a & mods_b

    missing: list[str] = []
    for exp in expected_target_modules:
        if exp in actual_set:
            continue
        exp_leaf = exp.rsplit(".", 1)[-1]
        if exp_leaf not in actual_leaves:
            missing.append(exp)
            continue
        # When config uses vLLM leaf suffixes and safetensors exist, strictly verify exact dotted module weights!
        if weight_modules is not None and "." in exp:
            if exp not in weight_modules and f"model.{exp}" not in weight_modules:
                missing.append(exp)

    if missing:
        raise ValueError(
            f"Adapter target_modules attestation failed for {cfg_path}: missing {missing[:8]}"
        )
    return {
        "verified": True,
        "target_modules_count": len(actual_list),
        "expected_checked": len(expected_target_modules),
        "safetensors_modules_verified": len(weight_modules) if weight_modules is not None else None,
    }


def verify_served_model_identity(
    base_url: str,
    *,
    model: str,
    api_key: str = "EMPTY",
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Query OpenAI-compatible `/models` endpoint and verify `model` is actively served."""
    import httpx

    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    resp = httpx.get(url, headers=headers, timeout=timeout_s)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Served-model identity check failed: GET {url} returned HTTP {resp.status_code}"
        )
    payload = resp.json()
    served_ids = [
        str(item.get("id"))
        for item in (payload.get("data") or [])
        if isinstance(item, dict) and item.get("id")
    ]
    if model not in served_ids:
        raise ValueError(
            f"Served-model identity mismatch: expected {model!r} at {url}, "
            f"but endpoint serves {served_ids!r}"
        )
    return {"models_url": url, "served_model_ids": served_ids, "verified_model_id": model}


def evaluate_retention_gate(
    humaneval_pct: float,
    gsm8k_pct: float,
    baseline_humaneval_pct: float | None,
    baseline_gsm8k_pct: float | None,
    max_drop_pp: float = 1.0,
) -> tuple[bool, float | None, float | None]:
    """Return `(passed, humaneval_delta_pp, gsm8k_delta_pp)` under the <= max_drop_pp gate."""
    for score in (humaneval_pct, gsm8k_pct, baseline_humaneval_pct, baseline_gsm8k_pct):
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 100):
            raise ValueError("Retention percentages must be finite and in [0, 100]")
    if not math.isfinite(max_drop_pp) or max_drop_pp < 0:
        raise ValueError("max_drop_pp must be finite and nonnegative")
    he_delta = None if baseline_humaneval_pct is None else humaneval_pct - baseline_humaneval_pct
    gsm_delta = None if baseline_gsm8k_pct is None else gsm8k_pct - baseline_gsm8k_pct
    passed = all(delta is not None and delta >= -max_drop_pp - 1e-9 for delta in (he_delta, gsm_delta))
    return passed, he_delta, gsm_delta


def evaluate_retention_gate_exact_counts(
    *,
    humaneval_passed: int,
    humaneval_total: int,
    gsm8k_passed: int,
    gsm8k_total: int,
    baseline_humaneval_passed: int,
    baseline_humaneval_total: int,
    baseline_gsm8k_passed: int,
    baseline_gsm8k_total: int,
    max_drop_pp: float = 1.0,
) -> tuple[bool, float, float]:
    """Compare exact unrounded pass rates from integer counts (B12), rejecting > max_drop_pp on either benchmark."""
    if humaneval_total <= 0 or gsm8k_total <= 0:
        raise ValueError("Evaluation totals must be positive integers")
    if (humaneval_total, gsm8k_total) != (baseline_humaneval_total, baseline_gsm8k_total):
        raise ValueError(
            f"Baseline and candidate totals differ: baseline=({baseline_humaneval_total}, {baseline_gsm8k_total}) "
            f"vs candidate=({humaneval_total}, {gsm8k_total})"
        )
    if not (0 <= humaneval_passed <= humaneval_total) or not (0 <= baseline_humaneval_passed <= baseline_humaneval_total):
        raise ValueError("HumanEval passed counts out of bounds")
    if not (0 <= gsm8k_passed <= gsm8k_total) or not (0 <= baseline_gsm8k_passed <= baseline_gsm8k_total):
        raise ValueError("GSM8K passed counts out of bounds")
    if not math.isfinite(max_drop_pp) or max_drop_pp < 0:
        raise ValueError("max_drop_pp must be finite and nonnegative")

    he_exact_delta = (100.0 * humaneval_passed / humaneval_total) - (
        100.0 * baseline_humaneval_passed / baseline_humaneval_total
    )
    gsm_exact_delta = (100.0 * gsm8k_passed / gsm8k_total) - (
        100.0 * baseline_gsm8k_passed / baseline_gsm8k_total
    )
    passed = (he_exact_delta >= -max_drop_pp - 1e-9) and (gsm_exact_delta >= -max_drop_pp - 1e-9)
    return passed, he_exact_delta, gsm_exact_delta


def parse_openai_chat_completion_response(payload: Mapping[str, Any]) -> tuple[str, str]:
    """Strictly parse raw OpenAI-compatible JSON completion response without faking `model` (B11).

    Preserves missing, null, non-string, or whitespace-only `model` strictly as `""`
    (NEVER substitutes the requested model ID!).
    """
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object from chat/completions, got {type(payload).__name__}")
    raw_model_val = payload.get("model")
    raw_model = raw_model_val.strip() if isinstance(raw_model_val, str) else ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise ValueError("Chat completion JSON missing non-empty choices[0]")
    msg = choices[0].get("message")
    if not isinstance(msg, Mapping):
        raise ValueError("Chat completion choices[0] missing message object")
    content_val = msg.get("content")
    content = content_val if isinstance(content_val, str) else ""
    return content, raw_model


class _StrictIdentityOpenAIClient:
    """Direct HTTP OpenAI-compatible chat client preserving missing `response.model` as `""` (B11)."""

    def __init__(
        self,
        *,
        model_id: str,
        base_url: str,
        api_key: str = "EMPTY",
        timeout_sec: float = 120.0,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_sec = float(timeout_sec)

    def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int = 42,
    ) -> LLMResponse:
        import httpx

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if tools:
            body["tools"] = list(tools)
            body["tool_choice"] = "auto"
        resp = httpx.post(url, json=body, headers=headers, timeout=self.timeout_sec)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Chat completion HTTP {resp.status_code} from {url}: {resp.text[:300]}"
            )
        content, raw_model = parse_openai_chat_completion_response(resp.json())
        return LLMResponse(content=content, raw_model=raw_model)


def _solve_humaneval_llm(client: ChatModelClient, prompt: str, *, seed: int = EVAL_SEED) -> tuple[str, str]:
    resp = client.complete(
        messages=[
            {"role": "system", "content": HUMANEVAL_SYSTEM_PROMPT},
            {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{prompt}\n```"},
        ],
        temperature=EVAL_TEMPERATURE,
        max_tokens=HUMANEVAL_MAX_TOKENS,
        seed=int(seed),
    )
    raw_val = getattr(resp, "raw_model", None)
    raw_model = raw_val.strip() if isinstance(raw_val, str) else ""
    return resp.content, raw_model


def _solve_gsm8k_llm(client: ChatModelClient, question: str, *, seed: int = EVAL_SEED) -> tuple[str, str]:
    resp = client.complete(
        messages=[
            {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=EVAL_TEMPERATURE,
        max_tokens=GSM8K_MAX_TOKENS,
        seed=int(seed),
    )
    raw_val = getattr(resp, "raw_model", None)
    raw_model = raw_val.strip() if isinstance(raw_val, str) else ""
    return resp.content, raw_model


def _check_live_response_model(
    raw_model: str,
    *,
    expected_model: str,
    adapter_id: str | None,
    base_model_id: str | None,
    seen: set[str],
) -> None:
    """Fail closed if a completion response returned a missing or mismatched model ID (B11)."""
    if not raw_model or not raw_model.strip():
        raise ValueError(
            f"Live completion returned empty response.model (expected {expected_model!r})"
        )
    seen.add(raw_model)
    if raw_model != expected_model:
        raise ValueError(
            f"Completion response.model mismatch: expected {expected_model!r}, got {raw_model!r}"
        )
    if adapter_id is not None and base_model_id is not None and raw_model == base_model_id:
        raise ValueError(
            f"Completion response.model returned base model {base_model_id!r} for candidate adapter {adapter_id!r}"
        )


_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def validate_measured_retention_baseline(
    baseline_json: Path | str,
    *,
    expected_humaneval_limit: int,
    expected_gsm8k_limit: int,
    expected_base_revision: str | None = None,
    require_docker_sandbox: bool = True,
) -> dict[str, Any]:
    """Canonical shared validator for measured `eval_retention.py` baseline JSON receipts (B12).

    Shared identically by `lever_b/eval_retention.py` AND `moonshot_rlvr/run_rest_em_spark.py`
    preflight so a serialized `eval_retention.py` baseline passes execute preflight with ZERO
    schema mismatch and rejects unisolated, failed, or unprovenanced baselines fail-closed!

    Requires:
      - `dry_run is False`
      - `status == "ok"` (strictly rejects `sandbox_unavailable` or any non-ok status)
      - `sandbox_infra_error_count == 0`
      - `sandbox_mode == "docker"` (when `require_docker_sandbox=True`)
      - `humaneval_total == expected_humaneval_limit`, `gsm8k_total == expected_gsm8k_limit`
      - integer `humaneval_passed` in `[0, humaneval_total]`, `gsm8k_passed` in `[0, gsm8k_total]`
      - finite `humaneval_pct` & `gsm8k_pct` consistent with integer pass counts (within 0.02 pp)
      - strict 64-hex `humaneval_case_ids_sha256`, `gsm8k_case_ids_sha256`, and `prompt_scorer_config_sha256`
      - non-empty `humaneval_dataset_revision`, `gsm8k_dataset_revision`, and `base_revision`
        (matching `expected_base_revision` when provided)
    """
    bpath = Path(baseline_json)
    if not bpath.exists():
        raise FileNotFoundError(f"Retention baseline JSON not found: {bpath}")
    raw_bytes = bpath.read_bytes()
    try:
        meta = json.loads(raw_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Retention baseline JSON is malformed: {bpath}: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"Retention baseline JSON must be an object: {bpath}")

    if meta.get("dry_run") is not False:
        raise ValueError(
            f"Retention baseline must be a live measured receipt with dry_run=false, got {meta.get('dry_run')!r} (B12)"
        )

    b_status = meta.get("status")
    if b_status != "ok":
        raise ValueError(
            f"Retention baseline requires status='ok' (rejecting sandbox_unavailable/failed receipts), got {b_status!r} (B12)"
        )
    infra_errs = meta.get("sandbox_infra_error_count", 0)
    if isinstance(infra_errs, bool) or not isinstance(infra_errs, int) or infra_errs != 0:
        raise ValueError(
            f"Retention baseline has non-zero or invalid sandbox_infra_error_count={infra_errs!r} (B12)"
        )
    b_sandbox = meta.get("sandbox_mode")
    if require_docker_sandbox and b_sandbox != "docker":
        raise ValueError(
            f"Retention baseline must be measured with sandbox_mode='docker', got {b_sandbox!r} (B12/B13)"
        )

    he_total = meta.get("humaneval_total")
    gsm_total = meta.get("gsm8k_total")
    if isinstance(he_total, bool) or not isinstance(he_total, int) or he_total <= 0:
        raise ValueError(f"Retention baseline missing positive integer humaneval_total: {he_total!r}")
    if isinstance(gsm_total, bool) or not isinstance(gsm_total, int) or gsm_total <= 0:
        raise ValueError(f"Retention baseline missing positive integer gsm8k_total: {gsm_total!r}")
    if he_total != expected_humaneval_limit:
        raise ValueError(
            f"Retention baseline humaneval_total={he_total} != configured humaneval_limit={expected_humaneval_limit}. "
            "Align --humaneval-limit with the measured baseline BEFORE running rollouts (B12)."
        )
    if gsm_total != expected_gsm8k_limit:
        raise ValueError(
            f"Retention baseline gsm8k_total={gsm_total} != configured gsm8k_limit={expected_gsm8k_limit}. "
            "Align --gsm8k-limit with the measured baseline BEFORE running rollouts (B12)."
        )

    he_passed = meta.get("humaneval_passed")
    gsm_passed = meta.get("gsm8k_passed")
    if isinstance(he_passed, bool) or not isinstance(he_passed, int) or not (0 <= he_passed <= he_total):
        raise ValueError(f"Retention baseline invalid humaneval_passed={he_passed!r} for total={he_total}")
    if isinstance(gsm_passed, bool) or not isinstance(gsm_passed, int) or not (0 <= gsm_passed <= gsm_total):
        raise ValueError(f"Retention baseline invalid gsm8k_passed={gsm_passed!r} for total={gsm_total}")

    for pct_key, passed_n, total_n in (
        ("humaneval_pct", he_passed, he_total),
        ("gsm8k_pct", gsm_passed, gsm_total),
    ):
        val = meta.get(pct_key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Retention baseline missing finite metric {pct_key!r}: {val!r}")
        expected_pct = 100.0 * passed_n / total_n
        if abs(float(val) - expected_pct) > 0.02:
            raise ValueError(
                f"Retention baseline {pct_key}={val} inconsistent with {passed_n}/{total_n} ({expected_pct:.2f}%)"
            )

    for sha_key in (
        "humaneval_case_ids_sha256",
        "gsm8k_case_ids_sha256",
        "prompt_scorer_config_sha256",
    ):
        sv = meta.get(sha_key)
        if not isinstance(sv, str) or not _HEX64_RE.fullmatch(sv.strip()):
            raise ValueError(f"Retention baseline missing valid 64-hex {sha_key!r}: {sv!r} (B12)")

    for rev_key in ("humaneval_dataset_revision", "gsm8k_dataset_revision"):
        rv = meta.get(rev_key)
        if not isinstance(rv, str) or not rv.strip():
            raise ValueError(f"Retention baseline missing non-empty {rev_key!r}: {rv!r} (B12)")

    b_rev = meta.get("base_revision")
    if not isinstance(b_rev, str) or not b_rev.strip():
        raise ValueError(f"Retention baseline missing non-empty base_revision: {b_rev!r} (B12)")
    if expected_base_revision and b_rev != expected_base_revision:
        raise ValueError(
            f"Retention baseline base_revision={b_rev!r} != expected_base_revision={expected_base_revision!r} (B12)"
        )

    return {
        "baseline_json": str(bpath),
        "baseline_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "dry_run": False,
        "status": b_status,
        "sandbox_mode": b_sandbox,
        "humaneval_passed": he_passed,
        "humaneval_total": he_total,
        "humaneval_pct": float(meta["humaneval_pct"]),
        "gsm8k_passed": gsm_passed,
        "gsm8k_total": gsm_total,
        "gsm8k_pct": float(meta["gsm8k_pct"]),
        "humaneval_case_ids_sha256": meta["humaneval_case_ids_sha256"],
        "gsm8k_case_ids_sha256": meta["gsm8k_case_ids_sha256"],
        "prompt_scorer_config_sha256": meta["prompt_scorer_config_sha256"],
        "humaneval_dataset_revision": meta["humaneval_dataset_revision"],
        "gsm8k_dataset_revision": meta["gsm8k_dataset_revision"],
        "base_revision": b_rev,
        "candidate_probe_prompt": meta.get("candidate_probe_prompt"),
        "candidate_probe_response_sha256": meta.get("candidate_probe_response_sha256"),
    }


def _validate_enforced_baseline(
    baseline: Mapping[str, Any],
    *,
    he_total: int,
    gsm_total: int,
    he_case_sha: str,
    gsm_case_sha: str,
    he_scoring_sha: str | None = None,
    gsm_scoring_sha: str | None = None,
    prompt_scorer_sha: str,
    he_rev: str,
    gsm_rev: str,
    base_revision: str | None,
) -> tuple[int, int]:
    """Validate revision-bound, case-digest-bound baseline receipt fail-closed (B12)."""
    if baseline.get("dry_run") is not False:
        raise ValueError("Enforcement requires a measured baseline with dry_run=false")
    if baseline.get("status") != "ok":
        raise ValueError(f"Enforcement requires baseline status='ok', got {baseline.get('status')!r} (B12)")
    if baseline.get("sandbox_mode") != "docker":
        raise ValueError(
            f"Enforcement requires baseline measured under sandbox_mode='docker', got {baseline.get('sandbox_mode')!r} (B12/B13)"
        )
    if baseline.get("sandbox_infra_error_count", 0) != 0:
        raise ValueError(
            f"Enforcement rejects baseline with sandbox_infra_error_count={baseline.get('sandbox_infra_error_count')!r} (B12)"
        )
    if (baseline.get("humaneval_total"), baseline.get("gsm8k_total")) != (he_total, gsm_total):
        raise ValueError(
            f"Baseline and candidate evaluation counts differ: "
            f"baseline=({baseline.get('humaneval_total')}, {baseline.get('gsm8k_total')}) "
            f"vs candidate=({he_total}, {gsm_total})"
        )

    b_he_sha = baseline.get("humaneval_case_ids_sha256")
    b_gsm_sha = baseline.get("gsm8k_case_ids_sha256")
    if not isinstance(b_he_sha, str) or not _HEX64_RE.fullmatch(b_he_sha.strip()) or b_he_sha != he_case_sha:
        raise ValueError(
            f"HumanEval ordered case ID digest mismatch: baseline={b_he_sha!r}, candidate={he_case_sha!r}"
        )
    if not isinstance(b_gsm_sha, str) or not _HEX64_RE.fullmatch(b_gsm_sha.strip()) or b_gsm_sha != gsm_case_sha:
        raise ValueError(
            f"GSM8K ordered case ID digest mismatch: baseline={b_gsm_sha!r}, candidate={gsm_case_sha!r}"
        )
    b_he_scoring_sha = baseline.get("humaneval_scoring_inputs_sha256")
    if he_scoring_sha is not None and b_he_scoring_sha is not None:
        if not isinstance(b_he_scoring_sha, str) or not _HEX64_RE.fullmatch(b_he_scoring_sha.strip()) or b_he_scoring_sha != he_scoring_sha:
            raise ValueError(
                f"HumanEval scoring-inputs digest mismatch: baseline={b_he_scoring_sha!r}, candidate={he_scoring_sha!r}"
            )
    b_gsm_scoring_sha = baseline.get("gsm8k_scoring_inputs_sha256")
    if gsm_scoring_sha is not None and b_gsm_scoring_sha is not None:
        if not isinstance(b_gsm_scoring_sha, str) or not _HEX64_RE.fullmatch(b_gsm_scoring_sha.strip()) or b_gsm_scoring_sha != gsm_scoring_sha:
            raise ValueError(
                f"GSM8K scoring-inputs digest mismatch: baseline={b_gsm_scoring_sha!r}, candidate={gsm_scoring_sha!r}"
            )

    b_scorer_sha = baseline.get("prompt_scorer_config_sha256")
    if (
        not isinstance(b_scorer_sha, str)
        or not _HEX64_RE.fullmatch(b_scorer_sha.strip())
        or b_scorer_sha != prompt_scorer_sha
    ):
        raise ValueError(
            f"Prompt/scorer config digest mismatch or missing: baseline={b_scorer_sha!r}, candidate={prompt_scorer_sha!r}"
        )

    b_he_rev = baseline.get("humaneval_dataset_revision")
    if not isinstance(b_he_rev, str) or not b_he_rev.strip() or b_he_rev != he_rev:
        raise ValueError(
            f"HumanEval dataset revision mismatch or missing: baseline={b_he_rev!r}, candidate={he_rev!r}"
        )
    b_gsm_rev = baseline.get("gsm8k_dataset_revision")
    if not isinstance(b_gsm_rev, str) or not b_gsm_rev.strip() or b_gsm_rev != gsm_rev:
        raise ValueError(
            f"GSM8K dataset revision mismatch or missing: baseline={b_gsm_rev!r}, candidate={gsm_rev!r}"
        )

    b_model_rev = baseline.get("base_revision")
    if not isinstance(b_model_rev, str) or not b_model_rev.strip():
        raise ValueError(f"Baseline missing required base_revision: {b_model_rev!r} (B12)")
    if base_revision and b_model_rev != base_revision:
        raise ValueError(
            f"Base model revision mismatch: baseline={b_model_rev!r}, candidate={base_revision!r}"
        )

    b_he_passed = baseline.get("humaneval_passed")
    b_gsm_passed = baseline.get("gsm8k_passed")
    if not isinstance(b_he_passed, int) or isinstance(b_he_passed, bool):
        raise ValueError(f"Baseline receipt missing integer humaneval_passed: {b_he_passed!r}")
    if not isinstance(b_gsm_passed, int) or isinstance(b_gsm_passed, bool):
        raise ValueError(f"Baseline receipt missing integer gsm8k_passed: {b_gsm_passed!r}")
    if not (0 <= b_he_passed <= he_total) or not (0 <= b_gsm_passed <= gsm_total):
        raise ValueError("Baseline passed counts out of bounds for totals")

    # Reject tampered percentages inconsistent with integer passed/total counts
    if "humaneval_pct" in baseline:
        expected_he_pct = 100.0 * b_he_passed / he_total
        if abs(float(baseline["humaneval_pct"]) - expected_he_pct) > 0.02:
            raise ValueError(
                f"Baseline humaneval_pct={baseline['humaneval_pct']} inconsistent with "
                f"{b_he_passed}/{he_total} ({expected_he_pct:.2f}%)"
            )
    if "gsm8k_pct" in baseline:
        expected_gsm_pct = 100.0 * b_gsm_passed / gsm_total
        if abs(float(baseline["gsm8k_pct"]) - expected_gsm_pct) > 0.02:
            raise ValueError(
                f"Baseline gsm8k_pct={baseline['gsm8k_pct']} inconsistent with "
                f"{b_gsm_passed}/{gsm_total} ({expected_gsm_pct:.2f}%)"
            )

    return b_he_passed, b_gsm_passed


def canonicalize_sha256_hex(
    raw: Any,
    *,
    field_name: str = "base_probe_response_sha256",
) -> str | None:
    """Validate and canonicalize a 64-hex SHA-256 string to strict lowercase with no padding (B11)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"Malformed {field_name}={raw!r}: expected strict 64-hex SHA-256 string (B11)")
    cleaned = raw.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", cleaned):
        raise ValueError(f"Malformed {field_name}={raw!r}: expected strict 64-hex SHA-256 (B11)")
    return cleaned


def run_retention_eval(
    *,
    hf_cache: Path = DEFAULT_HF_CACHE,
    base_url: str = "http://localhost:8000/v1",
    model: str = "Qwen/Qwen4-35B-A3B",
    api_key: str = "EMPTY",
    limit: int | None = None,
    humaneval_limit: int | None = None,
    gsm8k_limit: int | None = None,
    dry_run: bool = False,
    baseline_json: Path | None = None,
    max_drop_pp: float = 1.0,
    ledger_path: Path | None = None,
    enforce_gate: bool = False,
    expected_model_id: str | None = None,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    adapter_dir: Path | None = None,
    base_model_id: str | None = None,
    base_revision: str | None = None,
    expected_target_modules: Sequence[str] | None = None,
    candidate_probe_prompt: str | None = None,
    base_probe_response_sha256: str | None = None,
    require_candidate_probe_diff: bool = False,
    verify_endpoint_models: bool = True,
    sandbox_mode: str = "auto",
    sandbox_docker_image: str = DEFAULT_SANDBOX_DOCKER_IMAGE,
    sandbox_scratch_root: Path | None = None,
    container_workspace_dir: str | None = None,
    host_workspace_dir: str | None = None,
    seed: int = EVAL_SEED,
    overwrite_ledger: bool = True,
    client: ChatModelClient | None = None,
) -> RetentionGateResult:
    t0 = time.monotonic()
    eff_seed = int(seed)
    # B11: Fail fast on malformed probe digest and canonicalize once to lowercase 64-hex!
    canonical_base_probe_sha = canonicalize_sha256_hex(
        base_probe_response_sha256,
        field_name="base_probe_response_sha256",
    )
    if enforce_gate and (dry_run or baseline_json is None):
        raise ValueError("Enforcement requires live model responses and a measured baseline")
    if sandbox_mode not in ("auto", "docker", "subprocess"):
        raise ValueError(f"Unsupported sandbox_mode={sandbox_mode!r}; expected 'auto', 'docker', or 'subprocess'")

    # B13: When --enforce-gate is enabled, REQUIRE sandbox_mode='docker' (NEVER silently fall back to host python!)
    eff_sandbox_mode = sandbox_mode
    if enforce_gate:
        if sandbox_mode == "subprocess":
            raise ValueError(
                "Enforced retention gate (--enforce-gate) requires sandbox_mode='docker'; "
                "host-privileged subprocess execution is forbidden (B13)"
            )
        eff_sandbox_mode = "docker"
    if expected_model_id is not None and model != expected_model_id:
        raise ValueError(
            f"Model identity mismatch: --model={model!r} does not match --expected-model-id={expected_model_id!r}"
        )
    if adapter_id is not None and base_model_id is not None and model == base_model_id:
        raise ValueError(
            f"Refusing to evaluate base model endpoint {base_model_id!r} as candidate adapter {adapter_id!r}"
        )
    if adapter_dir is not None and adapter_sha256 is not None:
        actual_sha = compute_adapter_dir_sha256(adapter_dir)
        if actual_sha != adapter_sha256:
            raise ValueError(
                f"Adapter SHA-256 mismatch for {adapter_dir}: expected {adapter_sha256}, got {actual_sha}"
            )

    target_mod_verified: bool | None = None
    target_mod_count: int | None = None
    if expected_target_modules:
        if adapter_dir is None:
            raise ValueError("--expected-target-modules requires --adapter-dir for attestation")
        att = verify_adapter_target_modules(adapter_dir, expected_target_modules)
        target_mod_verified = bool(att["verified"])
        target_mod_count = int(att["target_modules_count"])

    baseline = json.loads(baseline_json.read_text(encoding="utf-8")) if baseline_json is not None else None
    if enforce_gate and baseline is not None and baseline.get("dry_run") is not False:
        raise ValueError("Enforcement requires a measured baseline with dry_run=false")

    # B12: Independent HumanEval (default 164) & GSM8K (default 100) budgets!
    eff_he_limit = (
        humaneval_limit
        if humaneval_limit is not None
        else (limit if limit is not None else DEFAULT_HUMANEVAL_LIMIT)
    )
    eff_gsm_limit = (
        gsm8k_limit
        if gsm8k_limit is not None
        else (limit if limit is not None else DEFAULT_GSM8K_LIMIT)
    )
    if eff_he_limit <= 0 or eff_gsm_limit <= 0:
        raise ValueError(
            f"Benchmark limits must be positive integers, got humaneval_limit={eff_he_limit}, gsm8k_limit={eff_gsm_limit}"
        )

    # B13: Fail closed with distinct `sandbox_unavailable` infra status BEFORE executing any
    # live candidate completions/tests whenever isolated Docker sandbox is required.
    if enforce_gate and not _docker_sandbox_available(sandbox_docker_image):
        raise SandboxUnavailableError(
            f"sandbox_unavailable: --enforce-gate requires isolated Docker sandbox image "
            f"{sandbox_docker_image!r}, but Docker daemon or image is unavailable (B13)"
        )
    if eff_sandbox_mode == "docker" and not dry_run and not _docker_sandbox_available(sandbox_docker_image):
        raise SandboxUnavailableError(
            f"sandbox_unavailable: requested sandbox_mode='docker' with image "
            f"{sandbox_docker_image!r}, but Docker daemon or image is unavailable (B13)"
        )
    if eff_sandbox_mode == "auto" and not dry_run:
        eff_sandbox_mode = "docker" if _docker_sandbox_available(sandbox_docker_image) else "subprocess"

    catalog_verified = False
    if not dry_run and verify_endpoint_models:
        verify_served_model_identity(base_url, model=model, api_key=api_key)
        catalog_verified = True

    he_parquet = find_cached_parquet(hf_cache, "datasets--openai--openai_humaneval", "openai_humaneval/test-*.parquet")
    gsm_parquet = find_cached_parquet(hf_cache, "datasets--openai--gsm8k", "main/test-*.parquet")

    if he_parquet is not None:
        he_rows = load_parquet_rows(he_parquet, limit=eff_he_limit)
        he_source = str(he_parquet)
        he_rev = extract_hf_snapshot_revision(he_parquet)
        if not dry_run and len(he_rows) < eff_he_limit:
            raise ValueError(
                f"HumanEval parquet {he_parquet} has only {len(he_rows)} rows (< requested humaneval_limit={eff_he_limit})"
            )
    elif dry_run:
        he_rows = DRY_RUN_HUMANEVAL_FIXTURES[:eff_he_limit]
        he_source = "builtin_dry_run_fixture"
        he_rev = "builtin_dry_run_fixture"
    else:
        raise FileNotFoundError(f"HumanEval parquet not found under {hf_cache}")

    if gsm_parquet is not None:
        gsm_rows = load_parquet_rows(gsm_parquet, limit=eff_gsm_limit)
        gsm_source = str(gsm_parquet)
        gsm_rev = extract_hf_snapshot_revision(gsm_parquet)
        if not dry_run and len(gsm_rows) < eff_gsm_limit:
            raise ValueError(
                f"GSM8K parquet {gsm_parquet} has only {len(gsm_rows)} rows (< requested gsm8k_limit={eff_gsm_limit})"
            )
    elif dry_run:
        gsm_rows = DRY_RUN_GSM8K_FIXTURES[:eff_gsm_limit]
        gsm_source = "builtin_dry_run_fixture"
        gsm_rev = "builtin_dry_run_fixture"
    else:
        raise FileNotFoundError(f"GSM8K parquet not found under {hf_cache}")

    if not he_rows or not gsm_rows:
        raise ValueError("Both retention datasets must contain examples")

    he_case_sha = compute_humaneval_case_ids_sha256(he_rows)
    gsm_case_sha = compute_gsm8k_case_ids_sha256(gsm_rows)
    he_scoring_sha = compute_humaneval_scoring_inputs_sha256(he_rows)
    gsm_scoring_sha = compute_gsm8k_scoring_inputs_sha256(gsm_rows)
    prompt_scorer_sha = compute_prompt_scorer_config_sha256(seed=eff_seed)

    base_he_passed: int | None = None
    base_gsm_passed: int | None = None
    if enforce_gate:
        assert baseline is not None
        base_he_passed, base_gsm_passed = _validate_enforced_baseline(
            baseline,
            he_total=len(he_rows),
            gsm_total=len(gsm_rows),
            he_case_sha=he_case_sha,
            gsm_case_sha=gsm_case_sha,
            he_scoring_sha=he_scoring_sha,
            gsm_scoring_sha=gsm_scoring_sha,
            prompt_scorer_sha=prompt_scorer_sha,
            he_rev=he_rev,
            gsm_rev=gsm_rev,
            base_revision=base_revision,
        )
    elif baseline is not None:
        if isinstance(baseline.get("humaneval_passed"), int) and not isinstance(baseline.get("humaneval_passed"), bool):
            base_he_passed = int(baseline["humaneval_passed"])
        if isinstance(baseline.get("gsm8k_passed"), int) and not isinstance(baseline.get("gsm8k_passed"), bool):
            base_gsm_passed = int(baseline["gsm8k_passed"])

    active_client: Any = client
    if not dry_run and active_client is None:
        # B11: Use direct strict HTTP parser that preserves missing/empty response.model as "" (never faking model_id!)
        active_client = _StrictIdentityOpenAIClient(
            model_id=model,
            base_url=base_url,
            api_key=api_key,
            timeout_sec=120.0,
        )

    tmp_ledger_path: Path | None = None
    ledger: VerificationLedger | None = None
    if ledger_path is not None:
        ledger_path = Path(ledger_path)
        if overwrite_ledger:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_ledger_path = ledger_path.parent / f".{ledger_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
            if tmp_ledger_path.exists():
                tmp_ledger_path.unlink()
            ledger = VerificationLedger(tmp_ledger_path)
        else:
            ledger = VerificationLedger(ledger_path)
    response_models_seen: set[str] = set()

    try:
        # Optional deterministic candidate-sensitive probe (B11)
        probe_resp_sha: str | None = None
        probe_differs: bool | None = None
        if candidate_probe_prompt and not dry_run:
            assert active_client is not None
            probe_resp = active_client.complete(
                messages=[{"role": "user", "content": candidate_probe_prompt}],
                temperature=EVAL_TEMPERATURE,
                max_tokens=256,
                seed=eff_seed,
            )
            _check_live_response_model(
                str(getattr(probe_resp, "raw_model", "") or ""),
                expected_model=expected_model_id or model,
                adapter_id=adapter_id,
                base_model_id=base_model_id,
                seen=response_models_seen,
            )
            probe_resp_sha = hashlib.sha256((probe_resp.content or "").encode("utf-8")).hexdigest().lower()
            if canonical_base_probe_sha is not None:
                probe_differs = probe_resp_sha != canonical_base_probe_sha
                if require_candidate_probe_diff and not probe_differs:
                    raise ValueError(
                        "Candidate-sensitive probe FAILED: candidate model produced identical output "
                        f"hash ({probe_resp_sha}) to unadapted base model!"
                    )

        he_passed = 0
        for row in he_rows:
            if dry_run:
                completion = row["canonical_solution"]
            else:
                assert active_client is not None
                completion, raw_m = _solve_humaneval_llm(active_client, row["prompt"], seed=eff_seed)
                _check_live_response_model(
                    raw_m,
                    expected_model=expected_model_id or model,
                    adapter_id=adapter_id,
                    base_model_id=base_model_id,
                    seen=response_models_seen,
                )
            ok, detail = check_humaneval_solution(
                prompt=row["prompt"],
                completion_text=completion,
                test_code=row["test"],
                entry_point=row["entry_point"],
                sandbox_mode=eff_sandbox_mode,
                docker_image=sandbox_docker_image,
                sandbox_scratch_root=sandbox_scratch_root,
                container_workspace_dir=container_workspace_dir,
                host_workspace_dir=host_workspace_dir,
                raise_on_sandbox_unavailable=enforce_gate,
            )
            if ok:
                he_passed += 1
            if ledger:
                ledger.append(
                    benchmark="retention_humaneval",
                    task_id=str(row["task_id"]),
                    event_type="PASS" if ok else "FAIL",
                    model_id=model,
                    method="dry_run" if dry_run else "vllm_eval",
                    seed=eff_seed,
                    payload={"detail": detail, "dry_run": dry_run},
                )

        gsm_passed = 0
        for idx, row in enumerate(gsm_rows):
            gold = extract_gsm8k_answer(str(row["answer"]))
            if dry_run:
                pred_text = str(row["answer"])
            else:
                assert active_client is not None
                pred_text, raw_m = _solve_gsm8k_llm(active_client, str(row["question"]), seed=eff_seed)
                _check_live_response_model(
                    raw_m,
                    expected_model=expected_model_id or model,
                    adapter_id=adapter_id,
                    base_model_id=base_model_id,
                    seen=response_models_seen,
                )
            pred = extract_gsm8k_answer(pred_text)
            ok = (gold is not None) and (pred == gold)
            if ok:
                gsm_passed += 1
            if ledger:
                ledger.append(
                    benchmark="retention_gsm8k",
                    task_id=str(row.get("task_id") or f"gsm8k_{idx}"),
                    event_type="PASS" if ok else "FAIL",
                    model_id=model,
                    method="dry_run" if dry_run else "vllm_eval",
                    seed=eff_seed,
                    payload={"gold": gold, "pred": pred, "dry_run": dry_run},
                )

        if tmp_ledger_path is not None and ledger_path is not None:
            os.replace(tmp_ledger_path, ledger_path)
            tmp_ledger_path = None
    finally:
        if tmp_ledger_path is not None and tmp_ledger_path.exists():
            try:
                tmp_ledger_path.unlink()
            except OSError:
                pass

    ledger_sha256: str | None = None
    ledger_rows = 0
    if ledger_path is not None and ledger_path.is_file():
        ledger_sha256 = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
        ledger_rows = int(ledger.count) if ledger is not None else 0

    he_pct = round(100.0 * he_passed / max(len(he_rows), 1), 2)
    gsm_pct = round(100.0 * gsm_passed / max(len(gsm_rows), 1), 2)

    base_he_pct: float | None = None
    base_gsm_pct: float | None = None
    he_exact_delta: float | None = None
    gsm_exact_delta: float | None = None

    if baseline is not None:
        base_he_pct = (
            round(100.0 * base_he_passed / len(he_rows), 2)
            if (base_he_passed is not None and baseline.get("humaneval_total") == len(he_rows))
            else float(baseline["humaneval_pct"])
        )
        base_gsm_pct = (
            round(100.0 * base_gsm_passed / len(gsm_rows), 2)
            if (base_gsm_passed is not None and baseline.get("gsm8k_total") == len(gsm_rows))
            else float(baseline["gsm8k_pct"])
        )

    if (
        baseline is not None
        and base_he_passed is not None
        and base_gsm_passed is not None
        and baseline.get("humaneval_total") == len(he_rows)
        and baseline.get("gsm8k_total") == len(gsm_rows)
    ):
        gate_ok, he_exact_delta, gsm_exact_delta = evaluate_retention_gate_exact_counts(
            humaneval_passed=he_passed,
            humaneval_total=len(he_rows),
            gsm8k_passed=gsm_passed,
            gsm8k_total=len(gsm_rows),
            baseline_humaneval_passed=base_he_passed,
            baseline_humaneval_total=int(baseline["humaneval_total"]),
            baseline_gsm8k_passed=base_gsm_passed,
            baseline_gsm8k_total=int(baseline["gsm8k_total"]),
            max_drop_pp=max_drop_pp,
        )
        he_delta = round(he_exact_delta, 2)
        gsm_delta = round(gsm_exact_delta, 2)
    else:
        gate_ok, he_delta, gsm_delta = evaluate_retention_gate(
            humaneval_pct=he_pct,
            gsm8k_pct=gsm_pct,
            baseline_humaneval_pct=base_he_pct,
            baseline_gsm8k_pct=base_gsm_pct,
            max_drop_pp=max_drop_pp,
        )
        he_exact_delta = he_delta
        gsm_exact_delta = gsm_delta

    sorted_seen = tuple(sorted(response_models_seen))
    response_model_verified = (
        (not dry_run)
        and len(sorted_seen) > 0
        and set(sorted_seen) == {expected_model_id or model}
    )
    served_verified = bool((not dry_run) and catalog_verified and response_model_verified)

    return RetentionGateResult(
        humaneval_passed=he_passed,
        humaneval_total=len(he_rows),
        humaneval_pct=he_pct,
        gsm8k_passed=gsm_passed,
        gsm8k_total=len(gsm_rows),
        gsm8k_pct=gsm_pct,
        humaneval_source=he_source,
        gsm8k_source=gsm_source,
        max_drop_pp=max_drop_pp,
        baseline_humaneval_pct=base_he_pct,
        baseline_gsm8k_pct=base_gsm_pct,
        humaneval_delta_pp=he_delta,
        gsm8k_delta_pp=gsm_delta,
        retention_gate_passed=gate_ok,
        dry_run=dry_run,
        elapsed_s=round(time.monotonic() - t0, 3),
        evaluated_model_id=model,
        expected_model_id=expected_model_id,
        adapter_id=adapter_id,
        adapter_sha256=adapter_sha256,
        report_timestamp_utc=datetime.now(timezone.utc).isoformat(),
        served_model_verified=served_verified,
        response_models_seen=sorted_seen,
        response_model_verified=response_model_verified,
        base_revision=base_revision,
        adapter_target_modules_verified=target_mod_verified,
        adapter_target_modules_count=target_mod_count,
        candidate_probe_response_sha256=probe_resp_sha,
        candidate_probe_differs_from_base=probe_differs,
        humaneval_case_ids_sha256=he_case_sha,
        gsm8k_case_ids_sha256=gsm_case_sha,
        humaneval_dataset_revision=he_rev,
        gsm8k_dataset_revision=gsm_rev,
        prompt_scorer_config_sha256=prompt_scorer_sha,
        humaneval_exact_delta_pp=round(he_exact_delta, 6) if he_exact_delta is not None else None,
        gsm8k_exact_delta_pp=round(gsm_exact_delta, 6) if gsm_exact_delta is not None else None,
        baseline_humaneval_passed=base_he_passed,
        baseline_gsm8k_passed=base_gsm_passed,
        status="ok",
        sandbox_mode=eff_sandbox_mode,
        sandbox_infra_error_count=0,
        candidate_probe_prompt=candidate_probe_prompt,
        eval_seed=eff_seed,
        humaneval_scoring_inputs_sha256=he_scoring_sha,
        gsm8k_scoring_inputs_sha256=gsm_scoring_sha,
        ledger_sha256=ledger_sha256,
        ledger_rows=ledger_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HumanEval-164 + GSM8K-100 general-capability retention gate.")
    parser.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    parser.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("VLLM_MODEL", "Qwen/Qwen4-35B-A3B"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    parser.add_argument(
        "--humaneval-limit",
        type=int,
        default=None,
        help=f"Independent HumanEval task count (default: {DEFAULT_HUMANEVAL_LIMIT}).",
    )
    parser.add_argument(
        "--gsm8k-limit",
        type=int,
        default=None,
        help=f"Independent GSM8K task count (default: {DEFAULT_GSM8K_LIMIT}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Legacy shorthand capping both benchmarks when --humaneval-limit/--gsm8k-limit are omitted.",
    )
    parser.add_argument("--baseline-json", type=Path, default=None, help="Base-model JSON to enforce <= max-drop-pp.")
    parser.add_argument("--max-drop-pp", type=float, default=1.0, help="Maximum allowed drop in percentage points.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    parser.add_argument("--ledger", type=Path, default=None, help="Optional VerificationLedger JSONL path.")
    parser.add_argument("--expected-model-id", default=None, help="Fail closed unless --model, /v1/models & responses match.")
    parser.add_argument("--adapter-id", default=None, help="Candidate LoRA adapter identifier bound to this gate.")
    parser.add_argument("--adapter-sha256", default=None, help="Expected SHA-256 digest of the staged adapter dir.")
    parser.add_argument("--adapter-dir", type=Path, default=None, help="Optional staged adapter dir for digest/target verification.")
    parser.add_argument("--base-model-id", default=None, help="Base model ID forbidden when evaluating a LoRA adapter.")
    parser.add_argument(
        "--base-revision",
        "--model-revision",
        dest="base_revision",
        default=None,
        help="Pinned HF base model commit SHA bound into receipt (alias: --model-revision).",
    )
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help=f"Deterministic sampling & ledger seed (default: {EVAL_SEED}).")
    parser.add_argument(
        "--expected-target-modules",
        default=None,
        help="Optional comma-separated LoRA target module names/suffixes to attest in adapter_config.json.",
    )
    parser.add_argument(
        "--candidate-probe-prompt",
        default=None,
        help="Optional deterministic probe prompt to hash candidate output and attest adapter activation.",
    )
    parser.add_argument(
        "--base-probe-response-sha256",
        default=None,
        help="Optional SHA-256 of unadapted base model response to --candidate-probe-prompt.",
    )
    parser.add_argument(
        "--require-candidate-probe-diff",
        action="store_true",
        help="Fail closed if candidate probe response matches --base-probe-response-sha256.",
    )
    parser.add_argument(
        "--sandbox-mode",
        choices=("auto", "docker", "subprocess"),
        default="auto",
        help="Isolated HumanEval execution backend (default: auto; --enforce-gate requires docker).",
    )
    parser.add_argument(
        "--sandbox-docker-image",
        default=DEFAULT_SANDBOX_DOCKER_IMAGE,
        help=f"Docker image for isolated HumanEval execution (default: {DEFAULT_SANDBOX_DOCKER_IMAGE}).",
    )
    parser.add_argument(
        "--sandbox-scratch-root",
        type=Path,
        default=None,
        help="Optional shared scratch dir inside mapped workspace for sibling Docker binds (B07).",
    )
    parser.add_argument("--host-workspace-dir", default=None, help="Host workspace path prefix for Docker binds (B07).")
    parser.add_argument("--container-workspace-dir", default=None, help="Container workspace path prefix for Docker binds (B07).")
    parser.add_argument("--dry-run", action="store_true", help="Offline CPU-only verification using canonical answers.")
    parser.add_argument("--enforce-gate", action="store_true", help="Exit 1 if retention drop exceeds max-drop-pp.")
    args = parser.parse_args()

    exp_targets = (
        [t.strip() for t in args.expected_target_modules.split(",") if t.strip()]
        if args.expected_target_modules
        else None
    )

    try:
        result = run_retention_eval(
            hf_cache=args.hf_cache,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            limit=args.limit,
            humaneval_limit=args.humaneval_limit,
            gsm8k_limit=args.gsm8k_limit,
            dry_run=args.dry_run,
            baseline_json=args.baseline_json,
            max_drop_pp=args.max_drop_pp,
            ledger_path=args.ledger,
            enforce_gate=args.enforce_gate,
            expected_model_id=args.expected_model_id,
            adapter_id=args.adapter_id,
            adapter_sha256=args.adapter_sha256,
            adapter_dir=args.adapter_dir,
            base_model_id=args.base_model_id,
            base_revision=args.base_revision,
            expected_target_modules=exp_targets,
            candidate_probe_prompt=args.candidate_probe_prompt,
            base_probe_response_sha256=args.base_probe_response_sha256,
            require_candidate_probe_diff=args.require_candidate_probe_diff,
            sandbox_mode=args.sandbox_mode,
            sandbox_docker_image=args.sandbox_docker_image,
            sandbox_scratch_root=args.sandbox_scratch_root,
            container_workspace_dir=args.container_workspace_dir,
            host_workspace_dir=args.host_workspace_dir,
            seed=args.seed,
        )
    except SandboxUnavailableError as exc:
        err_payload = {
            "status": "sandbox_unavailable",
            "infra_error": str(exc),
            "retention_gate_passed": False,
            "dry_run": bool(args.dry_run),
            "sandbox_mode": "docker",
            "sandbox_infra_error_count": 1,
            "evaluated_model_id": args.model,
            "expected_model_id": args.expected_model_id,
            "adapter_id": args.adapter_id,
            "adapter_sha256": args.adapter_sha256,
            "served_model_verified": False,
            "response_models_seen": [],
        }
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(err_payload, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(err_payload, indent=2, sort_keys=True))
        sys.exit(2)

    payload = asdict(result)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.enforce_gate and not result.retention_gate_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
