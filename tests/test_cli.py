import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "job_application_agent.cli", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_smoke_mock():
    result = _run_cli("--posting", "examples/sample-posting.txt", "--llm", "mock")
    assert result.returncode == 0, result.stderr
    assert "Application note:" in result.stdout
    assert "Gaps / honest flags:" in result.stdout
    assert "test double" in result.stdout


def test_cli_writes_out_json(tmp_path):
    out = tmp_path / "out.json"
    result = _run_cli(
        "--posting", "examples/sample-posting.txt", "--llm", "mock", "--out", str(out)
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["grounding_verdict"] == "pass"
    assert data["draft_word_count"] >= 150


def test_cli_fetch_failure_exits_nonzero():
    result = _run_cli("--url", "http://127.0.0.1:1/jobs", "--llm", "mock")
    assert result.returncode != 0
    assert "could not fetch" in result.stderr.lower()


def test_cli_missing_input_exits_nonzero():
    result = _run_cli("--llm", "mock")
    assert result.returncode != 0
