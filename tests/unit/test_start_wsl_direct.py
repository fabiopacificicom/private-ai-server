import os
import json
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("caller_context", "env_context", "saved_context", "expected"),
    [("32768", "16384", "4096", "32768"), (None, "8192", "4096", "4096"),
     (None, "8192", None, "8192"), (None, None, None, "16384")],
)
@pytest.mark.skipif(os.name == "nt", reason="WSL shell test requires a Linux environment")
def test_context_precedence(tmp_path, caller_context, env_context, saved_context, expected):
    source = Path(__file__).resolve().parents[2] / "scripts" / "start-wsl-direct.sh"
    launcher = source.read_text().replace("cd /mnt/d/ai-server-py", 'cd "$TEST_LAUNCH_DIR"', 1)
    script = tmp_path / "start.sh"
    script.write_text(launcher)
    (tmp_path / ".env").write_text(f"GGUF_N_CTX={env_context}\n" if env_context else "")
    (tmp_path / "src").mkdir()
    shutil.copy(source.parents[1] / "src" / "settings.py", tmp_path / "src" / "settings.py")
    if saved_context is not None:
        (tmp_path / "server-settings.json").write_text(json.dumps({"GGUF_N_CTX": saved_context}))
    python = tmp_path / ".venv-wsl" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\nprintf "%s" "$GGUF_N_CTX"\n')
    python.chmod(0o755)
    env = os.environ.copy()
    env.pop("GGUF_N_CTX", None)
    env["TEST_LAUNCH_DIR"] = str(tmp_path)
    if caller_context is not None:
        env["GGUF_N_CTX"] = caller_context
    result = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True, check=True)
    assert result.stdout == expected
