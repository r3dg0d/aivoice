"""Entry point of a background job (``python -m aivoice.jobrun <job dir>``).

Runs the job's command in this process with stdout going to ``result.json``
and stderr (progress events) to ``events.jsonl``, then records the exit code.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def run(job_dir: Path) -> int:
    from aivoice.cli import main
    from aivoice.storage import read_json

    job = read_json(job_dir / "job.json")
    argv = [str(a) for a in job["argv"]]
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC
    out = os.open(job_dir / "result.json", flags, 0o600)
    err = os.open(job_dir / "events.jsonl", flags, 0o600)
    os.dup2(out, 1)
    os.dup2(err, 2)
    sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False)
    sys.stderr = os.fdopen(2, "w", buffering=1, closefd=False)
    code = 1
    try:
        code = main(["--json", *argv, "--progress"])
    except KeyboardInterrupt:
        code = 130
    except BaseException as exc:  # noqa: BLE001 - recorded for the job's owner
        print(json.dumps({"event": "crash", "error": type(exc).__name__}), file=sys.stderr)
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        tmp = job_dir / ".exit.tmp"
        tmp.write_text(str(code))
        os.replace(tmp, job_dir / "exit")
    return code


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(2)
    sys.exit(run(Path(sys.argv[1])))
