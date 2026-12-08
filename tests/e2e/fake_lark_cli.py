"""Fake `lark-cli` used by the AIWiki E2E suite (zero network).

Invoked through a tiny shell wrapper generated per test (see ``conftest.py``)
and selected by the product via ``AIWIKI_LARK_CLI``.

Behaviour:
- Appends every invocation's argv as one JSON line to ``$AIWIKI_FAKE_LARK_LOG``.
- ``docs +create``       -> mints a new document token ``doxcnE2E<N>`` (counter in
  ``$AIWIKI_FAKE_LARK_STATE``) and returns it in the nested ``data.document`` shape.
- ``docs +update``       -> echoes the ``--doc`` token back.
- ``docs +media-insert`` -> returns a fake file token (asserts ``--file`` exists).
- anything else          -> exit code 2 with an error JSON on stderr.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _opt(argv: list[str], name: str) -> str | None:
    if name in argv:
        idx = argv.index(name)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return None


def _next_counter(state_file: Path) -> int:
    state: dict = {}
    if state_file.is_file():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except ValueError:
            state = {}
    counter = int(state.get("counter", 0)) + 1
    state["counter"] = counter
    state_file.write_text(json.dumps(state), encoding="utf-8")
    return counter


def main(argv: list[str]) -> int:
    log_path = os.environ.get("AIWIKI_FAKE_LARK_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"argv": argv}, ensure_ascii=False) + "\n")

    state_file = Path(os.environ.get("AIWIKI_FAKE_LARK_STATE") or (Path(log_path or ".").with_suffix(".state")))

    if len(argv) >= 2 and argv[0] == "docs" and argv[1] == "+create":
        n = _next_counter(state_file)
        token = f"doxcnE2E{n:04d}"
        print(
            json.dumps(
                {
                    "ok": True,
                    "data": {
                        "document": {
                            "document_id": token,
                            "url": f"https://e2e.feishu.cn/docx/{token}",
                            "title": _opt(argv, "--title"),
                        }
                    },
                }
            )
        )
        return 0

    if len(argv) >= 2 and argv[0] == "docs" and argv[1] == "+update":
        token = _opt(argv, "--doc")
        if not token:
            print(json.dumps({"ok": False, "error": "--doc required"}), file=sys.stderr)
            return 2
        print(json.dumps({"ok": True, "data": {"document_id": token}}))
        return 0

    if len(argv) >= 2 and argv[0] == "docs" and argv[1] == "+media-insert":
        file_arg = _opt(argv, "--file")
        if not file_arg or not Path(file_arg).is_file():
            print(json.dumps({"ok": False, "error": f"file not found: {file_arg}"}), file=sys.stderr)
            return 2
        print(json.dumps({"ok": True, "data": {"file_token": f"boxE2E{abs(hash(file_arg)) % 10**8:08d}"}}))
        return 0

    print(json.dumps({"ok": False, "error": f"unsupported command: {argv[:2]}"}), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
