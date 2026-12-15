"""Strict public projection of a private correctness report (standard library only)."""
import json
from pathlib import Path
import re


def publish(report, sha, modules, directory):
    if not re.fullmatch("[0-9a-f]{40}", sha) or report["sha"] != sha:
        raise ValueError("Commit mismatch")
    if not modules or not all(re.fullmatch(r"group[1-9][0-9]*", m) for m in modules):
        raise ValueError("Invalid module inventory")
    expected = {(m, b) for m in ["pytest", *modules] for b in ("numpy", "cupy")}
    lines = [f"### Orin · `{sha}`", "", "| Suite | Backend | Result | Passed / selected |",
             "|---|---|---|---:|"]
    rows = []
    for item in report["rows"]:
        name, backend = item["suite"], item["backend"]
        if (name, backend) not in expected:
            raise ValueError("Unexpected or duplicate suite")
        expected.remove((name, backend))
        passed, total = item["passed"], item["total"]
        if type(passed) is not int or type(total) is not int or not 0 <= passed <= total < 10**7:
            raise ValueError("Invalid counts")
        ok = item["ok"] is True and passed == total and total > 0
        rows.append(dict(suite=name, backend=backend, passed=passed, total=total, ok=ok))
        lines.append(f"| {name} | {backend} | {'PASS' if ok else 'FAIL'} | {passed}/{total} |")
    if expected:
        raise ValueError("Missing suite")
    success = report["ok"] is True and all(row["ok"] for row in rows)
    lines.extend(["", "**PASS**" if success else "**FAIL**",
                  "", "Module tests overlap with the full pytest suite."])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    clean = dict(sha=sha, ok=success, rows=rows)
    (directory / "summary.json").write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return success
