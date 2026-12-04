# SPDX-License-Identifier: GPL-3.0-or-later
"""Create bounded operational diagnostics, not a scientific certificate."""
import json
from pathlib import Path
import re
import sys

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
CASE = re.compile(r"^(tests/\S+::.+?)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)(?:\s|$)")
BATCH = re.compile(r"^(.+?)\s+(PASS|FAIL)\s+(\d+)/(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(.+)$")
LIMIT = 2 * 1024**2

def collect(attempt):
    # Only publish recognized pytest output. Arbitrary stdout, environment
    # dumps, exception text and captured streams remain on the local host.
    cases, batches, lines = [], [], []
    log = attempt / "test.log"
    if log.is_file():
        with log.open(errors="replace") as stream:
            for raw in stream:
                line = ANSI.sub("", raw).strip()
                case = CASE.match(line)
                if case:
                    node, status = case.groups()
                    # Only source-relative identifiers; parameter values can
                    # include arbitrary data, so do not export them.
                    node = node.split("[", 1)[0]
                    if re.fullmatch(r"tests/[A-Za-z0-9_./:-]+", node):
                        cases.append({"test": node, "status": status})
                        lines.append(f"{node} {status}")
                batch = BATCH.fullmatch(line)
                if batch:
                    name, status, passed, total, failed, errors, skipped, warnings, duration = batch.groups()
                    if re.fullmatch(r"(?:UNIT|INTEGRATION|STABILITY|NUMERIC(?:AL)? STABILITY|TOTAL)(?: \((?:BASIC|SMOKE|DEEP)\))?", name) and re.fullmatch(r"[0-9.hms ]+", duration):
                        batches.append(dict(suite=name, status=status, passed=int(passed),
                            total=int(total), failed=int(failed), errors=int(errors),
                            skipped=int(skipped), warnings=int(warnings), duration=duration))
                        lines.append(line)
    def read(name):
        p = attempt / name
        return p.read_text().strip() if p.is_file() else None
    source, image, code = read("source-sha.txt"), read("image-id.txt"), read("exit-code.txt")
    if not source or not re.fullmatch(r"[a-f0-9]{40}", source):
        raise ValueError("Invalid source revision")
    if image is not None and not re.fullmatch(r"(?:sha256:)?[a-f0-9]{64}", image):
        raise ValueError("Invalid image")
    if code is None or not code.isdecimal() or not 0 <= int(code) <= 255:
        raise ValueError("Invalid exit code")
    result = dict(schema=1, kind="operational-test-result", source=source,
                  image=image, exit_code=int(code), batches=batches, cases=cases,
                  raw_log_published=False, certification=False)
    report = ["# Local test execution", "", f"- Source: {source}",
              f"- Image: {image or 'unavailable'}", f"- Exit code: {code}",
              "- This report is operational, not a certification.",
              "- Raw logs remain local; parameter values are omitted.", "",
              "## Suite summaries", ""]
    for b in batches:
        report.append(f"- {b['suite']}: {b['status']}, {b['passed']}/{b['total']} passed; "
                      f"{b['failed']} failed, {b['errors']} errors, {b['skipped']} skipped, "
                      f"{b['warnings']} warnings; {b['duration']}")
    if not batches:
        report.append("No recognized suite summary (possibly a setup or build failure).")
    report.extend(["", "## Individual non-passing tests", ""])
    report.extend(f"- {c['status']}: {c['test']}" for c in cases if c["status"] != "PASSED")
    report.extend(["", "See results.json and execution.log for recognized individual outcomes.", ""])
    outputs = {"results.json": json.dumps(result, indent=2) + "\n",
               "report.md": "\n".join(report),
               "execution.log": "\n".join(lines) + "\n"}
    for name, data in outputs.items():
        if len(data.encode()) > LIMIT:
            raise ValueError(f"Diagnostic budget exceeded: {name}")
    return outputs

if __name__ == "__main__":
    attempt = Path(sys.argv[1])
    for name, data in collect(attempt).items():
        (attempt / name).write_text(data, encoding="utf-8")
