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
    cases, batches, lines, diagnostics, tasks = [], [], [], [], []
    certifications = []
    release_checks, release_artifacts = [], []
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
                # Extract source locations and exception classes, never the
                # exception message, locals, captured output or absolute paths.
                location = re.fullmatch(r"(?:/workspace/)?((?:tests|moeabench|scripts)/[A-Za-z0-9_./-]+\.py):(\d+):\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure))", line)
                if location:
                    path, number, kind = location.groups()
                    diagnostics.append(dict(path=path, line=int(number), exception=kind))
                    lines.append(f"{path}:{number}: {kind}")
                exception = re.fullmatch(r"E\s+([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Failure))(?::.*)?", line)
                if exception:
                    kind = exception.group(1)
                    diagnostics.append(dict(exception=kind))
                    lines.append(f"Exception: {kind}")
                task = re.fullmatch(r"((?:(?:(?:diversification|selection|qualification)-)?DTLZ[56]-M(?:5|6|10|20|40)|pilot-[0-3])): (?:exit=(-?\d+), elapsed=([0-9.]+)s|(verified checkpoint reused))", line)
                if task:
                    name, status, seconds, reused = task.groups()
                    tasks.append(dict(task=name, exit_code=int(status) if status is not None else 0,
                                      seconds=float(seconds) if seconds is not None else None,
                                      checkpoint_reused=bool(reused)))
                    lines.append(line)
                certification = re.fullmatch(r"CERTIFICATION (dtlz2-nsga2|dtlz2-nsga3|dtlz2-moead|dtlz7-nsga2|dtlz7-nsga3|dpf1-nsga3) (CERTIFIED|NOT_CERTIFIED) ([A-Z_]+)", line)
                if certification:
                    name, verdict, reason = certification.groups()
                    certifications.append(dict(case=name, verdict=verdict, reason=reason))
                    lines.append(line)
                release = re.fullmatch(r"RELEASE_CHECK (twine|wheel-contents|sdist-contents|isolated-wheel) PASS", line)
                if release:
                    release_checks.append(release.group(1))
                    lines.append(line)
                artifact = re.fullmatch(r"RELEASE_ARTIFACT (moeabench-1\.0\.0(?:-py3-none-any\.whl|\.tar\.gz)) ([a-f0-9]{64})", line)
                if artifact:
                    release_artifacts.append(dict(name=artifact.group(1), sha256=artifact.group(2)))
                    lines.append(line)
                if line == "DISTRIBUTION QUALIFICATION: PASS":
                    lines.append(line)
                batch = BATCH.fullmatch(line)
                if batch:
                    name, status, passed, total, failed, errors, skipped, warnings, duration = batch.groups()
                    if re.fullmatch(r"(?:UNIT|SCIENTIFIC|INTEGRATION|STABILITY|NUMERIC(?:AL)? STABILITY|TOTAL)(?: \((?:BASIC|SMOKE|DEEP)\))?", name) and re.fullmatch(r"[0-9.hms ]+", duration):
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
                  diagnostics=diagnostics, tasks=tasks, performance_cases=certifications,
                  raw_log_published=False, certification=False)
    if release_checks or release_artifacts:
        result["distribution"] = dict(checks=release_checks, artifacts=release_artifacts,
            status="PASS" if code == "0" and set(release_checks) == {"twine", "wheel-contents", "sdist-contents", "isolated-wheel"} and {a["name"] for a in release_artifacts} == {"moeabench-1.0.0-py3-none-any.whl", "moeabench-1.0.0.tar.gz"} and len(release_artifacts) == 2 else "INCOMPLETE")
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
        report.append("No pytest suite summary; see performance or scheduled task results below." if certifications or tasks else "No recognized suite summary (possibly a setup or build failure).")
    if "distribution" in result:
        report.extend(["", "## Distribution qualification", "", f"- Status: {result['distribution']['status']}"])
        report.extend(f"- {name}: PASS" for name in release_checks)
        report.extend(f"- {a['name']}: SHA-256 {a['sha256']}" for a in release_artifacts)
    if certifications:
        report.extend(["", "## Performance certification cases", ""])
        report.extend(f"- {c['case']}: {c['verdict']} ({c['reason']})" for c in certifications)
    report.extend(["", "## Individual non-passing tests", ""])
    report.extend(f"- {c['status']}: {c['test']}" for c in cases if c["status"] != "PASSED")
    report.extend(["", "## Diagnostic locations and exception classes", ""])
    for d in diagnostics:
        report.append("- " + (f"{d['path']}:{d['line']}: " if "path" in d else "") + d["exception"])
    report.extend(["", "## Scheduled tasks", ""])
    for t in tasks:
        report.append(f"- {t['task']}: exit={t['exit_code']}, seconds={t['seconds']}, reused={t['checkpoint_reused']}")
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
