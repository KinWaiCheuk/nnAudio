"""Carry pytest results in a PR comment and render them in GitHub Actions.

Only the local test run imports pytest and torch. The reader handles untrusted
PR metadata using the standard library, without loading code from the PR.
"""

import base64
import json
import re
import zlib
from collections import Counter
from urllib.parse import quote


MAX_BYTES = 512 * 1024
OUTCOMES = ("passed", "skipped", "xfailed", "failed")
REPO = "https://github.com/KinWaiCheuk/nnAudio"


def encode(data):
    raw = json.dumps(data, separators=(",", ":")).encode()
    if len(raw) > MAX_BYTES:
        raise ValueError("GPU test details exceed the size limit.")
    # Standard base64 cannot introduce a double hyphen inside an HTML comment.
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def decode(encoded, devices, counts):
    """Bound decompression and verify the rows against the human-readable totals."""
    stream = zlib.decompressobj()
    raw = stream.decompress(base64.b64decode(encoded, validate=True), MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or not stream.eof or stream.unused_data:
        raise ValueError("Invalid compressed GPU test details")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("Missing test cases")
    if not devices or not all(0 < len(name) <= 256 for name in devices):
        raise ValueError("Invalid GPU names")
    for key in ("python", "pytest", "started"):
        if not isinstance(data.get(key), str) or len(data[key]) > 64:
            raise ValueError("Invalid run metadata")
    if type(data.get("strict")) is not bool or not valid_ms(data.get("elapsed")):
        raise ValueError("Invalid run metadata")

    seen = set()
    totals = Counter()
    for case in data["cases"]:
        if not isinstance(case, list) or len(case) != 6:
            raise ValueError("Invalid test case")
        module, name, device, outcome, ms, reason = case
        if (not all(isinstance(s, str) for s in (module, name, reason))
                or not re.fullmatch(r"(?:[\w-]+/)*[\w-]+\.py", module)
                or not name or type(device) is not int or not 0 <= device <= len(devices)
                or outcome not in OUTCOMES or not valid_ms(ms)):
            raise ValueError("Invalid test result")
        key = module, name, device
        if key in seen:
            raise ValueError("Duplicate test result")
        seen.add(key)
        if device:
            totals[outcome] += 1
    if [totals[k] for k in OUTCOMES] != counts or not totals["passed"] + totals["failed"]:
        raise ValueError("GPU totals do not match the test cases")
    return data


def failures(data):
    return [case for case in data["cases"] if case[3] == "failed"]


def valid_ms(value):
    return type(value) is int and 0 <= value < 10**12


def code(value):
    """Render a single inert Markdown table cell, including pytest parameter IDs."""
    text = " ".join(value.split()).replace("`", "'").replace("\\", "/").replace("|", "\\|")
    return "`" + text.replace("<", "‹").replace(">", "›") + "`"


def result_cell(result):
    if result is None:
        return "—"
    outcome, ms = result
    label = {"passed": "Passed", "skipped": "Skipped", "xfailed": "**XFAIL**", "failed": "**FAILED**"}[outcome]
    return "{} · {}".format(label, "{} ms".format(ms) if ms else "&lt;1 ms")


def reason_cell(reason):
    issue = re.fullmatch(r"PR #(\d+): (.+)", reason)
    if issue:
        return "{} ([#{}]({}/pull/{}))".format(code(issue[2]), issue[1], REPO, issue[1])
    return code(reason) if reason else "—"


def render_run(report, source):
    devices, data = report["devices"], report["details"]
    lines = ["## PyTorch " + code(report["torch"]), "",
             "**" + report["totals"].replace("xfailed", "expected failures") + "**", ""]
    if data is None:
        lines += [code(", ".join(devices)), "", "This older report contains GPU totals only.", ""]
        return lines

    labels = ["CPU"] + ["cuda:{}".format(i) for i in range(len(devices))]
    # Keep the per-case columns short even for identical GPU models.
    counts = {i: Counter() for i in range(len(labels))}
    modules = {}
    exceptions = {}
    for module, name, device, outcome, ms, reason in data["cases"]:
        counts[device][outcome] += 1
        rows = modules.setdefault(module, {})
        rows.setdefault(name, {})[device] = (outcome, ms)
        if outcome != "passed":
            exceptions.setdefault((module, name, outcome, reason), []).append(device)
    indices = [i for i in counts if counts[i]]
    command = "python tests/gpu_report.py" + (" --require-cuda" if data["strict"] else "")
    lines += [
        "| Run | Details |", "| --- | --- |",
        "| Software | Python {} · pytest {} |".format(code(data["python"]), code(data["pytest"])),
        "| Started | {} |".format(code(data["started"])),
        "| Elapsed | {:.2f} s |".format(data["elapsed"] / 1000),
        "| Command in `Installation` | {} |".format(code(command)), "",
        "### Results by device", "",
        "| Device | Passed | Failed | Skipped | Expected failures | Total |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    table = [(code(labels[i]) + (" " + code(devices[i - 1]) if i else ""), counts[i]) for i in indices]
    for label, row in table + [("**Total**", sum(counts.values(), Counter()))]:
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            label, row["passed"], row["failed"], row["skipped"], row["xfailed"], sum(row.values())))
    lines.append("")
    if len(devices) == 1:
        lines += ["This run used one GPU. It did not exercise distribution across multiple GPUs.", ""]

    failed = {key: targets for key, targets in exceptions.items() if key[2] == "failed"}
    if failed:
        lines += ["### Failed tests", "", "| Case | Devices | Error |", "| --- | --- | --- |"]
        for (module, name, outcome, reason), targets in failed.items():
            del exceptions[module, name, outcome, reason]
            lines.append("| {} | {} | {} |".format(
                code(module + "::" + name), ", ".join(code(labels[i]) for i in targets), reason_cell(reason)))
        lines.append("")

    if exceptions:
        lines += ["### Expected failures and skips", "",
                  "| Case | Devices | Result | Reason |", "| --- | --- | --- | --- |"]
        for (module, name, outcome, reason), targets in exceptions.items():
            lines.append("| {} | {} | {} | {} |".format(
                code(module + "::" + name), ", ".join(code(labels[i]) for i in targets),
                "XFAIL" if outcome == "xfailed" else "Skipped", reason_cell(reason)))
        lines.append("")

    lines += ["### All test cases", "",
              "Times include setup and teardown. A dash means the case did not target that device.", ""]
    for module, rows in sorted(modules.items()):
        lines += ["<details>", "<summary>{} · {} cases</summary>".format(module, len(rows)), "",
                  "[View tests]({}/Installation/tests/{})".format(source, quote(module)), "",
                  "| Test and parameters | " + " | ".join(code(labels[i]) for i in indices) + " |",
                  "| --- |" + " --- |" * len(indices)]
        for name, values in rows.items():
            cells = [code(name)] + [result_cell(values.get(i)) for i in indices]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "</details>", ""]
    return lines


def markdown(pr, reports):
    head = pr["head"]["sha"]
    title = "# nnAudio GPU test results"
    if "number" in pr:
        title += " for PR #{}".format(pr["number"])
    lines = [title, "",
             "The contributor ran these tests on their own machine, because GitHub's runners have no GPU. "
             "Actions only checked that the report matches the library and tests in [`{}`]({}/commit/{}).".format(
                 head[:7], REPO, head), ""]
    for report in reports:
        lines.extend(render_run(report, REPO + "/blob/" + head))
    return "\n".join(lines)
