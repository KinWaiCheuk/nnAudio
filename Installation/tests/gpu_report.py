"""Record GPU test coverage in a pull request description.

python tests/gpu_report.py --pr        Run the tests, push your branch and open the PR with the
                                       report in its description. If the PR is already open,
                                       update it. Needs GitHub's gh tool, logged in.
python tests/gpu_report.py             Run the tests and print a hidden PR comment.
                                       Failed tests are reported too, with exit code 1.
python tests/gpu_report.py --require-cuda  Require a full run with CUDA tests.
Add --comment-file PATH to save the exact hidden comment for pasting into the PR.
python tests/gpu_report.py URL BRANCH  The same for a branch on GitHub. Use this on a
                                       borrowed GPU, such as `colab run --gpu T4`.
python tests/gpu_report.py --check     Summarize the PR's GPU status in GitHub Actions.
python tests/gpu_report.py --list      Show GPU status for open nnAudio PRs.
"""
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

TESTED_CODE = ("Installation/nnAudio", "Installation/tests")
NOT_TESTED = "<!-- nnAudio: gpu-not-tested -->"
POSTED = "<!-- nnAudio: posted by gpu_report.py --pr{} -->"
REPO = "KinWaiCheuk/nnAudio"
REPORT_WAIT = 120  # seconds


def tests_folder():
    return os.path.dirname(os.path.abspath(__file__))


def git(*args, cwd=None):
    return subprocess.check_output(
        ("git",) + args, cwd=cwd or tests_folder(), universal_newlines=True, errors="replace")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def code_id(commit, cwd=None):
    """Identify the tested code. Commits that don't change it share the same id."""
    return digest(git("rev-parse", *[commit + ":" + path for path in TESTED_CODE], cwd=cwd))


def run(require_cuda=False):
    """Return the PR comment and the failed cases, which the comment includes."""
    import gpu_details
    import torch

    cuda = torch.cuda.is_available()
    if require_cuda and not cuda:
        sys.exit("A GPU report needs a CUDA-enabled PyTorch build and a visible GPU.")
    if cuda and git("status", "--porcelain", "--", *[":/" + path for path in TESTED_CODE]):
        sys.exit("Commit your changes first, so that the report matches the code you push.")
    code = code_id("HEAD") if cuda else None

    results, data = run_suite(require_cuda, cuda)
    if not cuda:
        return NOT_TESTED, []
    if code_id("HEAD") != code:
        sys.exit("The committed code changed during the test run, so there is no GPU report. Run it again.")
    totals = Counter(case[3] for case in data["cases"] if case[2])
    if not totals["passed"] and not totals["failed"]:
        sys.exit("CUDA was available but no GPU tests ran.")

    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    details = gpu_details.encode(data)
    counts = [totals[k] for k in gpu_details.OUTCOMES]
    gpu_details.decode(details, devices, counts)
    report = "{} | torch {} | {} GPU tests passed, {} skipped, {} xfailed, {} failed | code {} | details {}".format(
        ", ".join(devices), torch.__version__, *counts, code, details)
    if len(report) > 64000:
        sys.exit("GPU report is too long to fit in a PR description.")
    comment = "<!-- GPU report: {} | check {} -->".format(report, digest(report))
    return comment, gpu_details.failures(data)


def run_suite(require_cuda, cuda):
    """Collect the detailed results in the same pytest invocation as the totals."""
    import pytest

    class Results:
        def __init__(self):
            self.deselected = 0
            self.collected = 0
            self.collection_failed = False
            self.cases = {}

        def pytest_collectreport(self, report):
            self.collection_failed |= report.failed

        def pytest_deselected(self, items):
            self.deselected += len(items)

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_runtest_makereport(self, item, call):
            result = (yield).get_result()
            if not cuda:
                return
            # Store only relative test IDs and outcomes. Never copy logs, tracebacks
            # or the machine's absolute paths into a public PR.
            device = item.callspec.params["device"]
            if item.nodeid not in self.cases:
                module = os.path.relpath(str(item.fspath), tests_folder()).replace(os.sep, "/")
                name = item.nodeid.split("::", 1)[1]
                name = name.replace("[{}]".format(device), "").replace("[{}-".format(device), "[")
                index = 0 if device.type == "cpu" else device.index + 1
                self.cases[item.nodeid] = [module, name, index, None, 0, ""]
            case = self.cases[item.nodeid]
            case[4] += result.duration
            if result.failed:
                # A failed setup or teardown counts too. Keep the first error type,
                # but not its message, which can contain local paths.
                if case[3] != "failed":
                    case[3], case[5] = "failed", call.excinfo.typename if call.excinfo else ""
            elif result.skipped:
                if hasattr(result, "wasxfail"):
                    case[3], case[5] = "xfailed", str(result.wasxfail)
                else:
                    case[3] = "skipped"
                    if isinstance(result.longrepr, tuple):
                        case[5] = str(result.longrepr[2])
            elif result.when == "call":
                case[3] = result.outcome

        def pytest_sessionfinish(self, session):
            self.collected = session.testscollected

    results = Results()
    os.chdir(os.path.dirname(tests_folder()))  # the tests import nnAudio from this folder
    args = ["tests", "-ra"]
    if require_cuda:
        args.append("--require-cuda")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    start = time.monotonic()
    status = pytest.main(args, plugins=[results])
    # Exit code 1 means that tests failed. Higher codes mean that pytest didn't finish.
    if status not in (0, 1) or results.collection_failed:
        sys.exit("The test run didn't finish, so there is no GPU report. Fix the error above and rerun.")
    if results.deselected:
        sys.exit("A filtered test run cannot produce a full GPU report.")
    if not cuda:
        if status:
            sys.exit("Tests failed on the CPU. There is no GPU report because CUDA isn't available.")
        return results, None
    cases = list(results.cases.values())
    if len(cases) != results.collected or not all(case[3] for case in cases):
        sys.exit("The run stopped before every test finished, so there is no GPU report.")
    if status and not any(case[3] == "failed" for case in cases):
        sys.exit("Pytest reported an error outside the tests, so there is no GPU report.")
    for case in cases:
        case[4] = round(case[4] * 1000)
    return results, {
        "python": platform.python_version(), "pytest": pytest.__version__,
        "strict": require_cuda, "started": started,
        "elapsed": round((time.monotonic() - start) * 1000), "cases": cases,
    }


def run_branch(url, branch):
    # `colab run` pastes this file into a notebook, so __file__ doesn't exist here.
    subprocess.check_call(["git", "clone", "-q", "--depth=1", "--branch", branch, url, "nnAudio"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "librosa", "pytest"])
    tests = subprocess.Popen(
        [sys.executable, "-u", "nnAudio/Installation/tests/gpu_report.py"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
    )
    for line in tests.stdout:
        print(line, end="", flush=True)
    sys.exit(tests.wait())


REPORT = re.compile(
    r"(?P<report>(?P<devices>[^|]+) \| torch (?P<torch>(?P<version>\d+\.\d+)[\w.+-]*)"
    r" \| (?P<totals>(?P<passed>\d+) GPU tests passed"
    r"(?:, (?P<skipped>\d+) skipped, (?P<xfail>\d+) xfailed(?:, (?P<failed>\d+) failed)?)?)"
    r" \| code (?P<code>[0-9a-f]{12})(?: \| details (?P<details>[A-Za-z0-9+/=]+))?)"
    r" \| check (?P<check>[0-9a-f]{12})"
)


def inspect_reports(pr, cwd=None):
    import gpu_details

    head = pr["head"]["sha"]
    base = pr["base"]["sha"]
    code = code_id(head, cwd)
    merge_base = git("merge-base", base, head, cwd=cwd).strip()
    if code == code_id(merge_base, cwd):
        return "Not applicable", []

    body = " ".join((pr["body"] or "").split())
    reports = body.split("GPU report: ")[1:]
    if not reports:
        return ("GPU not tested" if NOT_TESTED in body else "No GPU report"), []
    status = "Invalid GPU report"
    versions = set()
    failed = []
    current = []
    for text in reports:
        match = REPORT.fullmatch(text.partition("-->")[0].strip())
        if not match or digest(match["report"]) != match["check"]:
            continue
        if match["code"] != code:
            status = "Outdated GPU report"
            continue
        devices = match["devices"].split(", ")
        details = None
        if match["details"]:
            try:
                counts = [int(match[k] or 0) for k in ("passed", "skipped", "xfail", "failed")]
                details = gpu_details.decode(match["details"], devices, counts)
            except (ValueError, zlib.error, RecursionError):
                continue
        elif int(match["passed"]) == 0 or match["failed"]:
            continue  # Only older reports, which required a passing run, lack details.
        current.append(dict(devices=devices, torch=match["torch"], totals=match["totals"], details=details))
        version = match["version"]
        cases = gpu_details.failures(details) if details else []
        if cases:
            counts = Counter(case[2] for case in cases)
            failed.append("torch {}: {}".format(version, ", ".join(
                "{} on {}".format(counts[i], "cuda:{}".format(i - 1) if i else "cpu") for i in sorted(counts))))
            continue
        if match["xfail"] not in (None, "0"):
            version += " ({} xfailed)".format(match["xfail"])
        versions.add(version)
    if failed:
        # A pass on one PyTorch version must not hide a failure on another.
        status = "Tests failed on " + "; ".join(failed)
    elif versions:
        status = "GPU on torch " + ", ".join(sorted(versions))
    return status, current


def github(path, method="GET", **payload):
    """Call GitHub's API for this repository with the gh tool's login."""
    command = ["gh", "api", "--hostname", "github.com", "--method", method, "repos/{}/{}".format(REPO, path)]
    if payload:
        command += ["--input", "-"]
    result = subprocess.run(command, input=json.dumps(payload) if payload else None,
                            stdout=subprocess.PIPE, encoding="utf-8", check=True)
    return json.loads(result.stdout)


def add_report(body, comment):
    """Add a report to a PR description. Drop reports for other code and from the same setup."""
    new = REPORT.fullmatch(comment[len("<!-- GPU report: "):-len(" -->")])

    def keep(old):
        match = REPORT.fullmatch(" ".join(old.group(1).split()))
        current = match and match["code"] == new["code"]
        same_setup = match and (match["torch"], match["devices"]) == (new["torch"], new["devices"])
        return old.group() if current and not same_setup else ""

    body = re.sub(r"<!--\s*GPU report:(.*?)-->", keep, body.replace("\r\n", "\n"), flags=re.S)
    body = re.sub(re.escape(POSTED).replace(r"\{\}", "[^>]*"), "", body.replace(NOT_TESTED, ""))
    # A hint for reviewers, not proof. Other agents may not set these variables.
    agent = " in an AI agent's shell" if os.environ.get("CLAUDECODE") or os.environ.get("AI_AGENT") else ""
    return "\n\n".join([body.strip(), POSTED.format(agent), comment]).strip() + "\n"


def describe_commits(commits):
    """Draft a PR title and description from [subject, body] pairs, oldest first."""
    title, text = commits[0]
    if len(commits) > 1:
        text = "\n".join("- " + subject for subject, _ in commits)
    return title, "## What does this change?\n\n" + text


class PullRequest:
    """The PR for the current branch. Checks everything it can before the long test run."""

    def __init__(self, title=None):
        try:
            if subprocess.call(["gh", "auth", "status", "--hostname", "github.com"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
                sys.exit("Log in to GitHub first: gh auth login")
        except FileNotFoundError:
            sys.exit("--pr needs GitHub's gh tool. Install it from https://cli.github.com, then run: gh auth login")
        self.branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
        if self.branch in ("HEAD", "master"):
            sys.exit("Create a branch for your PR first: git checkout -b my-change")
        try:
            self.remote = git("config", "remote.pushDefault").strip()
        except subprocess.CalledProcessError:
            self.remote = "origin"
        try:
            url = git("remote", "get-url", "--push", self.remote).strip()
            owner = re.search(r"([^:/]+)/[^/]+/?$", url).group(1)
            git("fetch", "--quiet", "https://github.com/{}.git".format(REPO), "refs/heads/master")
            log = git("log", "--reverse", "--no-merges", "--format=%s%x1f%b%x1e", "FETCH_HEAD..HEAD")
            self.push("--dry-run")
            self.head = "{}:{}".format(owner, self.branch)
            self.number = self.find()
        except subprocess.CalledProcessError:
            sys.exit("\nStopped before the tests, because git or GitHub reported the error above. "
                     "You need push access to '{}', such as your own fork.".format(self.remote))
        commits = [[part.strip() for part in entry.split("\x1f")] for entry in log.split("\x1e")[:-1]]
        if not commits:
            sys.exit("This branch has no commits that aren't in master. Commit your changes first.")
        self.title, self.body = describe_commits(commits)
        self.title = title or self.title
        print("After the tests, this will push '{}' to '{}' and {}.\n".format(
            self.branch, self.remote, "update PR #{}".format(self.number) if self.number
            else "open a PR titled '{}'".format(self.title)), flush=True)

    def push(self, *options):
        git("push", "--quiet", *options, self.remote, "HEAD:refs/heads/" + self.branch)

    def find(self):
        prs = github("pulls?state=open&base=master&head=" + quote(self.head))
        return prs[0]["number"] if prs else None

    def deliver(self, comment):
        """Push the branch and put the report in the PR. Returns the PR's address."""
        self.number = self.find()
        if self.number:
            # Update the description first, so that the check for the new commit already sees it.
            body = github("pulls/{}".format(self.number))["body"] or ""
            pr = github("pulls/{}".format(self.number), "PATCH", body=add_report(body, comment))
            self.push()
        else:
            self.push()
            pr = github("pulls", "POST", title=self.title, head=self.head, base="master",
                        body=add_report(self.body, comment))
        return pr["html_url"]


def report_status(pr, cwd=None):
    return inspect_reports(pr, cwd)[0]


REASONS = {
    "GPU not tested": "This PR changes the library or its tests, but they haven't been run on a GPU.",
    "No GPU report": "This PR changes the library or its tests, but has no GPU report.",
    "Invalid GPU report": "The GPU report in the PR description is incomplete or was edited.",
    "Outdated GPU report": "The library or its tests changed after the GPU report was generated.",
}


def how_to_fix(status, commit):
    """Explain a failed check. Returns a one-line summary and the steps to fix it."""
    command = "python tests/gpu_report.py --pr"
    summary = "{} On a machine with a CUDA GPU, run `{}` from `Installation`.".format(REASONS[status], command)
    steps = """{}

To fix it, check out the PR branch at commit {} on a machine with a CUDA GPU and run:

    cd Installation
    {}

This runs the tests, updates the PR description and pushes any new commits, which starts a new
check. It needs GitHub's gh tool, logged in with gh auth login.

Without gh, leave out --pr and paste the comment that the script prints into the PR description,
which also starts a new check. Coding agents should follow AGENTS.md.""".format(REASONS[status], commit[:7], command)
    return summary, steps


def explain_failures(cases):
    """List failed cases. The names come from the PR, so code() keeps each on one line."""
    import gpu_details

    names = list(dict.fromkeys(gpu_details.code(case[0] + "::" + case[1]) for case in cases))
    if len(names) > 20:
        names[20:] = ["and {} more in the full report".format(len(names) - 20)]
    summary = "Fix these tests, then update the GPU report: " + ", ".join(names)
    return summary.replace("%", "%25"), "Failed tests:\n" + "\n".join("  " + name for name in names)


def wait_for_report(pr):
    """Inspect the PR's reports. Give a new report or commit time to arrive before failing.

    The event only has the description from the moment of the push or edit that started this check.
    """
    result = inspect_reports(pr)
    deadline = time.monotonic() + REPORT_WAIT
    while result[0] in REASONS:
        try:
            latest = github("pulls/{}".format(pr["number"]))
        except (OSError, ValueError, subprocess.CalledProcessError):
            latest = pr  # Try again until the deadline.
        if latest["head"]["sha"] != pr["head"]["sha"]:
            return "Replaced by a newer commit, which has its own check", []
        pr["body"] = latest["body"]
        result = inspect_reports(pr)
        if time.monotonic() >= deadline:
            break
        if result[0] in REASONS:
            print("{}. Waiting for an updated PR description.".format(result[0]), flush=True)
            time.sleep(10)
    return result


def check():
    import gpu_details

    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as event:
        pr = json.load(event)["pull_request"]
    status, reports = wait_for_report(pr)
    missing = status in REASONS
    failures = [case for report in reports if report["details"]
                for case in gpu_details.failures(report["details"])]
    print(status)
    markdown = gpu_details.markdown(pr, reports) if reports else status
    if failures:
        summary, names = explain_failures(failures)
        print(names)
        print("::error title=GPU report has failed tests::{}".format(summary))
    if missing:
        summary, steps = how_to_fix(status, pr["head"]["sha"])
        print(steps)
        print("::error title={}::{}".format(status, summary))
        markdown = "## {}\n\n{}".format(status, steps)
    if reports and "GPU_REPORT_FILE" in os.environ:
        Path(os.environ["GPU_REPORT_FILE"]).write_text(markdown, encoding="utf-8")
    if "GITHUB_STEP_SUMMARY" in os.environ:
        if len(markdown.encode()) > 1024 * 1024 - 1:
            markdown = status + "\n\nDownload the full Markdown report from the run's artifacts."
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print(markdown, file=summary)
    if missing or failures:
        sys.exit(1)


def list_prs():
    from itertools import count
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen

    url = "https://api.github.com/repos/{}/pulls?base=master&per_page=100&page={}"
    # Inspect only Git metadata. Never check out PR code or modify the local clone.
    with TemporaryDirectory() as tmp:
        git("init", "--bare", "--quiet", cwd=tmp)
        for page in count(1):
            with urlopen(url.format(REPO, page), timeout=30) as response:
                prs = json.load(response)
            if not prs:
                return
            git(
                "fetch", "--quiet", "--no-tags", "--filter=blob:none",
                "https://github.com/{}.git".format(REPO), "refs/heads/master",
                *["refs/pull/{}/head".format(pr["number"]) for pr in prs], cwd=tmp
            )
            for pr in prs:
                print("#{:<5} {:<21} {}".format(pr["number"], report_status(pr, tmp), pr["title"]))
            if len(prs) < 100:
                return


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--list"]:
        list_prs()
    elif len(sys.argv) == 3 and not sys.argv[1].startswith("-"):
        run_branch(*sys.argv[1:])
    else:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--pr", action="store_true", help="Push the branch and open or update its PR")
        parser.add_argument("--title", help="Title for a new PR (default: the first commit's)")
        parser.add_argument("--require-cuda", action="store_true")
        parser.add_argument("--comment-file", type=Path, help="Save the PR comment to this file")
        options = parser.parse_args()
        output = options.comment_file.absolute() if options.comment_file else None
        pull_request = PullRequest(options.title) if options.pr else None
        comment, failures = run(options.require_cuda or options.pr)
        if output:
            output.write_text(comment + "\n", encoding="utf-8")
        if pull_request:
            if failures:
                question = "\n{} test cases failed. Push and show them in the PR anyway? [y/N] ".format(len(failures))
                if not sys.stdin.isatty() or input(question).strip().lower() not in ("y", "yes"):
                    sys.exit("\nTests failed, so nothing was pushed. Fix them, commit and run this again.")
            try:
                print("\nThe GPU report is in the PR: " + pull_request.deliver(comment))
            except subprocess.CalledProcessError:
                print(comment)
                sys.exit("\nThe tests finished, but git or GitHub reported an error. Push your branch, open "
                         "the PR if needed and paste the line above into its description.")
            sys.exit(1 if failures else 0)
        print(comment)
        if failures:
            print("\n{} test cases failed. The report {} includes them. Paste it into the PR description "
                  "so that reviewers can see the failures.".format(
                      len(failures), "in {}".format(output) if output else "above"))
            sys.exit(1)
