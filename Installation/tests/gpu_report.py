"""Record GPU test coverage in a pull request description.

python tests/gpu_report.py             Run the tests and print a hidden PR comment.
python tests/gpu_report.py --require-cuda  Require a full run with CUDA tests.
python tests/gpu_report.py URL BRANCH  The same for a branch on GitHub. Use this on a
                                       borrowed GPU, such as `colab run --gpu T4`.
python tests/gpu_report.py --check     Summarize the PR's GPU status in GitHub Actions.
python tests/gpu_report.py --list      Show GPU status for open nnAudio PRs.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

TESTED_CODE = ("Installation/nnAudio", "Installation/tests")
NOT_TESTED = "<!-- nnAudio: gpu-not-tested -->"


def tests_folder():
    return os.path.dirname(os.path.abspath(__file__))


def git(*args, cwd=None):
    return subprocess.check_output(("git",) + args, cwd=cwd or tests_folder(), universal_newlines=True)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def code_id(commit, cwd=None):
    """Identify the tested code. Commits that don't change it share the same id."""
    return digest(git("rev-parse", *[commit + ":" + path for path in TESTED_CODE], cwd=cwd))


def run(require_cuda=False):
    import pytest
    import torch

    cuda = torch.cuda.is_available()
    if require_cuda and not cuda:
        sys.exit("--require-cuda needs a CUDA-enabled PyTorch build and a visible GPU.")
    if cuda and git("status", "--porcelain", "--", *[":/" + path for path in TESTED_CODE]):
        sys.exit("Commit your changes first, so that the report matches the code you push.")

    class Results:
        deselected = 0

        def pytest_deselected(self, items):
            self.deselected += len(items)

        def pytest_sessionfinish(self, session):
            self.cuda = session.config.nnaudio_cuda

    results = Results()
    os.chdir(os.path.dirname(tests_folder()))  # the tests import nnAudio from this folder
    args = ["tests", "-ra"]
    if require_cuda:
        args.append("--require-cuda")
    if pytest.main(args, plugins=[results]) != 0:
        sys.exit("Not every test passed, so there is no GPU report.")
    if results.deselected:
        sys.exit("A filtered test run cannot produce a full GPU report.")
    if not cuda:
        print(NOT_TESTED)
        return
    if not results.cuda["passed"]:
        sys.exit("CUDA was available but no GPU tests passed.")

    devices = ", ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    report = "{} | torch {} | {} GPU tests passed, {} skipped, {} xfailed | code {}".format(
        devices, torch.__version__, results.cuda["passed"], results.cuda["skipped"],
        results.cuda["xfailed"], code_id("HEAD")
    )
    print("<!-- GPU report: {} | check {} -->".format(report, digest(report)))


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


def report_status(pr, cwd=None):
    head = pr["head"]["sha"]
    base = pr["base"]["sha"]
    code = code_id(head, cwd)
    merge_base = git("merge-base", base, head, cwd=cwd).strip()
    if code == code_id(merge_base, cwd):
        return "Not applicable"

    body = " ".join((pr["body"] or "").split())
    reports = body.split("GPU report: ")[1:]
    if not reports:
        return "GPU not tested" if NOT_TESTED in body else "No GPU report"
    status = "Invalid GPU report"
    versions = set()
    for text in reports:
        match = re.match(
            r"(?P<report>[^|]+ \| torch (?P<version>\d+\.\d+)\S* \| [1-9]\d* GPU tests passed"
            r"(?:, \d+ skipped, (?P<xfail>\d+) xfailed)? \| code (?P<code>[0-9a-f]{12}))"
            r" \| check (?P<check>[0-9a-f]{12})\b", text
        )
        if match and digest(match["report"]) == match["check"]:
            if match["code"] == code:
                version = match["version"]
                if match["xfail"] not in (None, "0"):
                    version += " ({} xfailed)".format(match["xfail"])
                versions.add(version)
            status = "Outdated GPU report"
    if versions:
        return "GPU on torch " + ", ".join(sorted(versions))
    return status


def check():
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as event:
        pr = json.load(event)["pull_request"]
    status = report_status(pr)
    print(status)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print(status, file=summary)
    if status != "Not applicable" and not status.startswith("GPU on torch "):
        sys.exit(1)


def list_prs():
    from itertools import count
    from tempfile import TemporaryDirectory
    from urllib.request import urlopen

    repo = "KinWaiCheuk/nnAudio"
    url = "https://api.github.com/repos/{}/pulls?base=master&per_page=100&page={}"
    # Inspect only Git metadata. Never check out PR code or modify the local clone.
    with TemporaryDirectory() as tmp:
        git("init", "--bare", "--quiet", cwd=tmp)
        for page in count(1):
            with urlopen(url.format(repo, page), timeout=30) as response:
                prs = json.load(response)
            if not prs:
                return
            git(
                "fetch", "--quiet", "--no-tags", "--filter=blob:none",
                "https://github.com/{}.git".format(repo), "refs/heads/master",
                *["refs/pull/{}/head".format(pr["number"]) for pr in prs], cwd=tmp
            )
            for pr in prs:
                print("#{:<5} {:<21} {}".format(pr["number"], report_status(pr, tmp), pr["title"]))
            if len(prs) < 100:
                return


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif sys.argv[1:] == ["--require-cuda"]:
        run(require_cuda=True)
    elif sys.argv[1:] == ["--list"]:
        list_prs()
    elif len(sys.argv) == 3:
        run_branch(*sys.argv[1:])
    else:
        run()
