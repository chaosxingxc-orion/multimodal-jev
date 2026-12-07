"""Publish only an audited TEST report after a registered evaluation exits."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from multimodal_jev.baseline import file_hash
from tools.reports.continue_recovered_research import wait_exact
from tools.reports.export_test_predictions import export, read


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def publish(cfg):
    terminal = Path(cfg["evaluation_terminal"])
    if not terminal.exists():
        print("Waiting for the registered evaluation process", flush=True)
        try:
            wait_exact(cfg["predecessor"])
        except ProcessLookupError:
            if not terminal.exists():
                raise
    receipt = read(terminal)
    evaluation, training = Path(cfg["evaluation"]), Path(cfg["training"])
    if receipt["exit_code"] != 0 or receipt["epoch_evaluations_sha256"] != file_hash(evaluation/"epoch-evaluations.json"):
        raise ValueError("No matching successful evaluation receipt")
    if file_hash(training/"contract-select.json") != cfg["design_sha256"]:
        raise ValueError("Unexpected training design")

    # Stage and push from a clean checkout; the developer's index is never touched.
    repo = Path(cfg["workspace"]).resolve()
    rel = Path(cfg["report_path"])
    if rel.parent != Path("experiments/results/218-test-reports") or not re.fullmatch(r"[a-z0-9][a-z0-9-]+", rel.name):
        raise ValueError("Unexpected report destination")
    dest = repo/rel
    with TemporaryDirectory(dir=dest.parent) as staging:
        report = Path(staging)/"report"
        report.mkdir()
        export(evaluation, training, Path(cfg["data"]), report)
        if dest.exists():
            identity = lambda d: {p.name: file_hash(p) for p in d.iterdir()}
            if identity(report) != identity(dest):
                raise ValueError("Existing report has different contents")
        else:
            report.rename(dest)
    with TemporaryDirectory() as tmp:
        clean = Path(tmp)/"checkout"
        git(tmp, "clone", "--depth=1", "--single-branch", "--branch", "main", cfg["origin"], str(clean))
        if (clean/rel).exists():
            identity = lambda d: {p.name: file_hash(p) for p in d.iterdir()}
            if identity(clean/rel) != identity(dest):
                raise ValueError("Refusing to replace a different published report")
        else:
            shutil.copytree(dest, clean/rel)
            git(clean, "add", "--", str(rel))
            git(clean, "diff", "--cached", "--check")
            git(clean, "-c", "user.name="+cfg["git_name"], "-c", "user.email="+cfg["git_email"],
                "commit", "-m", "Publish audited TEST predictions for "+rel.name)
            git(clean, "fetch", "--depth=1", "origin", "main")
            if git(clean, "rev-parse", "HEAD^") != git(clean, "rev-parse", "origin/main"):
                raise ValueError("Remote main advanced during publication")
            git(clean, "push", "origin", "HEAD:refs/heads/main")
        commit = git(clean, "rev-parse", "HEAD")
        if git(clean, "ls-remote", "origin", "refs/heads/main").split()[0] != commit:
            raise ValueError("Remote main did not confirm publication")
        return {"exit_code": 0, "commit": commit, "manifest_sha256": file_hash(dest/"manifest.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    cfg = read(parser.parse_args().config)
    result = Path(cfg["publication_terminal"])
    with result.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if result.exists():
            raise SystemExit(read(result)["exit_code"])
        try:
            status = publish(cfg)
        except Exception as error:
            status = {"exit_code": 1, "error": str(error)}
            raise
        finally:
            stage = result.with_suffix(".tmp")
            stage.write_text(json.dumps(status, indent=2)+"\n")
            stage.replace(result)


if __name__ == "__main__":
    main()
