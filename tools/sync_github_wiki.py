"""Mirror current wiki pages from origin/main into the GitHub Wiki over SSH."""

import argparse
import posixpath
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urlsplit


GENERATED = "<!-- Generated from main:wiki/ by tools/sync_github_wiki.py. -->\n"
LINK_OR_CODE = re.compile(r"(`+)[^\n]*?\1|\]\(([^\s()]+)\)")
INDEX_PAGES = {"wiki/README.md": "Home", "wiki/reports/README.md": "Reports"}


def git(*args, cwd, capture=True):
    return subprocess.run(["git", *args], cwd=cwd, check=True, text=True,
                          capture_output=capture).stdout


def render(markdown, source, pages, files, site, missing):
    def replace(match):
        if match[2] is None:
            return match[0]
        url = urlsplit(match[2])
        if not url.path or url.scheme or url.netloc or url.path.startswith("/"):
            return match[0]
        target = posixpath.normpath(posixpath.join(posixpath.dirname(source), unquote(url.path)))
        if target in pages:
            dest = f"{site}/wiki/{quote(pages[target])}"
        elif target in files:
            dest = f"{site}/blob/main/{quote(target)}"
        elif any(path.startswith(target + "/") for path in files):
            dest = f"{site}/tree/main/{quote(target)}"
        else:
            missing.add(target)
            return "](#unpublished-source-links)"
        query = f"?{url.query}" if url.query else ""
        fragment = f"#{quote(url.fragment, safe='%')}" if url.fragment else ""
        return f"]({dest}{query}{fragment})"

    result = []
    fence = None
    for line in markdown.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            token = marker[1]
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence) and not line[marker.end():].strip():
                fence = None
        result.append(line if fence or marker else LINK_OR_CODE.sub(replace, line))
    note = ""
    if missing:
        note = "\n\n### Unpublished source links\n\n以下引用在主仓库 `main` 中暂不可用：\n\n"
        note += "".join(f"- `{target}`\n" for target in sorted(missing))
    backlink = f"\n\n[主仓库中的源文档]({site}/blob/main/{quote(source)})\n"
    return GENERATED + "".join(result).rstrip() + backlink + note


def mirror(repo, wiki, revision, site):
    files = set(git("ls-tree", "-r", "--name-only", "-z", revision, cwd=repo).split("\0"))
    pages = {
        path: INDEX_PAGES.get(path, Path(path).stem)
        for path in sorted(files)
        if path.startswith("wiki/") and not path.startswith("wiki/archive/") and path.endswith(".md")
    }
    if not INDEX_PAGES.keys() <= pages.keys() or len({name.casefold() for name in pages.values()}) != len(pages):
        raise ValueError("Missing Wiki indexes or duplicate Wiki page names")

    reserved = {wiki / f"{name}.md" for name in pages.values()} | {wiki / "_Sidebar.md"}
    managed = {path for path in wiki.glob("*.md") if path.read_text().startswith(GENERATED)}
    for path in reserved - managed:
        if not path.exists():
            continue
        if path.name == "Home.md" and path.read_text().strip() == "Welcome to the multimodal-jev wiki!":
            continue
        raise ValueError(f"Reconcile the existing Wiki page before generating {path.name}")

    missing_count = 0
    for source, name in pages.items():
        markdown = git("show", f"{revision}:{source}", cwd=repo)
        missing = set()
        (wiki / f"{name}.md").write_text(render(markdown, source, pages, files, site, missing))
        missing_count += len(missing)
    sidebar = GENERATED + "\n".join(
        f"- [{label}]({site}/wiki/{page})" for label, page in (
            ("研究首页", "Home"), ("当前训练与公式", "anchor-partial-order"),
            ("研究结论与证据", "Reports"), ("实验台账", "experiment-ledger"),
            ("复现实验流程", "experiment-package"),
        ) if page in pages.values()
    ) + "\n"
    (wiki / "_Sidebar.md").write_text(sidebar)
    for path in managed - reserved:
        path.unlink()
    print(f"Wiki pages: {len(pages)}. Unavailable source links: {missing_count}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", action="store_true", help="Commit and push the generated Wiki")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    origin = git("remote", "get-url", "origin", cwd=repo).strip()
    match = re.fullmatch(r"(?:git@github\.com:|ssh://git@github\.com/)([\w.-]+/[\w.-]+)\.git", origin)
    if not match:
        parser.error("origin must be a GitHub SSH repository ending in .git")
    git("fetch", "origin", "main", cwd=repo, capture=False)
    revision = git("rev-parse", "FETCH_HEAD", cwd=repo).strip()
    with TemporaryDirectory(prefix="jev-github-wiki-") as temp:
        clone_config = []
        for key in ("user.name", "user.email", "core.sshCommand"):
            config = subprocess.run(["git", "config", "--get", key], cwd=repo, check=False,
                                    text=True, capture_output=True)
            if config.returncode == 0:
                clone_config += ["--config", f"{key}={config.stdout.strip()}"]
        git("clone", "--quiet", "--single-branch", *clone_config, origin[:-4] + ".wiki.git", temp,
            cwd=repo, capture=False)
        wiki = Path(temp)
        mirror(repo, wiki, revision, f"https://github.com/{match[1]}")
        git("add", "-A", cwd=wiki)
        git("diff", "--cached", "--check", cwd=wiki, capture=False)
        git("diff", "--cached", "--stat", cwd=wiki, capture=False)
        if args.push and git("diff", "--cached", "--name-only", cwd=wiki):
            git("commit", "-qm", f"Sync Wiki from main at {revision}", cwd=wiki, capture=False)
            git("push", "origin", "HEAD", cwd=wiki, capture=False)


if __name__ == "__main__":
    main()
