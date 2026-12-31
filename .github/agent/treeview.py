import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# ==============================================================================
# CONFIGURATION CONSTANTS
# ==============================================================================
SCRIPT_DIR: Path = Path(__file__).resolve().parent

ROOT_MARKERS: Tuple[str, ...] = (".git", "pyproject.toml", "Cargo.toml", "package.json", "go.mod")

EXCLUSIONS_CANDIDATES: Tuple[str, ...] = (
    "additional_exclusions.txt",
    ".contextignore",
    "additional_exclusions",
)

DEFAULT_IGNORE_PATTERNS: List[str] = [
    # VCS & Python
    ".git/",
    ".venv/",
    "venv/",
    "__pycache__/",
    "*.py[cod]",
    "*.egg-info/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
    # Embedded / JS / build outputs
    ".pio/",
    "node_modules/",
    "/coverage/",
    "/build/",
    "/dist/",
    ".cache/",
    # Local secrets & DB artifacts
    ".env",
    ".env.local",
    ".env.*.local",
    "*.db-wal",
    "*.db-shm",
    # Misc
    ".DS_Store",
    "Thumbs.db",
    "npm-debug.log*",
    "yarn-debug.log*",
    "yarn-error.log*",
    ".rooignore",
]


def find_project_root(start_dir: Path) -> Path:
    """Walk upward from start_dir to locate the repository root cleanly."""
    resolved = start_dir.resolve()
    for candidate in (resolved, *resolved.parents):
        if any((candidate / marker).exists() for marker in ROOT_MARKERS):
            return candidate
    if resolved.name == "agent" and resolved.parent.name == ".github":
        return resolved.parents[1]
    return resolved


def compile_pattern(raw_pattern: str) -> Optional[Tuple[bool, re.Pattern]]:
    p = raw_pattern.strip()
    if not p or p.startswith("#"):
        return None

    is_negated = p.startswith("!")
    if is_negated:
        p = p[1:]

    dir_only = p.endswith("/")
    if dir_only:
        p = p[:-1]

    pinned = p.startswith("/") or ("/" in p)
    p = p.lstrip("/")

    tokens: List[str] = []
    i = 0
    n = len(p)
    while i < n:
        if p[i : i + 3] == "**/":
            tokens.append("(?:.+/)?")
            i += 3
        elif p[i : i + 2] == "**":
            tokens.append(".*")
            i += 2
        elif p[i] == "*":
            tokens.append("[^/]*")
            i += 1
        elif p[i] == "?":
            tokens.append("[^/]")
            i += 1
        elif p[i] in r".[{()+^$|\\":
            tokens.append("\\" + p[i])
            i += 1
        else:
            tokens.append(p[i])
            i += 1

    body = "".join(tokens)
    suffix = "/.*" if dir_only else "(?:/.*)?"
    prefix = "^" if pinned else "(?:^|.*/)"
    return is_negated, re.compile(f"{prefix}{body}{suffix}$")


def load_rules(root_dir: Path, use_exclusions: bool, use_gitignore: bool) -> List[Tuple[bool, re.Pattern]]:
    raw_lines: List[str] = list(DEFAULT_IGNORE_PATTERNS)

    if use_gitignore:
        gitignore_path = root_dir / ".gitignore"
        if gitignore_path.is_file():
            raw_lines.extend(gitignore_path.read_text(encoding="utf-8", errors="ignore").splitlines())

    if use_exclusions:
        search_dirs = (SCRIPT_DIR, root_dir) if SCRIPT_DIR != root_dir else (root_dir,)
        for directory in search_dirs:
            found = next((directory / name for name in EXCLUSIONS_CANDIDATES if (directory / name).is_file()), None)
            if found:
                raw_lines.extend(found.read_text(encoding="utf-8", errors="ignore").splitlines())
                break

    rules: List[Tuple[bool, re.Pattern]] = []
    for line in raw_lines:
        compiled = compile_pattern(line)
        if compiled:
            rules.append(compiled)
    return rules


def is_ignored(path: Path, root_dir: Path, rules: List[Tuple[bool, re.Pattern]]) -> bool:
    try:
        rel_path = path.resolve().relative_to(root_dir).as_posix()
    except ValueError:
        rel_path = path.name

    test_path = f"{rel_path}/" if path.is_dir() else rel_path
    ignored = False
    for is_negated, regex in rules:
        if regex.search(test_path):
            ignored = not is_negated
    return ignored


def render_tree(
    path: Path,
    root_dir: Path,
    rules: List[Tuple[bool, re.Pattern]],
    max_depth: Optional[int],
    depth: int = 0,
    prefix: str = "",
) -> List[str]:
    if max_depth is not None and depth >= max_depth:
        return []

    try:
        entries = sorted(
            (e for e in path.iterdir() if not is_ignored(e, root_dir, rules)),
            key=lambda e: (not e.is_dir(), e.name.lower()),
        )
    except PermissionError:
        return []

    lines: List[str] = []
    count = len(entries)
    for i, entry in enumerate(entries):
        is_last = i == count - 1
        connector = "└── " if is_last else "├── "
        suffix = "/" if entry.is_dir() else ""
        lines.append(f"{prefix}{connector}{entry.name}{suffix}")

        if entry.is_dir():
            next_prefix = prefix + ("    " if is_last else "│   ")
            lines.extend(render_tree(entry, root_dir, rules, max_depth, depth + 1, next_prefix))

    return lines


def copy_to_clipboard(text: str) -> bool:
    try:
        if sys.platform == "win32" or os.name == "nt":
            process = subprocess.Popen(["clip.exe"], stdin=subprocess.PIPE, close_fds=True)
            process.communicate(input=text.encode("utf-16-le"))
            return process.returncode == 0
        if sys.platform == "darwin":
            cmd = ["pbcopy"]
        elif shutil.which("wl-copy"):
            cmd = ["wl-copy"]
        elif shutil.which("xclip"):
            cmd = ["xclip", "-selection", "clipboard"]
        elif shutil.which("xsel"):
            cmd = ["xsel", "--clipboard", "--input"]
        else:
            return False

        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, close_fds=True)
        process.communicate(input=text.encode("utf-8"))
        return process.returncode == 0
    except OSError:
        return False


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Print a clean repository directory tree.")
    parser.add_argument("target", nargs="?", default=None, help="Optional subfolder relative to repo root.")
    parser.add_argument("--root", default=None, help="Override auto-detected project root directory.")
    parser.add_argument("--max-depth", "-d", type=int, default=None, help="Maximum directory depth.")
    parser.add_argument("--use-gitignore", action="store_true", help="Also apply repo-root .gitignore rules.")
    parser.add_argument("--no-exclusions", action="store_true", help="Skip reading .contextignore / exclusions file.")
    parser.add_argument("--copy", "-c", action="store_true", help="Copy rendered tree to clipboard.")

    args = parser.parse_args()

    root_dir = Path(args.root).resolve() if args.root else find_project_root(SCRIPT_DIR)
    start_path = (root_dir / args.target).resolve() if args.target else root_dir

    if not start_path.exists():
        print(f"[ERROR] Target path not found: {start_path}", file=sys.stderr)
        return 1

    rules = load_rules(root_dir, use_exclusions=not args.no_exclusions, use_gitignore=args.use_gitignore)
    header = f"{start_path.name}/"
    body = render_tree(start_path, root_dir, rules, max_depth=args.max_depth)
    output = "\n".join([header, *body])
    print(output)

    if args.copy:
        if copy_to_clipboard(output):
            print("\n[OK] Tree copied to clipboard.")
        else:
            print("\n[WARN] Clipboard copy failed or tool not available.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())