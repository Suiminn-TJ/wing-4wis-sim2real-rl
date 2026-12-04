"""Count effective Python and native source lines in a Git tree or the checkout."""
import argparse
import ast
from collections import Counter
import io
import json
from pathlib import Path
import re
import subprocess
import tokenize

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {"assets", "evidence", "tests", "vendor"}
NATIVE = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
C_LEX = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27', re.S)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def scope(path):
    return (path.parts[0] not in EXCLUDED and not {"test", "tests"}.intersection(path.parts[:-1])
            and path.suffix in NATIVE | {".py"})


def lines(path, content):
    if path.suffix in NATIVE:
        def strip_comment(match):
            token = match[0]
            return "\n" * token.count("\n") + " " if token.startswith("/") else token

        return sum(bool(line.strip()) for line in C_LEX.sub(strip_comment, content.decode()).splitlines())

    encoding, _ = tokenize.detect_encoding(io.BytesIO(content).readline)
    physical = content.decode(encoding).splitlines()
    docstrings = set()
    for node in ast.walk(ast.parse(content)):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not node.body:
            continue
        first = node.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            docstrings.add(((first.lineno, first.col_offset), (first.end_lineno, first.end_col_offset)))
    ignored = {tokenize.COMMENT, tokenize.ENCODING, tokenize.ENDMARKER, tokenize.INDENT,
               tokenize.DEDENT, tokenize.NEWLINE, tokenize.NL}
    effective = set()
    for token in tokenize.tokenize(io.BytesIO(content).readline):
        if token.type in ignored or (token.start, token.end) in docstrings:
            continue
        start, end = token.start[0], token.end[0]
        effective.update(line for line in range(start, end + 1) if physical[line - 1].strip())
    return len(effective)


def measure(revision):
    if revision:
        paths = git("ls-tree", "-r", "--name-only", "-z", revision)
    else:
        paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    files = {}
    for name in sorted(set(paths.decode().split("\0")) - {""}):
        path = Path(name)
        if not scope(path) or (revision is None and not (ROOT / path).is_file()):
            continue
        content = git("show", f"{revision}:{name}") if revision else (ROOT / path).read_bytes()
        files[name] = lines(path, content)
    areas = Counter()
    for name, count in files.items():
        areas[Path(name).parts[0]] += count
    return {"tree": git("rev-parse", revision).decode().strip() if revision else "worktree",
            "areas": dict(areas), "total": sum(files.values()), "files": files}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("revision", nargs="?", help="Git tree. Defaults to the current working tree.")
    print(json.dumps(measure(cli.parse_args().revision), indent=2))
