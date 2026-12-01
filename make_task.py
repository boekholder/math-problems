"""make_task.py: legt einen Bug-Task im Zielbenchmark an.

Aufruf im Root des Test-Repos (z.B. math-problems), auf dem sauberen Default-Branch:

    python make_task.py --out C:\\...\\benchmarks\\math-problems\\tasks\\002 --repo-id 1

Ablauf: Scratch-Branch anlegen -> du baust Bug ein / entfernst Tests -> Enter ->
setup/test/gold.patch + task.yaml schreiben -> zurück auf Ursprungsbranch, Scratch löschen.
"""
import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml  # pip install pyyaml

SCRATCH = "scratch/make-task"

# Standardwerte fürs Skeleton, hier anpassen
DEFAULTS = {
    "lang": "python",
    "lang_version": "3.12",
    "budget": {
        "max_steps": 30, "max_tokens": 30000, "timeout_s": 300,
        "max_model_calls": 50, "max_tool_calls": 100,
        "max_content_tokens": 16384, "max_retries": 3,
    },
    "test_runner": {"command": "python -m pytest", "timeout_s": 120},
    "requirements": ["preserve_public_api", "modify_only", "no_new_dependencies",
                     "no_new_files", "no_deleted_files"],
    "max_changed_src_lines": 3,
}
DIFFICULTY_KEYS = ["dependency_complexity", "diagnosis_complexity", "repair_complexity",
                   "locality", "test_complexity", "overall_complexity"]


# ---------- git ----------

def git(*args, check=True, cwd=None) -> bytes:
    r = subprocess.run(["git", *args], capture_output=True, cwd=cwd)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} fehlgeschlagen:\n{r.stderr.decode(errors='replace')}")
    return r.stdout


def gits(*args, **kw) -> str:
    return git(*args, **kw).decode().strip()


# ---------- Ableitung aus dem Gold-Patch ----------

DIFF_FILE = re.compile(r"^diff --git a/(.+) b/(.+)$")
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def enclosing_symbol(source: str, line: int) -> str:
    try:
        node = ast.parse(source)
    except SyntaxError:
        return "TODO"
    names = []
    while True:
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                    and ch.lineno <= line <= ch.end_lineno:
                names.append(ch.name)
                node = ch
                break
        else:
            return ".".join(names) or "TODO"


def locations_from_setup(setup_u0: str) -> list[dict]:
    """Bug-Stellen im Startzustand: Nachher-Seite (+) der src-Hunks des Setup-Patches.
    Reine Löschungen (Count 0) zeigen auf die Zeile vor der Lücke."""
    locs, cur = [], None
    for line in setup_u0.splitlines():
        if m := DIFF_FILE.match(line):
            cur = m.group(2)
        elif (m := HUNK.match(line)) and cur:
            start, count = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            end = start + max(count, 1) - 1
            symbol = enclosing_symbol(Path(cur).read_text(encoding="utf-8"), start)
            locs.append({"file": cur, "symbol": symbol, "from_line": start, "to_line": end})
    return locs


# ---------- Patches erzeugen ----------

def collect(base: str, a) -> dict:
    git("add", "-N", ".")  # neue Dateien berücksichtigen (respektiert .gitignore)
    src, tests = a.src_dir.rstrip("/"), a.tests_dir.rstrip("/")
    changed = gits("diff", "--name-only", base).splitlines()
    stray = [f for f in changed if not f.startswith((src + "/", tests + "/"))]
    if stray:
        raise ValueError(f"Änderungen außerhalb von {src}/ und {tests}/: {stray}")
    # -R vertauscht die Präfixe, daher explizit zurücktauschen (kanonisches a/ b/)
    rev = ["diff", "-R", "--src-prefix=b/", "--dst-prefix=a/"]
    gold = git(*rev, base, "--", src)
    test = git(*rev, base, "--", tests)
    if not gold.strip():
        raise ValueError(f"Keine Änderung in {src}/, also kein Bug eingebaut.")
    if not test.strip():
        raise ValueError(f"Keine Änderung in {tests}/, also kein aufdeckender Test entfernt/abgeschwächt.")
    return {
        "setup": git("diff", base), "test": test, "gold": gold,
        "setup_u0": git("diff", "-U0", base, "--", src).decode(),
        "src_files": gits("diff", "--name-only", base, "--", src).splitlines(),
        "test_files": gits("diff", "--name-only", base, "--", tests).splitlines(),
    }


# ---------- task.yaml ----------

def find_schema(out: Path) -> str | None:
    for p in [out, *out.parents]:
        if (p / "task.schema.json").exists():
            return Path(os.path.relpath(p / "task.schema.json", out)).as_posix()
    return None


def build_task(d: dict, a, base: str, task_id: int, out: Path, root: Path) -> dict:
    rel = lambda name: Path(os.path.relpath(out / name, root)).as_posix()
    locs = locations_from_setup(d["setup_u0"])
    symbols = list(dict.fromkeys(l["symbol"] for l in locs if l["symbol"] != "TODO"))
    scope = d["src_files"] + d["test_files"]
    return {
        "task_id": task_id,
        "repo_id": a.repo_id,
        "metadata": {
            "lang": DEFAULTS["lang"], "lang_version": DEFAULTS["lang_version"],
            "build_tool": "", "build_tool_version": "", "framework": "",
            "base_commit": base,
            "title": "TODO", "category": "TODO", "tags": [],
            "difficulty_dimensions": {k: "TODO" for k in DIFFICULTY_KEYS},
        },
        "problem": {
            "error_desc": "TODO", "reproduction_steps": [],
            "actual_behavior": "TODO", "expected_behavior": "TODO",
            "constraints": [], "evidence": [], "hints": [],
        },
        "ground_truth": {
            "description": "TODO",
            "root_cause": {"type": "TODO", "description": "TODO"},
            "locations": locs,
            "related_components": list(d["src_files"]),
            "expected_files": list(scope),
            "expected_symbols": symbols,
        },
        "patches": {"setup_patch": rel("setup.patch"), "test_patch": rel("test.patch"),
                    "gold_patch": rel("gold.patch")},
        "budget": DEFAULTS["budget"],
        "evaluation": {"fail_to_pass_tests": [], "pass_to_pass_tests": [],
                       "test_runner": DEFAULTS["test_runner"]},
        "constraints": {
            "edit_scope": list(scope),
            "requirements": DEFAULTS["requirements"],
            "max_changed_src_files": len(d["src_files"]),
            "max_changed_src_lines": DEFAULTS["max_changed_src_lines"],
        },
    }


# ---------- main ----------

def existing_parent(p: Path) -> Path:
    while not p.exists():
        p = p.parent
    return p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Task-Ordner im Zielbenchmark")
    p.add_argument("--repo-id", type=int, required=True)
    p.add_argument("--task-id", type=int, help="Standard: Ordnername, falls numerisch")
    p.add_argument("--src-dir", default="src")
    p.add_argument("--tests-dir", default="tests")
    p.add_argument("--harness-root", help="Standard: Git-Root des Ordners von --out")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()) and not a.force:
        sys.exit(f"{out} ist nicht leer (--force zum Überschreiben).")
    if a.task_id is not None:
        task_id = a.task_id
    elif out.name.isdigit():
        task_id = int(out.name)
    else:
        sys.exit("Ordnername ist nicht numerisch, bitte --task-id angeben.")

    # Harness-Root bestimmen (Patch-Pfade in task.yaml sind relativ dazu)
    if a.harness_root:
        root = Path(a.harness_root).resolve()
    else:
        r = subprocess.run(["git", "-C", str(existing_parent(out)), "rev-parse", "--show-toplevel"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit("--out liegt in keinem Git-Repo, bitte --harness-root angeben.")
        root = Path(r.stdout.strip()).resolve()

    # Preflight im Test-Repo
    if subprocess.run(["git", "rev-parse", "--git-dir"], capture_output=True).returncode != 0:
        sys.exit("Kein Git-Repo im aktuellen Verzeichnis.")
    if gits("rev-parse", "--show-prefix"):
        sys.exit("Bitte im Root des Test-Repos ausführen.")
    origin = gits("rev-parse", "--abbrev-ref", "HEAD")
    if origin == "HEAD":
        sys.exit("Detached HEAD, bitte erst auf einen Branch wechseln.")
    if gits("status", "--porcelain"):
        sys.exit("Working Tree ist nicht sauber. Erst committen oder stashen.")
    if gits("branch", "--list", SCRATCH):
        sys.exit(f"Branch {SCRATCH} existiert noch (Rest eines abgebrochenen Laufs).\n"
                 f"Aufräumen: git reset --hard && git clean -fd && git switch {origin} && git branch -D {SCRATCH}")

    base = gits("rev-parse", "HEAD")
    git("switch", "-c", SCRATCH)
    try:
        print(f"Base-Commit: {base}\nBranch: {SCRATCH} (von {origin})\n")
        print(f"1) Bug in {a.src_dir}/ einbauen")
        print(f"2) Aufdeckende Tests in {a.tests_dir}/ entfernen oder abschwächen (committen optional)\n")
        while True:
            ans = input("Enter = Patches erzeugen, q = abbrechen (verwirft Änderungen): ").strip().lower()
            if ans == "q":
                sys.exit("Abgebrochen.")
            try:
                d = collect(base, a)
                break
            except ValueError as e:
                print(f"Fehler: {e}\n")

        out.mkdir(parents=True, exist_ok=True)
        for name in ("setup", "test", "gold"):
            (out / f"{name}.patch").write_bytes(d[name])  # Bytes: keine Zeilenenden-Umwandlung
        task = build_task(d, a, base, task_id, out, root)
        text = yaml.safe_dump(task, sort_keys=False, allow_unicode=True, width=1000)
        if schema := find_schema(out):
            text = f"# yaml-language-server: $schema={schema}\n" + text
        (out / "task.yaml").write_bytes(text.encode("utf-8"))  # LF auch unter Windows

        print(f"\nGeschrieben nach {out}")
        for loc in task["ground_truth"]["locations"]:
            print(f"  Location: {loc['file']}::{loc['symbol']} Zeilen {loc['from_line']}-{loc['to_line']}")
        print("Offen in task.yaml: alle Felder mit TODO, fail_to_pass_tests, pass_to_pass_tests.")
    finally:
        git("reset", "--hard", check=False)
        git("clean", "-fd", check=False)  # ignorierte Dateien bleiben unberührt
        git("switch", origin, check=False)
        git("branch", "-D", SCRATCH, check=False)
        print(f"Zurück auf {origin}, {SCRATCH} gelöscht.")


if __name__ == "__main__":
    main()