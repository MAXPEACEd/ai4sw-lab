#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, csv, hashlib, os, re, subprocess
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import javalang
import pandas as pd
from slugify import slugify
from tqdm import tqdm

# ----------------------------
# Git helpers
# ----------------------------
def run(cmd, cwd=None) -> Tuple[int, str, str]:
    p = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = p.communicate()
    return p.returncode, out.strip(), err.strip()

def clone_or_update_repo(repo_url: str, cache_root: Path) -> Path:
    repo_name = slugify(Path(repo_url).stem)
    repo_dir = cache_root / repo_name
    if not repo_dir.exists():
        code, out, err = run(["git", "clone", "--depth", "1", repo_url, str(repo_dir)])
        if code != 0:
            raise RuntimeError(f"git clone failed: {repo_url}\n{err}")
    return repo_dir

def get_current_sha(repo_dir: Path) -> str:
    code, out, _ = run(["git", "rev-parse", "HEAD"], cwd=repo_dir)
    return out if code == 0 else "UNKNOWN"

# ----------------------------
# Java parsing helpers (javalang)
# ----------------------------
def idx_from_line_col(text: str, line: int, col: int) -> int:
    """1-based line/col -> absolute index"""
    if line < 1: line = 1
    lines = text.splitlines(True)
    if line > len(lines): line = len(lines)
    prefix = "".join(lines[:line-1])
    ln = lines[line-1] if lines else ""
    col = max(1, col)
    col = min(col, len(ln) + 1)
    return len(prefix) + (col - 1)

def find_method_span(text: str, start_idx: int) -> Optional[Tuple[int,int]]:
    """
    From start_idx, find the full range of the method body { … }.
    Return (open_brace_idx, close_brace_idx) inclusive indices.
    If the method is abstract/interface (no body), return None.
    Handles braces inside comments, string/char literals.
    """
    n = len(text)
    i = start_idx
    # Find first '{'
    while i < n and text[i] != '{':
        # Skip comments and strings
        if text.startswith("//", i):
            i = text.find("\n", i)
            if i == -1: return None
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i+2)
            if j == -1: return None
            i = j + 2; continue
        if text[i] in ("'", '"'):
            q = text[i]; i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2; continue
                if text[i] == q:
                    i += 1; break
                i += 1
            continue
        i += 1
    if i >= n or text[i] != '{':
        return None
    open_i = i
    depth = 0
    while i < n:
        ch = text[i]
        # Handle comments and strings
        if text.startswith("//", i):
            i = text.find("\n", i)
            if i == -1: break
            continue
        if text.startswith("/*", i):
            j = text.find("*/", i+2)
            if j == -1: break
            i = j + 2; continue
        if ch in ("'", '"'):
            q = ch; i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2; continue
                if text[i] == q:
                    i += 1; break
                i += 1
            continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return (open_i, i)
        i += 1
    return None

def format_type(t) -> str:
    """Convert javalang type node to string (supports generics/arrays/wildcards basic form)"""
    if t is None:
        return ""
    try:
        name = getattr(t, "name", None)
    except Exception:
        name = None
    if name is None:
        name = str(t)
    args = getattr(t, "arguments", None)
    if args:
        inner = []
        for a in args:
            if hasattr(a, "pattern_type") and a.pattern_type:   # ? extends / super
                w = "?"
                if a.pattern_type:
                    w += f" {a.pattern_type}"
                    if a.type:
                        w += f" {format_type(a.type)}"
                inner.append(w)
            else:
                inner.append(format_type(getattr(a, "type", a)))
        name = f"{name}<{', '.join(inner)}>"
    dims = getattr(t, "dimensions", None)
    if dims:
        name += "[]" * len(dims)
    return name

def build_param_sig(params: List[javalang.tree.FormalParameter]) -> str:
    parts = []
    for p in params:
        t = format_type(p.type)
        if getattr(p, "varargs", False):
            t = t + "..."
        dims = getattr(p, "dimensions", None)
        if dims: t += "[]" * len(dims)
        parts.append(f"{t} {p.name}".strip())
    return ", ".join(parts)

def extract_javadoc(text: str, start_idx: int) -> str:
    """
    Extract the closest preceding Javadoc (/** ... */).
    Allows whitespace/annotations between Javadoc and method.
    """
    end = text.rfind("*/", 0, start_idx)
    if end == -1: return ""
    start = text.rfind("/**", 0, end)
    if start == -1: return ""
    between = text[end+2:start_idx]
    if re.fullmatch(r"[\s@A-Za-z0-9_().,\[\]{}<>=\"'-]*", between or "") is None:
        return ""
    return text[start:end+2]

def tokenize(code: str) -> str:
    toks = re.findall(r"[A-Za-z_][A-Za-z_0-9]*|==|!=|<=|>=|&&|\|\||[{}()[\].,;:+\-*/%&|^!<>?=]", code)
    return " ".join(toks)

def method_hash(code: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", code.strip()).encode()).hexdigest()

# ----------------------------
# Walk a Java file with javalang
# ----------------------------
def extract_methods_from_file(java_path: Path, min_loc: int, max_loc: int) -> List[Dict]:
    try:
        text = java_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    methods: List[Dict] = []
    try:
        cu = javalang.parse.parse(text)
    except Exception:
        return []  # Skip invalid Java files

    pkg = cu.package.name if cu.package else ""
    lines = text.splitlines(True)

    def visit_type(t, class_stack: List[str]):
        typename = getattr(t, "name", "")
        class_stack.append(typename)
        # Methods
        for m in getattr(t, "methods", []):
            if not getattr(m, "position", None):
                continue
            name = m.name
            line, col = m.position
            start_idx = idx_from_line_col(text, line, col)
            span = find_method_span(text, start_idx)
            if not span:
                continue  # Abstract/interface methods without body
            open_i, close_i = span
            original = text[start_idx:close_i+1]
            nloc = sum(1 for ln in original.splitlines() if ln.strip())
            if nloc < min_loc or nloc > max_loc:
                continue
            params = build_param_sig(m.parameters or [])
            signature = f"{name}({params})"
            start_line = line
            end_line = start_line + original.count("\n")
            doc = extract_javadoc(text, start_idx)
            qualified = ".".join([x for x in [pkg, *class_stack, name] if x])
            methods.append(dict(
                name=name,
                start_line=start_line,
                end_line=end_line,
                signature=signature,
                original_code=original,
                doc_comment=doc,
                qualified_name=qualified,
                content_hash=method_hash(original),
                code_tokens=tokenize(original),
            ))
        # Constructors
        for c in getattr(t, "constructors", []):
            if not getattr(c, "position", None):
                continue
            name = typename
            line, col = c.position
            start_idx = idx_from_line_col(text, line, col)
            span = find_method_span(text, start_idx)
            if not span:
                continue
            open_i, close_i = span
            original = text[start_idx:close_i+1]
            nloc = sum(1 for ln in original.splitlines() if ln.strip())
            if nloc < min_loc or nloc > max_loc:
                continue
            params = build_param_sig(c.parameters or [])
            signature = f"{name}({params})"
            start_line = line
            end_line = start_line + original.count("\n")
            doc = extract_javadoc(text, start_idx)
            qualified = ".".join([x for x in [pkg, *class_stack, name] if x])
            methods.append(dict(
                name=name,
                start_line=start_line,
                end_line=end_line,
                signature=signature,
                original_code=original,
                doc_comment=doc,
                qualified_name=qualified,
                content_hash=method_hash(original),
                code_tokens=tokenize(original),
            ))
        # Recurse into nested types
        for child in getattr(t, "body", []):
            if isinstance(child, (javalang.tree.ClassDeclaration,
                                  javalang.tree.InterfaceDeclaration,
                                  javalang.tree.EnumDeclaration,
                                  javalang.tree.AnnotationDeclaration)):
                visit_type(child, class_stack)
        class_stack.pop()

    for t in cu.types:
        if isinstance(t, (javalang.tree.ClassDeclaration,
                          javalang.tree.InterfaceDeclaration,
                          javalang.tree.EnumDeclaration,
                          javalang.tree.AnnotationDeclaration)):
            visit_type(t, [])

    return methods

# ----------------------------
# Main builder
# ----------------------------
def build_dataset(args):
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = out_dir / "_repos_cache"; cache_root.mkdir(parents=True, exist_ok=True)

    with open(args.repos_file, "r", encoding="utf-8") as f:
        repos = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]

    rows = []
    for repo_url in repos:
        repo_dir = clone_or_update_repo(repo_url, cache_root)
        sha = get_current_sha(repo_dir)
        repo_name = repo_dir.name
        java_files = [p for p in repo_dir.rglob("*.java")
                      if "/target/" not in str(p).replace("\\","/")
                      and "/build/"  not in str(p).replace("\\","/")]
        print(f"[SCAN] {repo_name}: {len(java_files)} java files")

        for jpath in tqdm(java_files, desc=repo_name, leave=False):
            methods = extract_methods_from_file(jpath, args.min_loc, args.max_loc)
            for m in methods:
                rows.append(dict(
                    dataset_split="",  # will be filled later
                    example_id=f"{repo_name}@{sha}:{jpath.relative_to(repo_dir)}#{m['start_line']}-{m['end_line']}",
                    repo_name=repo_name,
                    repo_url=repo_url,
                    commit_sha=sha[:12],
                    file_path=str(jpath.relative_to(repo_dir)).replace("\\","/"),
                    language="Java",
                    method_name=m["name"],
                    qualified_name=m["qualified_name"],
                    start_line=m["start_line"],
                    end_line=m["end_line"],
                    signature=m["signature"],
                    original_code=m["original_code"],
                    doc_comment=m["doc_comment"],
                    code_tokens=m["code_tokens"],
                    content_hash=m["content_hash"],
                ))

    if not rows:
        print("⚠️ No methods extracted!"); return

    df = pd.DataFrame(rows).drop_duplicates("content_hash").reset_index(drop=True)

    # Train/eval split
    n_train = min(args.target_train, len(df))
    n_eval  = min(args.target_eval, max(0, len(df) - n_train))
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.loc[:n_train-1, "dataset_split"] = "train"
    if n_eval > 0:
        df.loc[n_train:n_train+n_eval-1, "dataset_split"] = "eval"

    # Normalize: replace newlines with \n, tabs with spaces
    def _norm(s):
        if pd.isna(s): return ""
        s = str(s).replace("\r","").replace("\t","    ").replace("\n","\\n")
        return s
    for col in ["signature","original_code","doc_comment","file_path","code_tokens"]:
        df[col] = df[col].map(_norm)

    # Write full CSV with quoting
    out_csv = Path(args.out_dir) / "java_methods.csv"
    df.to_csv(
        out_csv,
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_ALL,
        doublequote=True,
        escapechar="\\",
        lineterminator="\n"
    )

    print(f"[OK] wrote {out_csv}  total={len(df)}  train={n_train}  eval={n_eval}")

    # Easier-to-read TSV view
    view_cols = ["dataset_split","repo_name","file_path","method_name",
                 "signature","start_line","end_line"]
    df[view_cols].to_csv(Path(args.out_dir) / "java_methods_simple.tsv",
                         sep="\t", index=False)
    print(f"[OK] wrote {Path(args.out_dir) / 'java_methods_simple.tsv'}")

# ----------------------------
# CLI
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target_train", type=int, default=20000)
    ap.add_argument("--target_eval", type=int, default=5000)
    ap.add_argument("--min_loc", type=int, default=3)
    ap.add_argument("--max_loc", type=int, default=100)
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    build_dataset(args)
