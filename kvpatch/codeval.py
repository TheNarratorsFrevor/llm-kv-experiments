# Judge-free checks on generated Python: extract the code from a reply, measure style features with
# the AST, and run hidden unit tests in a subprocess (model-written top-level code is stripped first,
# so the model's own asserts cannot fail or fake the hidden tests).
import ast, os, re, subprocess, sys, tempfile

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
START = re.compile(r"^(from |import |def |class |@)", re.M)


def extract(text):
    """the reply's Python code: fenced blocks joined, else everything from the first code-looking line,
    trimmed from the end until it parses"""
    blocks = FENCE.findall(text)
    if blocks:
        return "\n\n".join(blocks)
    m = START.search(text)
    if not m:
        return ""
    lines = text[m.start():].split("\n")
    for k in range(len(lines), 0, -1):  # prose after the code: drop trailing lines until it parses
        src = "\n".join(lines[:k])
        try:
            ast.parse(src)
            return src
        except SyntaxError:
            continue
    return ""


def _is_test(node):
    return isinstance(node, (ast.FunctionDef, ast.ClassDef)) and (node.name.startswith("test") or node.name.startswith("Test"))


def _main_guard(node):
    return isinstance(node, ast.If) and "__name__" in ast.unparse(node.test)


def features(code):
    """style features of the code (None for each if it does not parse)"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return dict(parses=False, docstring=None, hints=None, raises=None, tests=None, frozen_dc=None, dataclass=None,
                    comments=None, loc=None, mutable_class=None)
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    main = [f for f in funcs if not f.name.startswith("test")]
    hints = any(f.returns is not None or any(a.annotation is not None for a in f.args.args) for f in main)
    doc = any(ast.get_docstring(n) for n in [tree] + main + [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)])
    raises = any(isinstance(n, ast.Raise) for n in ast.walk(tree))
    top_assert = any(isinstance(n, ast.Assert) for n in tree.body)
    guard_assert = any(isinstance(x, ast.Assert) for n in tree.body if _main_guard(n) for x in ast.walk(n))
    tests = top_assert or guard_assert or any(_is_test(n) for n in tree.body) or "unittest" in code or "pytest" in code
    decos = [(c, d) for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for d in c.decorator_list]
    is_dc = lambda d: "dataclass" in ast.unparse(d)
    dc = any(is_dc(d) for _, d in decos)
    frozen = any(is_dc(d) and "frozen=True" in ast.unparse(d) for _, d in decos)
    # a plain class that assigns to self.<attr> outside __init__: mutable state
    mut = any(isinstance(c, ast.ClassDef) and not any(is_dc(d) for d in c.decorator_list) and any(
        isinstance(f, ast.FunctionDef) and f.name != "__init__" and any(
            isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"
            for a in ast.walk(f) if isinstance(a, (ast.Assign, ast.AugAssign)) for t in (a.targets if isinstance(a, ast.Assign) else [a.target]))
        for f in c.body) for c in ast.walk(tree))
    return dict(parses=True, docstring=doc, hints=hints, raises=raises, tests=tests, dataclass=dc, frozen_dc=frozen,
                comments=bool(re.search(r"(^|\s)#", code)), loc=sum(1 for l in code.split("\n") if l.strip()), mutable_class=mut)


def library(code):
    """the definitions only: imports, functions, classes, constants; no tests or top-level calls"""
    tree = ast.parse(code)
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)
    tree.body = [n for n in tree.body if isinstance(n, keep) and not _is_test(n)]
    return ast.unparse(tree)


def passes(code, tests, timeout=10):
    """True if the code's definitions pass the hidden tests (a string of asserts)"""
    try:
        src = library(code) + "\n\n" + tests + "\nprint('HIDDEN_OK')\n"
    except SyntaxError:
        return False
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.py")
        open(p, "w").write(src)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=d, capture_output=True, text=True, timeout=timeout,
                               preexec_fn=lambda: __import__("resource").setrlimit(__import__("resource").RLIMIT_AS, (2 << 30, 2 << 30)))
        except subprocess.TimeoutExpired:
            return False
    return r.returncode == 0 and "HIDDEN_OK" in r.stdout


if __name__ == "__main__":
    t1 = '''Here you go:
```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Point:
    x: int

def add(a: int, b: int) -> int:
    """Add two ints."""
    if not isinstance(a, int):
        raise TypeError("a")
    return a + b

assert add(1, 2) == 4  # wrong on purpose: stripped before the hidden tests
```
Done.'''
    c = extract(t1)
    f = features(c)
    assert f["parses"] and f["docstring"] and f["hints"] and f["raises"] and f["tests"] and f["frozen_dc"], f
    assert passes(c, "assert add(2, 3) == 5") and not passes(c, "assert add(2, 3) == 6")
    t2 = "Sure.\ndef add(a, b):\n    return a + b\n\nThis adds two numbers."
    c2 = extract(t2)
    f2 = features(c2)
    assert c2.startswith("def add") and not f2["docstring"] and not f2["hints"] and not f2["tests"] and not f2["comments"], (c2, f2)
    assert passes(c2, "assert add(1, 1) == 2")
    assert not passes("def f():\n    while True: pass\n", "f()", timeout=2)
    m = features("class A:\n    def __init__(self): self.n = 0\n    def inc(self): self.n += 1\n")
    assert m["mutable_class"] and not m["dataclass"], m
    assert features("def x(:")["parses"] is False
    print("codeval self-check ok")
