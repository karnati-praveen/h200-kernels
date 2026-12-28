"""Bundle moe/v10 into one submission file (the judge takes a single file).

  python moe/v10/build.py m1        -> moe/submission_m1.py

Takes layout.py, emulate.py, cuda_src.py and <stage>_main.py, drops each one's docstring and
its imports of torch / the sibling modules, and puts one import block on top.
"""

import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SIBLINGS = {"layout", "emulate", "cuda_src"}
PARTS = ("layout.py", "emulate.py", "cuda_src.py")


def split(path):
    """(import lines to keep, body source) of one module."""
    src = open(path, encoding="utf-8").read()
    lines = src.splitlines()
    tree = ast.parse(src)
    imports, start = [], None
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) \
                and start is None and not imports:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)) and start is None:
            mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if mod.split(".")[0] not in SIBLINGS:
                imports.append("\n".join(lines[node.lineno - 1:node.end_lineno]))
            continue
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        start = first if start is None else start
    return imports, "\n".join(lines[start - 1:]) + "\n"


def main(stage):
    main_path = os.path.join(HERE, f"{stage}_main.py")
    doc = ast.get_docstring(ast.parse(open(main_path, encoding="utf-8").read())) or ""
    seen, imports, bodies = set(), [], []
    extra = ("m1_main.py",) if stage != "m1" else ()
    for name in PARTS + extra + (f"{stage}_main.py",):
        imp, body = split(os.path.join(HERE, name))
        for i in imp:
            if i not in seen:
                seen.add(i)
                imports.append(i)
        bodies.append(f"# {'=' * 20} {name} {'=' * 20}\n{body}")
    out = ["# okc: problem=muse_moe_w4a16", f'"""v10 {stage}, built by moe/v10/build.py from moe/v10/*.py.\n\n{doc}\n"""',
           "", *imports, "", ""] + bodies
    dst = os.path.join(HERE, "..", f"submission_{stage}.py")
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    print(os.path.normpath(dst))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "m1")
