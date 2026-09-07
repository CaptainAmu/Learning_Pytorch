"""Convert jupytext-style 'percent format' .py sources in nbsrc/ into .ipynb notebooks.

Usage:
    python src/build_nb.py nbsrc/00_data.py            # build only
    python src/build_nb.py --run nbsrc/00_data.py      # build then execute, saving outputs
    python src/build_nb.py --run nbsrc/*.py
"""
import sys, os, time, pathlib
import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: Jupyter kernel these notebooks declare and are executed with. Override with
#: QNB_KERNEL=python3 if you deliberately want a different environment.
KERNEL = os.environ.get("QNB_KERNEL", "torch_finance")


def parse_percent(text):
    """Split percent-format text into (kind, source) cells."""
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        src = "\n".join(buf).strip("\n")
        if src.strip():
            cells.append((kind, src))

    for line in text.split("\n"):
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
        else:
            buf.append(line)
    flush()

    out = []
    for k, src in cells:
        if k == "markdown":
            lines = []
            for ln in src.split("\n"):
                if ln.startswith("# "):
                    lines.append(ln[2:])
                elif ln.strip() == "#":
                    lines.append("")
                else:
                    lines.append(ln)
            src = "\n".join(lines)
        out.append((k, src))
    return out


def build(src_path):
    import ast
    src_path = pathlib.Path(src_path)
    text = src_path.read_text()
    cells = parse_percent(text)
    # Fail fast on syntax errors rather than discovering them mid-execution.
    for i, (kind, src) in enumerate(cells):
        if kind == "code":
            try:
                ast.parse(src)
            except SyntaxError as e:
                raise SyntaxError(f"{src_path.name} code cell {i}: {e}") from None
    nb = new_notebook()
    for kind, src in cells:
        nb.cells.append(new_markdown_cell(src) if kind == "markdown" else new_code_cell(src))
    nb.metadata["kernelspec"] = {"display_name": f"Python ({KERNEL})",
                                 "language": "python", "name": KERNEL}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11.6"}
    out_path = ROOT / (src_path.stem + ".ipynb")
    nbformat.write(nb, str(out_path))
    return out_path, len(nb.cells)


def run(nb_path, timeout=1800):
    from nbclient import NotebookClient
    nb = nbformat.read(str(nb_path), as_version=4)
    client = NotebookClient(nb, timeout=timeout, kernel_name=KERNEL,
                            resources={"metadata": {"path": str(ROOT)}},
                            allow_errors=False)
    t0 = time.time()
    client.execute()
    dt = time.time() - t0
    nbformat.write(nb, str(nb_path))
    return dt


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--run"]
    do_run = "--run" in sys.argv[1:]
    for a in args:
        p, n = build(a)
        print(f"built {p.name}  ({n} cells)", flush=True)
        if do_run:
            try:
                dt = run(p)
                print(f"  RAN OK in {dt:.1f}s", flush=True)
            except Exception as e:
                msg = str(e)
                print(f"  FAILED: {type(e).__name__}\n{msg[-4000:]}", flush=True)
                sys.exit(1)
