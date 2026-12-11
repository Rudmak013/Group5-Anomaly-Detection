import sys, nbformat
from nbclient import NotebookClient
nb = nbformat.read(sys.argv[1], 4)
start = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 13."))
keep = [i for i, c in enumerate(nb.cells) if c.cell_type == "code" and (i >= start or "import os, math" in c.source)]
sub = nbformat.v4.new_notebook(cells=[nb.cells[i] for i in keep], metadata=nb.metadata)
NotebookClient(sub, timeout=600, kernel_name="python3").execute()
for i, c in zip(keep, sub.cells):
    nb.cells[i] = c
nbformat.write(nb, sys.argv[2]); print("ok", keep)
