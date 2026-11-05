"""Converte src/fase4/cardioia_visao.py (células '# %%') no notebook .ipynb e, com --executar, roda-o.

Uso: python scripts/monta_notebook.py [--executar]
"""
import sys
from pathlib import Path

import nbformat

RAIZ = Path(__file__).resolve().parents[1]
FONTE = RAIZ / "src/fase4/cardioia_visao.py"
DESTINO = RAIZ / "src/fase4/CardioIA_Fase4_Visao_Computacional.ipynb"

celulas, atual, tipo = [], [], None


def fecha():
    if tipo is None:
        return
    texto = "\n".join(atual).strip("\n")
    if tipo == "md":
        texto = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in texto.splitlines())
        celulas.append(nbformat.v4.new_markdown_cell(texto))
    elif texto:
        celulas.append(nbformat.v4.new_code_cell(texto))


for linha in FONTE.read_text(encoding="utf-8").splitlines():
    if linha.startswith("# %%"):
        fecha()
        tipo, atual = ("md" if "[markdown]" in linha else "code"), []
    else:
        atual.append(linha)
fecha()

nb = nbformat.v4.new_notebook(cells=celulas)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": []}

if "--executar" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(RAIZ)}}).execute()

nbformat.write(nb, DESTINO)
print(DESTINO, len(celulas), "células")
