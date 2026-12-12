"""Turn the ``# %%`` cell scripts of this folder into Kaggle notebooks.

    python scaling/kaggle/make_notebooks.py      # writes scaling/kaggle/notebooks/*.ipynb

The scripts are the source of truth (reviewable diffs); the .ipynb files are generated.
``# <<nb_common>>`` is replaced by the content of nb_common.py.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cells_of(text):
    common = (HERE / "nb_common.py").read_text(encoding="utf-8").strip()
    text = text.replace("# <<nb_common>>", common)
    cells = []
    for chunk in re.split(r"^# %%", text, flags=re.M)[1:]:
        header, _, body = chunk.partition("\n")
        if header.strip() == "[markdown]":
            src = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": body.strip("\n")})
    return cells


def main():
    out = HERE / "notebooks"
    out.mkdir(exist_ok=True)
    for script in sorted(HERE.glob("[0-9][0-9]_*.py")):
        nb = {"cells": cells_of(script.read_text(encoding="utf-8")),
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 5}
        target = out / (script.stem + ".ipynb")
        target.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", target.relative_to(HERE.parent.parent))


if __name__ == "__main__":
    main()
