"""Split volve_pipeline.py on its '# ---- Cell N' markers into a Jupyter notebook."""
import re, sys
import nbformat as nbf
src = open(sys.argv[1], encoding="utf-8").read()
parts = [p for p in re.split(r"(?m)^(?=# ---- Cell \d+)", src) if p.strip()]
nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell("# Oil production forecasting on the Volve field\nArps DCA vs XGBoost vs LSTM, chronological split, blind-well test and SHAP. Data: Equinor Volve dataset.")]
nb.cells += [nbf.v4.new_code_cell(p.rstrip()) for p in parts]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[2])
print(len(parts), "code cells")
