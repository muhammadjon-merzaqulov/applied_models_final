"""Smoke tests for estimator parameters used by the recorded notebooks."""
import ast
import json
from pathlib import Path
import unittest

from sklearn.datasets import make_regression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]


def code_cells(filename):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code"]


class EstimatorCompatibilityTests(unittest.TestCase):
    def test_histogram_fallback_search_parameters_fit(self):
        source = next(cell for cell in code_cells("GenZ_health_score(Supervised).ipynb")
                      if "if HAS_LGB:" in cell and "boost_param_dist" in cell)
        branch = next(node for node in ast.walk(ast.parse(source))
                      if isinstance(node, ast.If)
                      and isinstance(node.test, ast.Name)
                      and node.test.id == "HAS_LGB")
        assignments = [node for node in branch.orelse
                       if isinstance(node, ast.Assign)
                       and any(isinstance(target, ast.Name)
                               and target.id in {"boost_base", "boost_param_dist"}
                               for target in node.targets)]
        scope = {"HistGradientBoostingRegressor": HistGradientBoostingRegressor}
        exec(compile(ast.Module(body=assignments, type_ignores=[]),
                     "<notebook histogram fallback>", "exec"), scope)
        estimator = scope["boost_base"]
        search_space = scope["boost_param_dist"]
        unsupported = set(search_space) - set(estimator.get_params())
        self.assertFalse(unsupported, f"Unsupported search parameters: {unsupported}")
        candidate = {name: values[0] for name, values in search_space.items()}
        X, y = make_regression(n_samples=64, n_features=4, random_state=42)
        estimator.set_params(**candidate).fit(X, y)
        self.assertEqual(estimator.predict(X).shape, (64,))

    def test_notebook_tsne_call_fits(self):
        source = next(cell for cell in code_cells("GenZ_beahaviour(Unsupervised).ipynb")
                      if "tsne = TSNE(" in cell)
        call = next(node for node in ast.walk(ast.parse(source))
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "TSNE")
        estimator = eval(compile(ast.Expression(call), "<notebook TSNE call>", "eval"),
                         {"TSNE": TSNE, "RANDOM_STATE": 42})
        X, _ = make_regression(n_samples=64, n_features=4, random_state=42)
        self.assertEqual(estimator.fit_transform(X).shape, (64, 2))


if __name__ == "__main__":
    unittest.main()
