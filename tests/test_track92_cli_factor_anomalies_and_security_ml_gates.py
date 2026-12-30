"""Track 92 tests for factor_anomalies_ops CLI extraction & permanent security/ML AST gates."""

import ast
from pathlib import Path

import src.cli as cli_mod
import src.cli_commands.factor_anomalies_ops as factor_anomalies_ops


def test_cli_reexports_all_ten_factor_anomaly_commands():
    expected = [
        "max_lottery_command",
        "profitability_command",
        "dual_momentum_command",
        "bab_command",
        "reversal_command",
        "distress_command",
        "sentiment_command",
        "arbitrage_asymmetry_command",
        "q_factor_command",
        "accruals_command",
    ]
    for name in expected:
        assert getattr(cli_mod, name) is getattr(factor_anomalies_ops, name)


def test_entire_src_tree_enforces_http_timeouts_no_shell_exec_and_no_random_cv_shuffling():
    """Permanent AST gate enforcing Pillar 2 (network/shell safety) and Pillar 3 (no random k-fold CV)."""
    repo_root = Path(__file__).resolve().parents[1]
    src_root = repo_root / "src"

    no_timeout = []
    unsafe_cv = []
    unsafe_shell = []

    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(repo_root)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else (node.func.id if isinstance(node.func, ast.Name) else "")
            )
            obj = (
                node.func.value.id
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                else ""
            )

            if obj == "requests" and fn in ("get", "post", "put", "delete", "patch", "request"):
                if not any(kw.arg == "timeout" for kw in node.keywords):
                    no_timeout.append(f"{rel}:{node.lineno} requests.{fn}() without timeout=")

            if fn in ("KFold", "StratifiedKFold", "train_test_split", "ShuffleSplit"):
                unsafe_cv.append(f"{rel}:{node.lineno} {fn}()")

            if (obj == "os" and fn in ("system", "popen")) or (
                obj == "subprocess"
                and any(
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
            ):
                unsafe_shell.append(f"{rel}:{node.lineno} {obj}.{fn}()")

    assert not no_timeout, "HTTP calls missing timeout=:\n" + "\n".join(no_timeout)
    assert not unsafe_cv, "Random k-fold/shuffle splitters forbidden by Pillar 3:\n" + "\n".join(unsafe_cv)
    assert not unsafe_shell, "Unsafe shell execution found:\n" + "\n".join(unsafe_shell)
