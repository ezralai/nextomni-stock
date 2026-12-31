"""Track 114: Final CLI Command Extraction & Zero-Inline-Handlers Architectural Gate."""

import ast
from pathlib import Path

import src.cli as cli
import src.cli_commands.order_book_impact_ops as obi_ops

EXTRACTED_COMMANDS = [
    "aitsahalia_jumps_command",
    "almgren_thum_command",
    "andersen_har_j_command",
    "bouchaud_propagator_command",
    "carr_wu_vrp_command",
    "christensen_preaveraging_command",
    "corsi_har_command",
    "farmer_patelli_command",
    "gatheral_rough_vol_command",
    "harq_volatility_command",
    "kyle_obizhaeva_command",
    "mancini_threshold_command",
    "patton_sheppard_command",
    "realized_kernel_command",
]


def test_cli_reexports_all_fourteen_order_book_impact_commands() -> None:
    """Verify 100% identity re-export of all 14 final extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(obi_ops, name), f"Missing {name} in order_book_impact_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(obi_ops, name)


def test_cli_py_contains_zero_inline_command_handlers() -> None:
    """Permanent architectural gate: all *_command handlers must live in src/cli_commands/, never inline in src/cli.py."""
    cli_path = Path(__file__).resolve().parent.parent / "src" / "cli.py"
    tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
    inline_handlers = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.endswith("_command")
    ]
    assert inline_handlers == [], f"Found inline *_command handlers in src/cli.py: {inline_handlers}"
