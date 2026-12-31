"""Track 110 Milestone: CLI Delegation & Maturity Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.delegation_maturity_ops as dm_ops

EXTRACTED_COMMANDS = [
    "amihud_mendelson_command",
    "berk_green_command",
    "black76_command",
    "black_zero_beta_command",
    "blanchard_watson_command",
    "diamond_maturity_command",
    "fama_bliss_command",
    "merton_perold_command",
    "stambaugh_bias_command",
    "stein_internal_capital_command",
]


def test_cli_reexports_all_ten_delegation_maturity_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(dm_ops, name), f"Missing {name} in delegation_maturity_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(dm_ops, name)
