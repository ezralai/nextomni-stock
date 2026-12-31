"""Track 106: CLI Leverage & Banking Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.leverage_banking_ops as lb_ops

EXTRACTED_COMMANDS = [
    "black_leverage_command",
    "brennan_agency_command",
    "diamond_dybvig_command",
    "dssw_command",
    "harrison_kreps_command",
    "leverage_cycle_command",
    "lucas_tree_command",
    "merton_icapm_command",
    "ross_apt_command",
    "shleifer_vishny_command",
]


def test_cli_reexports_all_ten_leverage_banking_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(lb_ops, name), f"Missing {name} in leverage_banking_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(lb_ops, name)
