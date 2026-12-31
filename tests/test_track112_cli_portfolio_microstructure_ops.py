"""Track 112: CLI Portfolio & Microstructure Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.portfolio_microstructure_ops as pm_ops

EXTRACTED_COMMANDS = [
    "bdt_lattice_command",
    "copeland_galai_command",
    "dcc_garch_command",
    "erc_portfolio_command",
    "gp_dynamic_command",
    "haircut_sharpe_command",
    "key_rate_immunization_command",
    "kou_jump_command",
    "lo_sharpe_command",
    "merton_crra_command",
    "nss_curve_command",
    "sabr_vol_command",
    "safety_first_command",
    "var_backtest_command",
    "variance_swap_command",
]


def test_cli_reexports_all_fifteen_portfolio_microstructure_commands() -> None:
    """Verify 100% identity re-export of all 15 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(pm_ops, name), f"Missing {name} in portfolio_microstructure_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(pm_ops, name)
