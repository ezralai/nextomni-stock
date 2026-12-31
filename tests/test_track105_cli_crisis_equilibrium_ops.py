"""Track 105: CLI Crisis & Equilibrium Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.crisis_equilibrium_ops as ce_ops

EXTRACTED_COMMANDS = [
    "allen_gale_command",
    "bad_beta_command",
    "bhs_prospect_command",
    "breeden_ccapm_command",
    "hong_stein_crash_command",
    "kyle_xiong_command",
    "merton_recognition_command",
    "noise_bands_command",
    "predatory_trading_command",
    "rare_disasters_command",
]


def test_cli_reexports_all_ten_crisis_equilibrium_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(ce_ops, name), f"Missing {name} in crisis_equilibrium_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(ce_ops, name)
