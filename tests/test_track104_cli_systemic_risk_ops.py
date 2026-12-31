"""Track 104: CLI Systemic Risk Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.systemic_risk_ops as sr_ops

EXTRACTED_COMMANDS = [
    "admati_pfleiderer_command",
    "amh_command",
    "chs_distress_command",
    "covar_command",
    "grossman_stiglitz_command",
    "information_risk_command",
    "intermediary_command",
    "margin_pricing_command",
    "search_bargaining_command",
    "ses_command",
]


def test_cli_reexports_all_ten_systemic_risk_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(sr_ops, name), f"Missing {name} in systemic_risk_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(sr_ops, name)
