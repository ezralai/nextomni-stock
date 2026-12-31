"""Track 102: CLI Corporate Anomalies Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.corporate_anomalies_ops as ca_ops

EXTRACTED_COMMANDS = [
    "catering_command",
    "commonality_command",
    "dispersion_command",
    "empire_command",
    "fip_command",
    "governance_command",
    "noa_command",
    "payout_command",
    "pead_command",
    "supply_chain_command",
]


def test_cli_reexports_all_ten_corporate_anomaly_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(ca_ops, name), f"Missing {name} in corporate_anomalies_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(ca_ops, name)
