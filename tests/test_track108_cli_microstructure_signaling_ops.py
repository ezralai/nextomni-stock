"""Track 108: CLI Microstructure Signaling & Derivatives Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.microstructure_signaling_ops as ms_ops

EXTRACTED_COMMANDS = [
    "binomial_option_command",
    "black_cox_command",
    "campbell_cochrane_command",
    "diamond_monitoring_command",
    "glosten_milgrom_command",
    "leland_pyle_command",
    "margrabe_exchange_command",
    "miller_tax_command",
    "ross_signaling_command",
    "term_structure_command",
]


def test_cli_reexports_all_ten_microstructure_signaling_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(ms_ops, name), f"Missing {name} in microstructure_signaling_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(ms_ops, name)
