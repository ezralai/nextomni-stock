"""Track 113: CLI Exotic Derivatives & High-Frequency Microstructure Ops Extraction Tests."""

import src.cli as cli
import src.cli_commands.exotic_derivatives_ops as ed_ops

EXTRACTED_COMMANDS = [
    "acd_command",
    "avellaneda_stoikov_command",
    "bates_opt_command",
    "bhs_order_flow_command",
    "cgarch_command",
    "cont_stoikov_lob_command",
    "dupire_vol_command",
    "ekop_pin_command",
    "fht_command",
    "gkn_command",
    "glosten_harris_command",
    "hasbrouck_gibbs_command",
    "huang_stoll_command",
    "lot_command",
    "mrr_command",
]


def test_cli_reexports_all_fifteen_exotic_derivatives_commands() -> None:
    """Verify 100% identity re-export of all 15 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(ed_ops, name), f"Missing {name} in exotic_derivatives_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(ed_ops, name)
