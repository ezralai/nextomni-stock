"""Track 107: CLI Corporate Finance & Derivatives Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.corpfin_derivatives_ops as cd_ops

EXTRACTED_COMMANDS = [
    "aghion_bolton_command",
    "breeden_litzenberger_command",
    "grossman_hart_command",
    "hansen_jagannathan_command",
    "heston_vol_command",
    "holmstrom_tirole_command",
    "jensen_meckling_command",
    "leland_command",
    "myers_majluf_command",
    "myers_overhang_command",
]


def test_cli_reexports_all_ten_corpfin_derivatives_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(cd_ops, name), f"Missing {name} in corpfin_derivatives_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(cd_ops, name)
