"""Track 101: CLI Forensic & Behavioral Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.forensic_behavioral_ops as fb_ops

EXTRACTED_COMMANDS = [
    "altman_command",
    "beneish_command",
    "bsv_command",
    "contrarian_command",
    "dhs_command",
    "diffusion_command",
    "fscore_command",
    "innovation_command",
    "lifecycle_command",
    "vme_command",
]


def test_cli_reexports_all_ten_forensic_behavioral_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(fb_ops, name), f"Missing {name} in forensic_behavioral_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(fb_ops, name)
