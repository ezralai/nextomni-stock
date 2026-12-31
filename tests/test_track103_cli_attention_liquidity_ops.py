"""Track 103: CLI Attention & Liquidity Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.attention_liquidity_ops as al_ops

EXTRACTED_COMMANDS = [
    "attention_command",
    "benchmark_mandate_command",
    "cgo_command",
    "cochrane_command",
    "high52_command",
    "liquidity_spiral_command",
    "lrr_command",
    "pastor_veronesi_command",
    "reversibility_command",
    "stub_command",
]


def test_cli_reexports_all_ten_attention_liquidity_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(al_ops, name), f"Missing {name} in attention_liquidity_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(al_ops, name)
