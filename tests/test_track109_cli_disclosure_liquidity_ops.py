"""Track 109: CLI Disclosure & Liquidity Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.disclosure_liquidity_ops as dl_ops

EXTRACTED_COMMANDS = [
    "cppi_insurance_command",
    "dixit_hysteresis_command",
    "harris_raviv_debt_command",
    "holmstrom_tirole_1998_command",
    "hull_white_command",
    "kim_verrecchia_command",
    "mcdonald_siegel_command",
    "modigliani_miller_command",
    "myers_rajan_command",
    "shleifer_vishny_liquidation_command",
]


def test_cli_reexports_all_ten_disclosure_liquidity_commands() -> None:
    """Verify 100% identity re-export of all 10 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(dl_ops, name), f"Missing {name} in disclosure_liquidity_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(dl_ops, name)
