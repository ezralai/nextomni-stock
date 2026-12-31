"""Track 111: CLI Credit & Quantitative Portfolio Ops Modular Extraction Tests."""

import src.cli as cli
import src.cli_commands.credit_quant_ops as cq_ops

EXTRACTED_COMMANDS = [
    "brinson_attribution_command",
    "brown_goetzmann_command",
    "duffie_singleton_command",
    "fundamental_law_command",
    "grs_test_command",
    "hurst_exponent_command",
    "jobson_korkie_command",
    "jorion_bayes_stein_command",
    "kelly_growth_command",
    "lo_mackinlay_vr_command",
    "malkiel_duration_command",
    "market_timing_command",
    "max_diversification_command",
    "modigliani_m2_command",
    "sharpe_style_command",
]


def test_cli_reexports_all_fifteen_credit_quant_commands() -> None:
    """Verify 100% identity re-export of all 15 extracted commands on src.cli."""
    for name in EXTRACTED_COMMANDS:
        assert hasattr(cq_ops, name), f"Missing {name} in credit_quant_ops"
        assert hasattr(cli, name), f"Missing re-export {name} on src.cli"
        assert getattr(cli, name) is getattr(cq_ops, name)
