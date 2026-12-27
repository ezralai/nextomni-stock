"""Track 67 regression tests: Market-risk CLI command extraction and re-export parity."""

import src.cli as cli_mod
import src.cli_commands.market_risk_ops as mr_mod


def test_cli_reexports_all_ten_market_risk_commands() -> None:
    """All 10 extracted market-risk CLI commands remain identically re-exported on src.cli."""
    names = [
        "lead_lag_command",
        "cointegrate_command",
        "volatility_report_command",
        "changepoint_detect_command",
        "tail_dependence_command",
        "factor_attribution_command",
        "momentum_crash_report_command",
        "kalman_spread_command",
        "evt_report_command",
        "entropy_report_command",
    ]
    for name in names:
        assert getattr(cli_mod, name) is getattr(mr_mod, name)
