"""Track 68 regression tests: Quant-models CLI command extraction and re-export parity."""

import src.cli as cli_mod
import src.cli_commands.quant_models_ops as qm_mod


def test_cli_reexports_all_ten_quant_model_commands() -> None:
    """All 10 extracted quant-model CLI commands remain identically re-exported on src.cli."""
    names = [
        "garch_volatility_command",
        "resampled_frontier_command",
        "price_impact_command",
        "tail_shape_command",
        "pain_index_command",
        "markov_regime_command",
        "rmt_denoise_command",
        "jump_test_command",
        "effective_spread_command",
        "downside_beta_command",
    ]
    for name in names:
        assert getattr(cli_mod, name) is getattr(qm_mod, name)
