"""Regression tests for Track 16: Strictly Causal BVC/VPIN Flow Toxicity
and Zero Hardcoded Signing Keys Across All Core Packages.
"""

from pathlib import Path
import re
import numpy as np

from src.features.toxicity import calculate_vpin_series, classify_bulk_volume


def test_bvc_and_vpin_are_strictly_causal_including_warmup() -> None:
    """Mutating future prices/volumes (>= 10) must not alter bars < 10 (including warm-up 0..4)."""
    rng = np.random.default_rng(42)
    n = 40
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.015, size=n)))
    volumes = rng.uniform(50_000, 150_000, size=n)

    vb_base, vs_base, imb_base = classify_bulk_volume(prices, volumes, window=15)
    vpin_base = calculate_vpin_series(prices, volumes, window=15)

    # Perturb future bars drastically (massive volatility shock at indices >= 10)
    prices_mut = prices.copy()
    volumes_mut = volumes.copy()
    prices_mut[10:] *= np.where(np.arange(n - 10) % 2 == 0, 2.5, 0.4)
    volumes_mut[10:] *= 10.0

    vb_mut, vs_mut, imb_mut = classify_bulk_volume(prices_mut, volumes_mut, window=15)
    vpin_mut = calculate_vpin_series(prices_mut, volumes_mut, window=15)

    # Exact bit-identity for all bars < 10
    np.testing.assert_allclose(vb_base.iloc[:10].to_numpy(), vb_mut.iloc[:10].to_numpy(), atol=0.0)
    np.testing.assert_allclose(vs_base.iloc[:10].to_numpy(), vs_mut.iloc[:10].to_numpy(), atol=0.0)
    np.testing.assert_allclose(imb_base.iloc[:10].to_numpy(), imb_mut.iloc[:10].to_numpy(), atol=0.0)
    np.testing.assert_allclose(vpin_base.iloc[:10].to_numpy(), vpin_mut.iloc[:10].to_numpy(), atol=0.0)

    # Exact volume conservation preserved
    np.testing.assert_allclose((vb_base + vs_base).to_numpy(), volumes, rtol=1e-12)


def test_zero_hardcoded_signing_keys_in_core_packages() -> None:
    """Audit core packages to guarantee zero hardcoded *_SIGNING_KEY secrets remain."""
    src_root = Path(__file__).resolve().parent.parent / "src"
    core_dirs = ["data", "features", "models", "evaluation", "security"]
    pat = re.compile(r"^[A-Z0-9_]*SIGNING_KEY\s*=\s*b?['\"]", re.MULTILINE)

    offenders = []
    for sub in core_dirs:
        for py_file in sorted((src_root / sub).glob("*.py")):
            if pat.search(py_file.read_text(encoding="utf-8", errors="ignore")):
                offenders.append(f"{sub}/{py_file.name}")

    assert offenders == [], f"Found hardcoded signing keys in core packages: {offenders}"
