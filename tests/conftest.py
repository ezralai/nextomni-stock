"""Shared pytest configuration for NextOmni Stock.

Provisions an ephemeral per-session HMAC signing secret for tests when
NEXTOMNI_STOCK_HMAC_SECRET is not set in the environment, keeping zero
hardcoded secrets in source code.
"""

import os
import secrets
import pytest


@pytest.fixture(scope="session", autouse=True)
def _ephemeral_test_hmac_secret() -> None:
    if not os.getenv("NEXTOMNI_STOCK_HMAC_SECRET"):
        os.environ["NEXTOMNI_STOCK_HMAC_SECRET"] = secrets.token_hex(32)
