"""Historical data pipeline orchestrator for NextOmni Stock.

Coordinates validation, calendar cross-checks, corporate action ingestion,
and local SQLite persistence for NYSE and Bursa Malaysia stocks.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.config import DATABASE_PATH, SUPPORTED_EXCHANGES
from src.data.base_provider import BaseMarketDataProvider
from src.data.db import (
    init_db,
    save_corporate_actions,
    save_observations,
    save_raw_payload,
    upsert_stock,
)
from src.data.session_status import get_exchange_calendar
from src.data.yfinance_provider import YahooFinanceProvider
from src.security.validators import (
    SecurityValidationError,
    validate_exchange,
    validate_ohlc_integrity,
    validate_session_date,
    validate_ticker,
)
import logging

logger = logging.getLogger(__name__)


class DataPipeline:
    """End-to-end data pipeline for fetching, validating, and persisting market history."""

    def __init__(
        self,
        provider: Optional[BaseMarketDataProvider] = None,
        db_path: Optional[Path] = None,
    ):
        self.provider = provider or YahooFinanceProvider()
        self.db_path = db_path or DATABASE_PATH
        init_db(self.db_path)

    def validate_inputs(
        self,
        ticker: str,
        exchange: str,
        start_date: str,
        end_date: str,
    ) -> Tuple[str, str, str, str]:
        """Validate and normalize ticker, exchange, and date ranges against security allowlists."""
        clean_exchange = validate_exchange(exchange)
        if not ticker or not str(ticker).strip():
            raise SecurityValidationError("Ticker cannot be empty.")
        clean_ticker = validate_ticker(ticker)
        clean_start = validate_session_date(start_date)
        clean_end = validate_session_date(end_date)

        start_dt = datetime.strptime(clean_start, "%Y-%m-%d")
        end_dt = datetime.strptime(clean_end, "%Y-%m-%d")

        if start_dt > end_dt:
            raise ValueError(
                f"start_date ({start_date}) cannot be after end_date ({end_date})."
            )
        return clean_ticker, clean_exchange, clean_start, clean_end

    def clean_and_validate_data(
        self,
        df: pd.DataFrame,
        exchange: str,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Validate historical data integrity, sort chronologically, and check against calendar.

        Never silently fabricates or interpolates missing prices.
        """
        clean_exchange = validate_exchange(exchange)
        if df.empty:
            return df.copy(), []
        if "session_date" not in df.columns:
            raise SecurityValidationError("Missing required 'session_date' column in market observations.")

        cleaned = df.dropna(subset=["session_date"]).copy()
        if cleaned.empty:
            return cleaned, []

        # Normalize and validate canonical YYYY-MM-DD session dates
        parsed_dates = pd.to_datetime(cleaned["session_date"].astype(str).str.strip(), format="%Y-%m-%d", errors="coerce")
        invalid_date_count = int(parsed_dates.isna().sum())
        if invalid_date_count > 0:
            logger.warning(
                f"Discarded {invalid_date_count} row(s) with malformed session_date for exchange {clean_exchange}."
            )
            cleaned = cleaned.loc[parsed_dates.notna()].copy()
            parsed_dates = parsed_dates.loc[parsed_dates.notna()]
        if cleaned.empty:
            return cleaned, []
        cleaned["session_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

        # 1. Deduplicate by session_date (keep last observation if duplicates exist)
        cleaned = cleaned.drop_duplicates(subset=["session_date"], keep="last")

        # 2. Chronological sort
        cleaned = cleaned.sort_values("session_date", ascending=True).reset_index(drop=True)

        # 3. Mathematical OHLC envelope & quote integrity sanitizer
        cleaned, dropped_count = validate_ohlc_integrity(cleaned, drop_invalid=True)
        if dropped_count > 0:
            logger.warning(
                f"Sanitized and discarded {dropped_count} invalid OHLC quote(s) for exchange {clean_exchange}."
            )
        if cleaned.empty:
            return cleaned, []

        # 4. Exchange Calendar Cross-Reference
        # Identify if any observed dates fall on known non-trading days or holidays
        calendar = get_exchange_calendar(clean_exchange)
        min_date = cleaned["session_date"].iloc[0]
        max_date = cleaned["session_date"].iloc[-1]

        # Get all official exchange sessions within the observed window
        try:
            official_sessions = [
                dt.strftime("%Y-%m-%d")
                for dt in calendar.sessions_in_range(min_date, max_date)
            ]
        except Exception as exc:
            logger.warning(
                f"Calendar session range check skipped for {clean_exchange} ({min_date}..{max_date}): {exc}"
            )
            return cleaned, []

        observed_set = set(cleaned["session_date"])
        missing_sessions = [s for s in official_sessions if s not in observed_set]

        return cleaned, missing_sessions

    def sync_stock(
        self,
        ticker: str,
        exchange: str,
        start_date: str,
        end_date: str,
        company_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch, validate, audit-log, and persist historical data and corporate actions."""
        clean_ticker, clean_exchange, clean_start, clean_end = self.validate_inputs(
            ticker, exchange, start_date, end_date
        )
        cfg = SUPPORTED_EXCHANGES[clean_exchange]

        # 1. Register or update stock metadata
        upsert_stock(
            ticker=clean_ticker,
            exchange=clean_exchange,
            company_name=company_name or clean_ticker,
            currency=cfg.currency,
            timezone=cfg.timezone,
            db_path=self.db_path,
        )

        # 2. Fetch raw historical OHLCV data
        raw_df, raw_payload = self.provider.fetch_historical_data(
            ticker=clean_ticker,
            exchange=clean_exchange,
            start_date=clean_start,
            end_date=clean_end,
        )

        # 3. Save raw payload for audit and reproducibility
        save_raw_payload(
            ticker=clean_ticker,
            provider=self.provider.name,
            payload=raw_payload,
            period_start=clean_start,
            period_end=clean_end,
            db_path=self.db_path,
        )

        if raw_df.empty:
            return {
                "ticker": clean_ticker,
                "exchange": clean_exchange,
                "status": "NO_DATA",
                "sessions_synced": 0,
                "missing_calendar_sessions": [],
            }

        # 4. Clean, validate, and verify calendar alignment
        cleaned_df, missing_calendar_sessions = self.clean_and_validate_data(
            raw_df, clean_exchange
        )

        if cleaned_df.empty:
            return {
                "ticker": clean_ticker,
                "exchange": clean_exchange,
                "status": "NO_DATA",
                "sessions_synced": 0,
                "missing_calendar_sessions": [],
            }

        # 5. Persist cleaned observations to SQLite
        saved_count = save_observations(cleaned_df, db_path=self.db_path)

        # 6. Fetch and store corporate actions (dividends and splits) defensively
        actions_saved = 0
        try:
            corporate_actions_df = self.provider.fetch_corporate_actions(
                ticker=clean_ticker, exchange=clean_exchange
            )
            actions_saved = save_corporate_actions(
                ticker=clean_ticker, actions_df=corporate_actions_df, db_path=self.db_path
            )
        except Exception as exc:
            logger.warning(
                f"Corporate actions sync failed for {clean_ticker} ({clean_exchange}); continuing with OHLCV sync: {exc}"
            )

        return {
            "ticker": clean_ticker,
            "exchange": clean_exchange,
            "status": "SUCCESS",
            "sessions_synced": saved_count,
            "corporate_actions_synced": actions_saved,
            "first_session": cleaned_df["session_date"].iloc[0],
            "last_session": cleaned_df["session_date"].iloc[-1],
            "missing_calendar_sessions_count": len(missing_calendar_sessions),
            "missing_calendar_sessions": missing_calendar_sessions,
            "provider": self.provider.name,
        }



