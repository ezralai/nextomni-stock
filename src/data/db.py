"""Database management and SQLite storage layer for NextOmni Stock.

Implements idempotent schema creation, stock metadata tracking,
time-series observation storage, and raw payload audit records.
"""

import json
import numbers
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pandas as pd

from src.config import (
    DATABASE_PATH,
    STATUS_AWAITING_ACTUAL,
    STATUS_EVALUATED,
    STATUS_FAILED,
    STATUS_PENDING,
)
from src.security.audit import (
    compute_evaluation_audit_hash,
    compute_prediction_audit_hash,
    verify_evaluation_hash,
    verify_prediction_hash,
)
from src.security.validators import (
    SecurityValidationError,
    assert_finite_number,
    validate_model_filepath,
    validate_session_date,
)

VALID_PREDICTION_STATUSES = {
    STATUS_PENDING,
    STATUS_AWAITING_ACTUAL,
    STATUS_EVALUATED,
    STATUS_FAILED,
}


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Return a connection to the SQLite database with WAL mode and foreign keys enabled."""
    path = Path(db_path) if db_path else DATABASE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize the NextOmni Stock relational schema if it does not exist."""
    conn = get_connection(db_path)
    try:
        with conn:
            # 1. Stocks metadata table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stocks (
                    ticker TEXT PRIMARY KEY,
                    exchange TEXT NOT NULL,
                    company_name TEXT,
                    currency TEXT NOT NULL,
                    timezone TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

            # 2. Market observations table (Chronological historical & recent prices)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS market_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    adj_close REAL NOT NULL,
                    volume INTEGER NOT NULL,
                    data_status TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    retrieved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticker) REFERENCES stocks (ticker) ON DELETE CASCADE,
                    UNIQUE (ticker, session_date)
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_obs_ticker_date ON market_observations(ticker, session_date);"
            )

            # 3. Raw provider payloads table (Preserves unadjusted raw responses separately)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS raw_provider_payloads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    period_start TEXT,
                    period_end TEXT,
                    payload_json TEXT NOT NULL,
                    retrieved_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_raw_payloads_retrieved ON raw_provider_payloads(retrieved_at);"
            )

            # 4. Corporate actions table (Dividends and Stock Splits)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS corporate_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    action_date TEXT NOT NULL,
                    value REAL NOT NULL,
                    recorded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticker) REFERENCES stocks (ticker) ON DELETE CASCADE,
                    UNIQUE (ticker, action_type, action_date)
                );
                """
            )

            # 5. Immutable predictions table
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id TEXT PRIMARY KEY,
                    ticker TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    forecast_origin_timestamp TIMESTAMP NOT NULL,
                    forecast_origin_session TEXT NOT NULL,
                    origin_price REAL NOT NULL,
                    horizon_type TEXT NOT NULL,
                    horizon_sessions INTEGER NOT NULL,
                    target_session_date TEXT NOT NULL,
                    predicted_price REAL NOT NULL,
                    lower_bound REAL,
                    upper_bound REAL,
                    confidence_level REAL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    adjustment_convention TEXT NOT NULL,
                    reproducibility_ref TEXT,
                    audit_hash TEXT,
                    status TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (ticker) REFERENCES stocks (ticker) ON DELETE CASCADE
                );
                """
            )
            for ddl in (
                "ALTER TABLE predictions ADD COLUMN lower_bound REAL;",
                "ALTER TABLE predictions ADD COLUMN upper_bound REAL;",
                "ALTER TABLE predictions ADD COLUMN confidence_level REAL;",
                "ALTER TABLE predictions ADD COLUMN audit_hash TEXT;",
            ):
                try:
                    conn.execute(ddl)
                except sqlite3.OperationalError:
                    pass

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pred_status_target ON predictions(status, target_session_date);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pred_ticker_horizon ON predictions(ticker, horizon_type);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pred_status_created ON predictions(status, created_at);"
            )

            # 6. Prediction evaluations table (Stores reconciliation with actual market prices)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_evaluations (
                    evaluation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id TEXT NOT NULL UNIQUE,
                    actual_price REAL NOT NULL,
                    actual_source TEXT NOT NULL,
                    actual_observed_at TIMESTAMP NOT NULL,
                    absolute_error REAL NOT NULL,
                    percentage_error REAL NOT NULL,
                    actual_direction INTEGER NOT NULL,
                    predicted_direction INTEGER NOT NULL,
                    direction_correct BOOLEAN NOT NULL,
                    audit_hash TEXT,
                    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prediction_id) REFERENCES predictions (prediction_id) ON DELETE CASCADE
                );
                """
            )
            try:
                conn.execute("ALTER TABLE prediction_evaluations ADD COLUMN audit_hash TEXT;")
            except sqlite3.OperationalError:
                pass
    finally:
        conn.close()



def upsert_stock(
    ticker: str,
    exchange: str,
    company_name: str,
    currency: str,
    timezone: str,
    db_path: Optional[Path] = None,
) -> None:
    """Insert or update stock metadata."""
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO stocks (ticker, exchange, company_name, currency, timezone)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    exchange=excluded.exchange,
                    company_name=excluded.company_name,
                    currency=excluded.currency,
                    timezone=excluded.timezone;
                """,
                (ticker, exchange, company_name, currency, timezone),
            )
    finally:
        conn.close()


def get_all_stocks(
    exchange: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Retrieve registered stocks with optional exchange filter.

    Uses 100% parameter-bound queries (?).
    """
    conn = get_connection(db_path)
    try:
        if exchange:
            query = (
                "SELECT ticker, exchange, company_name, currency, timezone "
                "FROM stocks WHERE exchange = ? ORDER BY ticker ASC;"
            )
            df = pd.read_sql_query(query, conn, params=[exchange])
        else:
            query = (
                "SELECT ticker, exchange, company_name, currency, timezone "
                "FROM stocks ORDER BY ticker ASC;"
            )
            df = pd.read_sql_query(query, conn)
        return df
    finally:
        conn.close()


def get_stocks_with_observation_stats(
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Retrieve all registered stocks with observation counts and date ranges in a single SQL query.

    Replaces N+1 per-stock queries with a single LEFT JOIN ... GROUP BY aggregation.
    """
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                s.ticker,
                s.exchange,
                s.currency,
                COUNT(m.id) AS session_count,
                MIN(m.session_date) AS min_date,
                MAX(m.session_date) AS max_date
            FROM stocks s
            LEFT JOIN market_observations m ON m.ticker = s.ticker
            GROUP BY s.ticker, s.exchange, s.currency
            ORDER BY s.rowid ASC;
            """
        ).fetchall()
        return [
            {
                "ticker": row["ticker"],
                "exchange": row["exchange"],
                "currency": row["currency"],
                "session_count": int(row["session_count"] or 0),
                "min_date": row["min_date"] or "N/A",
                "max_date": row["max_date"] or "N/A",
            }
            for row in rows
        ]
    finally:
        conn.close()


def save_observations(
    df: pd.DataFrame,
    db_path: Optional[Path] = None,
) -> int:
    """Idempotently insert or update market observations in SQLite.

    Returns the number of rows inserted/updated.
    """
    if df.empty:
        return 0

    required_cols = [
        "ticker",
        "exchange",
        "session_date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "data_status",
        "provider",
    ]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column in observations DataFrame: '{col}'")

    records: List[tuple] = []
    for ticker, exchange, session_date, open_p, high_p, low_p, close_p, adj_close_p, volume, data_status, provider in zip(
        df["ticker"],
        df["exchange"],
        df["session_date"],
        df["open"],
        df["high"],
        df["low"],
        df["close"],
        df["adj_close"],
        df["volume"],
        df["data_status"],
        df["provider"],
    ):
        o_val = assert_finite_number(open_p, "open")
        h_val = assert_finite_number(high_p, "high")
        l_val = assert_finite_number(low_p, "low")
        c_val = assert_finite_number(close_p, "close")
        ac_val = assert_finite_number(adj_close_p, "adj_close")
        if min(o_val, h_val, l_val, c_val, ac_val) <= 0.0:
            raise SecurityValidationError(
                f"Observation prices must be strictly positive for {ticker} on {session_date}."
            )
        v_val = assert_finite_number(volume, "volume")
        if v_val < 0.0:
            raise SecurityValidationError(
                f"Observation volume must be non-negative for {ticker} on {session_date}, got {v_val}."
            )
        records.append(
            (
                str(ticker),
                str(exchange),
                str(session_date),
                o_val,
                h_val,
                l_val,
                c_val,
                ac_val,
                int(v_val),
                str(data_status),
                str(provider),
            )
        )

    conn = get_connection(db_path)
    try:
        with conn:
            conn.executemany(
                """
                INSERT INTO market_observations (
                    ticker, exchange, session_date, open, high, low, close, adj_close, volume, data_status, provider
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ticker, session_date) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    adj_close=excluded.adj_close,
                    volume=excluded.volume,
                    data_status=excluded.data_status,
                    provider=excluded.provider,
                    retrieved_at=CURRENT_TIMESTAMP;
                """,
                records,
            )
    finally:
        conn.close()
    return len(records)


def get_observations(
    ticker: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Retrieve chronologically ordered market observations for a ticker."""
    clean_start = validate_session_date(start_date) if start_date else None
    clean_end = validate_session_date(end_date) if end_date else None
    if clean_start and clean_end and clean_start > clean_end:
        raise ValueError(f"start_date ({clean_start}) cannot be after end_date ({clean_end}).")

    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM market_observations WHERE ticker = ?"
        params: List[Any] = [ticker]

        if clean_start:
            query += " AND session_date >= ?"
            params.append(clean_start)
        if clean_end:
            query += " AND session_date <= ?"
            params.append(clean_end)

        query += " ORDER BY session_date ASC;"

        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert dictionary keys and non-primitives to serializable types."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(item) for item in obj]
    elif hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def save_raw_payload(
    ticker: str,
    provider: str,
    payload: Dict[str, Any],
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Store raw provider payload as JSON for auditing and reproducibility."""
    sanitized = _sanitize_for_json(payload)
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO raw_provider_payloads (
                    ticker, provider, period_start, period_end, payload_json
                ) VALUES (?, ?, ?, ?, ?);
                """,
                (
                    ticker,
                    provider,
                    period_start,
                    period_end,
                    json.dumps(sanitized, default=str),
                ),
            )
    finally:
        conn.close()


def prune_raw_payloads(
    retention_days: int = 90,
    db_path: Optional[Path] = None,
) -> int:
    """Safely prune raw provider payload JSON blobs older than retention_days.

    Strictly preserves market observations, predictions, and evaluation audit records.
    Uses parameterized SQL to guard against SQL injection.

    Args:
        retention_days: Maximum age of payload records in days (must be >= 1).
        db_path: Optional custom path to SQLite database.

    Returns:
        Number of raw payload records deleted.
    """
    if isinstance(retention_days, bool) or not isinstance(retention_days, numbers.Integral):
        raise ValueError(f"retention_days must be an integer >= 1, got {retention_days!r}")
    retention_days = int(retention_days)
    if retention_days < 1:
        raise ValueError(f"retention_days must be >= 1, got {retention_days}")

    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute(
                """
                DELETE FROM raw_provider_payloads
                WHERE retrieved_at < datetime('now', ?);
                """,
                (f"-{int(retention_days)} days",),
            )
            deleted_count = cursor.rowcount
    finally:
        conn.close()
    return int(deleted_count)




def save_corporate_actions(
    ticker: str,
    actions_df: pd.DataFrame,
    db_path: Optional[Path] = None,
) -> int:
    """Store dividend and stock split corporate actions."""
    if actions_df.empty:
        return 0

    required_cols = {"action_type", "action_date", "value"}
    missing = sorted(required_cols - set(actions_df.columns))
    if missing:
        raise ValueError(f"Missing required column(s) in corporate_actions DataFrame: {missing}")

    records = [
        (
            str(ticker),
            str(action_type).upper(),
            str(action_date),
            assert_finite_number(value, "corporate_action.value"),
        )
        for action_type, action_date, value in zip(
            actions_df["action_type"],
            actions_df["action_date"],
            actions_df["value"],
        )
    ]

    conn = get_connection(db_path)
    try:
        with conn:
            conn.executemany(
                """
                INSERT INTO corporate_actions (ticker, action_type, action_date, value)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ticker, action_type, action_date) DO UPDATE SET
                    value=excluded.value;
                """,
                records,
            )
    finally:
        conn.close()
    return len(records)


def save_prediction(
    pred: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> str:
    """Store an immutable forecast prediction record."""
    origin_price = assert_finite_number(pred["origin_price"], "origin_price")
    predicted_price = assert_finite_number(pred["predicted_price"], "predicted_price")
    if origin_price <= 0.0 or predicted_price <= 0.0:
        raise SecurityValidationError("origin_price and predicted_price must be strictly positive.")
    raw_horizon = pred["horizon_sessions"]
    if isinstance(raw_horizon, bool) or not isinstance(raw_horizon, numbers.Integral) or int(raw_horizon) < 1:
        raise SecurityValidationError(f"horizon_sessions must be an integer >= 1, got {raw_horizon!r}.")
    horizon_sessions = int(raw_horizon)
    lower_bound = (
        assert_finite_number(pred["lower_bound"], "lower_bound")
        if pred.get("lower_bound") is not None
        else None
    )
    upper_bound = (
        assert_finite_number(pred["upper_bound"], "upper_bound")
        if pred.get("upper_bound") is not None
        else None
    )
    if lower_bound is not None and upper_bound is not None and lower_bound > upper_bound:
        raise SecurityValidationError(
            f"lower_bound ({lower_bound}) cannot exceed upper_bound ({upper_bound})."
        )
    confidence_level = (
        assert_finite_number(pred["confidence_level"], "confidence_level")
        if pred.get("confidence_level") is not None
        else None
    )
    if confidence_level is not None and not (0.0 < confidence_level < 1.0):
        raise SecurityValidationError(
            f"confidence_level must be strictly between 0 and 1, got {confidence_level}"
        )

    status = str(pred.get("status", "PENDING"))
    if status not in VALID_PREDICTION_STATUSES:
        raise SecurityValidationError(
            f"Invalid prediction status '{status}'. Must be one of {sorted(VALID_PREDICTION_STATUSES)}."
        )

    # Always compute authoritative SHA-256 audit hash from canonical record fields
    audit_hash = compute_prediction_audit_hash(pred)

    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, ticker, exchange, currency,
                    forecast_origin_timestamp, forecast_origin_session, origin_price,
                    horizon_type, horizon_sessions, target_session_date,
                    predicted_price, lower_bound, upper_bound, confidence_level,
                    model_name, model_version,
                    adjustment_convention, reproducibility_ref, audit_hash, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(pred["prediction_id"]),
                    str(pred["ticker"]),
                    str(pred["exchange"]),
                    str(pred["currency"]),
                    str(pred["forecast_origin_timestamp"]),
                    str(pred["forecast_origin_session"]),
                    origin_price,
                    str(pred["horizon_type"]),
                    horizon_sessions,
                    str(pred["target_session_date"]),
                    predicted_price,
                    lower_bound,
                    upper_bound,
                    confidence_level,
                    str(pred["model_name"]),
                    str(pred["model_version"]),
                    str(pred.get("adjustment_convention", "ADJUSTED_CLOSE")),
                    str(pred.get("reproducibility_ref", "")),
                    str(audit_hash),
                    status,
                ),
            )
    finally:
        conn.close()
    return str(pred["prediction_id"])


def get_predictions(
    status: Optional[str] = None,
    ticker: Optional[str] = None,
    horizon_type: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Retrieve predictions with optional status, ticker, and horizon filters."""
    conn = get_connection(db_path)
    try:
        query = """
            SELECT p.*, e.actual_price, e.absolute_error, e.percentage_error, e.direction_correct, e.evaluated_at
            FROM predictions p
            LEFT JOIN prediction_evaluations e ON p.prediction_id = e.prediction_id
            WHERE 1=1
        """
        params: List[Any] = []
        if status:
            if status not in VALID_PREDICTION_STATUSES:
                raise SecurityValidationError(
                    f"Invalid prediction status '{status}'. Must be one of {sorted(VALID_PREDICTION_STATUSES)}."
                )
            query += " AND p.status = ?"
            params.append(status)
        if ticker:
            query += " AND p.ticker = ?"
            params.append(ticker)
        if horizon_type:
            query += " AND p.horizon_type = ?"
            params.append(horizon_type)

        query += " ORDER BY p.created_at DESC;"
        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


def get_unresolved_predictions(
    db_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Retrieve only unresolved (PENDING or AWAITING_ACTUAL) predictions via indexed SQL filter."""
    conn = get_connection(db_path)
    try:
        query = """
            SELECT p.*
            FROM predictions p
            WHERE p.status IN (?, ?)
            ORDER BY p.target_session_date ASC, p.created_at ASC;
        """
        return pd.read_sql_query(query, conn, params=["PENDING", "AWAITING_ACTUAL"])
    finally:
        conn.close()


def update_prediction_status(
    prediction_id: str,
    new_status: str,
    db_path: Optional[Path] = None,
) -> None:
    """Update prediction lifecycle status while preserving immutability of EVALUATED records."""
    if new_status not in VALID_PREDICTION_STATUSES:
        raise SecurityValidationError(
            f"Invalid prediction status '{new_status}'. Must be one of {sorted(VALID_PREDICTION_STATUSES)}."
        )
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE predictions SET status = ? WHERE prediction_id = ? AND status != ?;",
                (new_status, prediction_id, STATUS_EVALUATED),
            )
    finally:
        conn.close()


def save_prediction_evaluation(
    eval_record: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> int:
    """Append-only, idempotent evaluation insert; once evaluated, records remain immutable."""
    actual_price = assert_finite_number(eval_record["actual_price"], "actual_price")
    absolute_error = assert_finite_number(eval_record["absolute_error"], "absolute_error")
    percentage_error = assert_finite_number(eval_record["percentage_error"], "percentage_error")
    if actual_price <= 0.0:
        raise SecurityValidationError(f"actual_price must be strictly positive, got {actual_price}.")
    if absolute_error < 0.0 or percentage_error < 0.0:
        raise SecurityValidationError("absolute_error and percentage_error must be non-negative.")
    raw_act_dir = eval_record["actual_direction"]
    raw_pred_dir = eval_record["predicted_direction"]
    if (
        isinstance(raw_act_dir, bool)
        or not isinstance(raw_act_dir, numbers.Integral)
        or int(raw_act_dir) not in {-1, 0, 1}
    ):
        raise SecurityValidationError(f"actual_direction must be in {{-1, 0, 1}}, got {raw_act_dir!r}.")
    if (
        isinstance(raw_pred_dir, bool)
        or not isinstance(raw_pred_dir, numbers.Integral)
        or int(raw_pred_dir) not in {-1, 0, 1}
    ):
        raise SecurityValidationError(f"predicted_direction must be in {{-1, 0, 1}}, got {raw_pred_dir!r}.")

    # Always compute authoritative SHA-256 audit hash from canonical evaluation fields
    audit_hash = compute_evaluation_audit_hash(eval_record)

    conn = get_connection(db_path)
    try:
        with conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO prediction_evaluations (
                    prediction_id, actual_price, actual_source,
                    actual_observed_at, absolute_error, percentage_error,
                    actual_direction, predicted_direction, direction_correct,
                    audit_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(eval_record["prediction_id"]),
                    actual_price,
                    str(eval_record["actual_source"]),
                    str(eval_record["actual_observed_at"]),
                    absolute_error,
                    percentage_error,
                    int(eval_record["actual_direction"]),
                    int(eval_record["predicted_direction"]),
                    bool(eval_record["direction_correct"]),
                    str(audit_hash),
                ),
            )
            inserted = int(cur.rowcount)
            # Ensure prediction status is marked EVALUATED
            conn.execute(
                "UPDATE predictions SET status = ? WHERE prediction_id = ?;",
                (STATUS_EVALUATED, str(eval_record["prediction_id"])),
            )
    finally:
        conn.close()
    return inserted


def verify_database_integrity(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Cryptographically verify the SHA-256 integrity of all predictions and evaluations at rest.

    Returns summary metrics and lists of any tampered record identifiers.
    """
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.cursor()

        cur.execute("SELECT * FROM predictions;")
        pred_rows = [dict(row) for row in cur.fetchall()]

        cur.execute("SELECT * FROM prediction_evaluations;")
        eval_rows = [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()

    tampered_predictions = []
    for row in pred_rows:
        expected = row.get("audit_hash")
        if not isinstance(expected, str) or not expected or not verify_prediction_hash(row, expected):
            tampered_predictions.append(row["prediction_id"])

    tampered_evaluations = []
    for row in eval_rows:
        expected = row.get("audit_hash")
        if not isinstance(expected, str) or not expected or not verify_evaluation_hash(row, expected):
            tampered_evaluations.append(row["prediction_id"])

    return {
        "predictions_audited": len(pred_rows),
        "predictions_valid": len(pred_rows) - len(tampered_predictions),
        "tampered_predictions": tampered_predictions,
        "evaluations_audited": len(eval_rows),
        "evaluations_valid": len(eval_rows) - len(tampered_evaluations),
        "tampered_evaluations": tampered_evaluations,
        "is_intact": (len(tampered_predictions) == 0 and len(tampered_evaluations) == 0),
    }


def backup_database(
    destination_path: Optional[Union[str, Path]] = None,
    db_path: Optional[Path] = None,
    base_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Create an atomic, non-blocking online SQLite backup snapshot and verify integrity.

    Uses SQLite's online backup API to ensure 100% consistency even under active WAL writes,
    then cryptographically validates the snapshot against tamper detection.

    Args:
        destination_path: Path to target backup file. If None, saves to data/backups/stock_system_YYYYMMDD_HHMMSS.db.
        db_path: Source database path.
        base_dir: Optional approved parent directory boundary for path-traversal containment.

    Returns:
        Path to the verified backup file.
    """
    from datetime import datetime

    source_path = Path(db_path) if db_path else DATABASE_PATH
    init_db(source_path)

    if destination_path is None:
        backup_dir = source_path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_path = backup_dir / f"stock_system_backup_{timestamp_str}.db"
    else:
        target_path = validate_model_filepath(destination_path, base_dir=base_dir)
        target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.resolve() == source_path.resolve():
        raise ValueError(f"Backup destination cannot overwrite the active source database: {target_path}")

    src_conn = get_connection(source_path)
    try:
        dst_conn = sqlite3.connect(str(target_path))
        try:
            with dst_conn:
                src_conn.backup(dst_conn, pages=250)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    # Cryptographically verify the backup snapshot
    audit_report = verify_database_integrity(target_path)
    if not audit_report["is_intact"]:
        raise RuntimeError(
            f"Backup verification failed: snapshot at {target_path} failed cryptographic integrity checks."
        )

    return target_path


def vacuum_database(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Execute SQLite integrity checks and VACUUM to defragment B-trees and reclaim disk pages.

    1. Checks initial database file size.
    2. Runs PRAGMA foreign_key_check to ensure referential integrity.
    3. Runs PRAGMA integrity_check to verify page allocation and B-tree consistency.
    4. Executes VACUUM to reclaim deleted page space and compact storage.
    5. Returns a structured report with bytes reclaimed and verification status.

    Args:
        db_path: Path to target database file.

    Returns:
        Dict[str, Any]: Status, initial size, final size, bytes reclaimed, and integrity reports.
    """
    path = Path(db_path) if db_path else DATABASE_PATH
    if not path.exists():
        init_db(path)

    size_before = path.stat().st_size

    conn = get_connection(path)
    try:
        # Check foreign keys
        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise RuntimeError(f"Database foreign key check failed with {len(fk_violations)} violation(s).")

        # Check structural integrity
        integrity_rows = conn.execute("PRAGMA integrity_check;").fetchall()
        integrity_status = [row[0] for row in integrity_rows]
        if integrity_status != ["ok"]:
            raise RuntimeError(f"Database integrity check failed: {integrity_status}")

        # Reclaim free pages and defragment
        conn.execute("VACUUM;")
    finally:
        conn.close()

    size_after = path.stat().st_size
    reclaimed = max(0, size_before - size_after)

    return {
        "status": "success",
        "db_path": str(path),
        "size_before_bytes": size_before,
        "size_after_bytes": size_after,
        "bytes_reclaimed": reclaimed,
        "integrity": "ok",
        "foreign_keys": "ok",
    }



