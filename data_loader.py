"""Market Data Processing & Feature Engineering Engine.

This module provides utility functions and classes to load, clean,
and calculate basic technical indicators from local SQLite market snapshots.
"""

import logging
import os
import sqlite3
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

# Configure logging format for standard data pipeline inspection
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger("MarketDataLoader")


class MarketDataLoader:
  """DataLoader class to interface with local SQLite database snapshots

  handling orderbook depths, klines, and public trade execution logs.
  """

  def __init__(self, db_path: str):
    self.db_path = db_path
    if not os.path.exists(self.db_path):
      logger.warning(
          f"Target database file '{self.db_path}' not found on disk."
      )

  def _get_connection(self) -> Optional[sqlite3.Connection]:
    """Establish connection to local sqlite storage."""
    try:
      conn = sqlite3.connect(self.db_path)
      return conn
    except sqlite3.Error as e:
      logger.error(f"Failed to connect to database {self.db_path}: {e}")
      return None

  def fetch_raw_table(
      self, table_name: str, limit: Optional[int] = 1000
  ) -> pd.DataFrame:
    """Load raw tabular data from specified SQLite table."""
    conn = self._get_connection()
    if conn is None:
      return pd.DataFrame()

    query = f"SELECT * FROM {table_name}"
    if limit is not None and limit > 0:
      query += f" LIMIT {limit}"

    try:
      logger.info(f"Querying table '{table_name}' from {self.db_path}...")
      df = pd.read_sql_query(query, conn)
      logger.info(f"Successfully retrieved {len(df)} rows.")
      return df
    except Exception as e:
      logger.error(
          f"Error executing query on table '{table_name}': {e}. Returning empty"
          " DataFrame."
      )
      return pd.DataFrame()
    finally:
      conn.close()

  def list_tables(self) -> List[str]:
    """Inspect and return all available table names in the sqlite database."""
    conn = self._get_connection()
    if conn is None:
      return []

    try:
      cursor = conn.cursor()
      cursor.execute(
          "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE"
          " 'sqlite_%';"
      )
      tables = [row[0] for row in cursor.fetchall()]
      return tables
    except Exception as e:
      logger.error(f"Failed to fetch table list from database: {e}")
      return []
    finally:
      conn.close()


class DataProcessor:
  """Processing and transformation suite for market depth and execution features."""

  @staticmethod
  def clean_depth_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and structure market depth orderbook snapshots."""
    if df.empty:
      return df

    # Standardize column naming if necessary
    df.columns = [col.lower().strip() for col in df.columns]

    # Handle missing or invalid numerical values
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0.0)

    # Calculate bid-ask spread metrics if price levels are present
    if "ask_price_0" in df.columns and "bid_price_0" in df.columns:
      df["mid_price"] = (df["ask_price_0"] + df["bid_price_0"]) / 2.0
      df["spread"] = df["ask_price_0"] - df["bid_price_0"]
      df["relative_spread"] = df["spread"] / df["mid_price"]

    return df

  @staticmethod
  def compute_moving_averages(
      df: pd.DataFrame,
      column: str = "close",
      windows: Tuple[int, ...] = (5, 10, 20),
  ) -> pd.DataFrame:
    """Calculate Simple Moving Averages (SMA) for price trends."""
    if df.empty or column not in df.columns:
      return df

    for window in windows:
      ma_col_name = f"{column}_sma_{window}"
      df[ma_col_name] = df[column].rolling(window=window).mean()

    return df

  @staticmethod
  def generate_market_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Generate summary statistics for quantitative feature inspection."""
    if df.empty:
      return {}

    summary = {
        "total_records": float(len(df)),
        "memory_usage_kb": float(df.memory_usage(deep=True).sum() / 1024.0),
    }

    if "volume" in df.columns:
      summary["total_volume"] = float(df["volume"].sum())
      summary["mean_volume"] = float(df["volume"].mean())

    if "close" in df.columns:
      summary["last_close"] = float(df["close"].iloc[-1])
      summary["volatility"] = float(df["close"].std())

    return summary


def run_pipeline(db_file: str):
  """Run full analysis pipeline over a single database file."""
  logger.info(f"=== Starting Pipeline for [{db_file}] ===")
  loader = MarketDataLoader(db_file)

  # Step 1: List and inspect available tables
  tables = loader.list_tables()
  logger.info(f"Found tables: {tables}")

  if not tables:
    logger.warning(
        f"No functional tables found in {db_file}. File might be encrypted or"
        " malformed binary payload."
    )
    return

  # Step 2: Read sample records from primary table
  target_table = tables[0]
  df_raw = loader.fetch_raw_table(target_table, limit=500)

  if df_raw.empty:
    logger.warning("Empty DataFrame returned. Skipping processing stages.")
    return

  # Step 3: Transform and clean features
  df_clean = DataProcessor.clean_depth_data(df_raw)

  # Step 4: Add moving averages if price column exists
  if "price" in df_clean.columns:
    df_clean = DataProcessor.compute_moving_averages(
        df_clean, column="price"
    )
  elif "close" in df_clean.columns:
    df_clean = DataProcessor.compute_moving_averages(
        df_clean, column="close"
    )

  # Step 5: Output summary statistics
  stats = DataProcessor.generate_market_summary(df_clean)
  print("\n--- Pipeline Summary Results ---")
  for key, val in stats.items():
    print(f"{key:20s}: {val:.4f}")
  print("--------------------------------\n")


if __name__ == "__main__":
  # Candidate market database files for feature extraction
  database_candidates = [
      "depth5-202601.db",
      "depth5-202602.db",
      "depth5-202603.db",
  ]

  print("**************************************************")
  print(" Quantitative Market Data Preprocessing Tool     ")
  print("**************************************************\n")

  for db in database_candidates:
    run_pipeline(db)

  print("Pipeline execution cycle completed.")