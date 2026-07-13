# Clean maker-vs-taker contrast, MAKER-AT-BID side (HANDOFF §7 #1).
# Uses the *identical* entry gate as polymarket_btc_5m_month_taker.py but posts a
# passive GTC limit at the current best bid instead of a marketable IOC at the ask,
# so the only difference from the taker run is execution style. Runs on the already
# cached April 2026 BTC 5m month sample, so no new download is required.
# Distributed under the GNU Lesser General Public License Version 3.0 or later.
# See the repository NOTICE file for provenance and licensing scope.

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

if __package__ in {None, ""}:
    from _script_helpers import ensure_repo_root
else:
    from ._script_helpers import ensure_repo_root

ensure_repo_root(__file__)


# Same month sample as polymarket_btc_5m_month_taker.py
MONTH_START = datetime(2026, 4, 1, tzinfo=UTC)
NUM_DAYS = 30
DAILY_BLOCK_HOUR = 18
WINDOWS_PER_DAY = 3
WINDOW_SIZE = timedelta(minutes=5)
ACTIVATION_SECONDS_BEFORE_CLOSE = 60
INITIAL_CASH = 1_000.0


def _utc_iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _btc_5m_windows() -> tuple[tuple[str, datetime, datetime], ...]:
    windows: list[tuple[str, datetime, datetime]] = []
    for day in range(NUM_DAYS):
        block_start = MONTH_START + timedelta(days=day, hours=DAILY_BLOCK_HOUR)
        for w in range(WINDOWS_PER_DAY):
            start = block_start + (w * WINDOW_SIZE)
            windows.append((f"btc-updown-5m-{int(start.timestamp())}", start, start + WINDOW_SIZE))
    return tuple(windows)


def _btc_5m_replays():  # type: ignore[no-untyped-def]
    from prediction_market_extensions.backtesting._replay_specs import BookReplay

    return tuple(
        BookReplay(
            market_slug=slug,
            token_index=token_index,
            start_time=_utc_iso(start_time),
            end_time=_utc_iso(end_time),
            metadata={
                "sim_label": f"{slug}-{'up' if token_index == 0 else 'down'}",
                "activation_start_time_ns": int(
                    (end_time - timedelta(seconds=ACTIVATION_SECONDS_BEFORE_CLOSE)).timestamp()
                    * 1_000_000_000
                ),
                "market_close_time_ns": int(end_time.timestamp() * 1_000_000_000),
            },
        )
        for slug, start_time, end_time in _btc_5m_windows()
        for token_index in (0, 1)
    )


def run() -> None:
    from dotenv import load_dotenv

    from _realism_check import realism_report
    from prediction_market_extensions.backtesting._execution_config import (
        ExecutionModelConfig,
        StaticLatencyConfig,
    )
    from prediction_market_extensions.backtesting._experiments import (
        build_replay_experiment,
        run_experiment,
    )
    from prediction_market_extensions.backtesting._prediction_market_backtest import (
        MarketReportConfig,
    )
    from prediction_market_extensions.backtesting._prediction_market_runner import (
        MarketDataConfig,
    )
    from prediction_market_extensions.backtesting._timing_harness import timing_harness
    from prediction_market_extensions.backtesting.data_sources import Book, PMXT, Polymarket

    load_dotenv()

    @timing_harness
    def _run() -> None:
        results = run_experiment(
            build_replay_experiment(
                name="polymarket_btc_5m_month_maker_at_bid",
                description="BTC 5m late-favorite hold, MAKER-AT-BID (passive GTC) — month sample",
                data=MarketDataConfig(
                    platform=Polymarket,
                    data_type=Book,
                    vendor=PMXT,
                    sources=(
                        "local:/Volumes/storage/pmxt_data",
                        "archive:r2v2.pmxt.dev",
                        "archive:r2.pmxt.dev",
                    ),
                ),
                replays=_btc_5m_replays(),
                strategy_configs=[
                    {
                        "strategy_path": "strategies:BookLateFavoriteMakerHoldStrategy",
                        "config_path": "strategies:BookLateFavoriteMakerHoldConfig",
                        # Identical gate to polymarket_btc_5m_month_taker.py.
                        "config": {
                            "trade_size": Decimal("5"),
                            "activation_start_time_ns": "__SIM_METADATA__:activation_start_time_ns",
                            "market_close_time_ns": "__SIM_METADATA__:market_close_time_ns",
                            "min_midpoint": 0.90,
                            "min_bid_price": 0.88,
                            "max_entry_price": 0.95,
                            "max_spread": 0.04,
                            "min_visible_size": 5.0,
                            "enable_cheap_no_entry": False,
                        },
                    }
                ],
                initial_cash=INITIAL_CASH,
                probability_window=256,
                min_book_events=25,
                min_price_range=0.0,
                execution=ExecutionModelConfig(
                    queue_position=True,
                    latency_model=StaticLatencyConfig(
                        base_latency_ms=75.0,
                        insert_latency_ms=10.0,
                        update_latency_ms=5.0,
                        cancel_latency_ms=5.0,
                    ),
                ),
                report=MarketReportConfig(
                    count_key="book_events",
                    count_label="Book Events",
                    pnl_label="PnL (pUSD)",
                    market_key="sim_label",
                    summary_report=True,
                    summary_report_path="output/polymarket_btc_5m_month_maker_at_bid_summary.html",
                    summary_plot_panels=(
                        "total_equity",
                        "equity",
                        "market_pnl",
                        "yes_price",
                        "allocation",
                        "total_drawdown",
                        "total_cash_equity",
                    ),
                ),
                empty_message="No BTC 5m month maker-at-bid sims met the book requirements.",
                return_summary_series=True,
            )
        )
        if isinstance(results, list):
            realism_report(results, label="maker-at-bid", initial_cash=INITIAL_CASH)

    _run()


if __name__ == "__main__":
    run()
