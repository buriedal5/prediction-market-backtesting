# Walk-forward template (HANDOFF §7 #3): the canonical pattern for judging any
# candidate strategy on data it was NOT tuned on.
#
# It runs the shipped parameter search with explicit, disjoint train and holdout
# windows. Parameters are selected on the TRAIN windows; the leaderboard then
# reports how the top configs score on the untouched HOLDOUT window. A strategy is
# only interesting if its holdout score survives — in-sample scores are always
# suspect (overfitting).
#
# Wired to BookMicropriceImbalanceStrategy (a strategy that actually trades) on the
# already-cached Ludvig Aberg market, 2026-04-05..04-07, so it needs NO download.
# The EMA optimizer (polymarket_book_ema_optimizer.py) is the same machinery but its
# strategy is broken (upstream issue #149), so copy THIS file for new edge tests.
#
# NOTE: the shipped search applies each window's time range to the shared
# base_replay(s), so it is a *time-split* walk-forward on a long-lived market. For
# short per-market slugs (e.g. BTC 5m), split by disjoint market SETS via
# base_replays instead of by time windows.
#
# Distributed under the GNU Lesser General Public License Version 3.0 or later.
# See the repository NOTICE file for provenance and licensing scope.

from __future__ import annotations

from decimal import Decimal

if __package__ in {None, ""}:
    from _script_helpers import ensure_repo_root
else:
    from ._script_helpers import ensure_repo_root

ensure_repo_root(__file__)

MARKET_SLUG = "will-ludvig-aberg-win-the-2026-masters-tournament"


def run() -> None:
    from prediction_market_extensions.backtesting._execution_config import (
        ExecutionModelConfig,
        StaticLatencyConfig,
    )
    from prediction_market_extensions.backtesting._experiments import (
        ParameterSearchExperiment,
        run_experiment,
    )
    from prediction_market_extensions.backtesting._prediction_market_runner import (
        MarketDataConfig,
    )
    from prediction_market_extensions.backtesting._replay_specs import BookReplay
    from prediction_market_extensions.backtesting._timing_harness import timing_harness
    from prediction_market_extensions.backtesting.data_sources import Book, PMXT, Polymarket
    from prediction_market_extensions.backtesting.optimizers import (
        ParameterSearchConfig,
        ParameterSearchWindow,
    )

    @timing_harness
    def _run() -> None:
        run_experiment(
            ParameterSearchExperiment(
                name="polymarket_walk_forward_template",
                description=(
                    "Walk-forward template: microprice imbalance with disjoint train/holdout "
                    "time windows on cached PMXT L2 data"
                ),
                parameter_search=ParameterSearchConfig(
                    name="polymarket_walk_forward_template",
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
                    base_replay=BookReplay(
                        market_slug=MARKET_SLUG,
                        token_index=0,
                    ),
                    strategy_spec={
                        "strategy_path": "strategies:BookMicropriceImbalanceStrategy",
                        "config_path": "strategies:BookMicropriceImbalanceConfig",
                        "config": {
                            "trade_size": Decimal(5),
                            "depth_levels": 3,
                            "max_entry_price": 0.99,
                            "max_expected_slippage": 0.02,
                            "min_holding_updates": 0,
                            "reentry_cooldown_updates": 0,
                            # --- searched parameters ---
                            "entry_imbalance": "__SEARCH__:entry_imbalance",
                            "exit_imbalance": "__SEARCH__:exit_imbalance",
                            "max_spread": "__SEARCH__:max_spread",
                            "take_profit": "__SEARCH__:take_profit",
                            "stop_loss": "__SEARCH__:stop_loss",
                        },
                    },
                    parameter_grid={
                        "entry_imbalance": (0.55, 0.60, 0.65),
                        "exit_imbalance": (0.48, 0.50),
                        "max_spread": (0.04, 0.06),
                        "take_profit": (0.01, 0.02),
                        "stop_loss": (0.015, 0.025),
                    },
                    # Parameters are chosen on these windows only.
                    train_windows=(
                        ParameterSearchWindow(
                            name="train-2026-04-05",
                            start_time="2026-04-05T00:00:00Z",
                            end_time="2026-04-05T23:59:59Z",
                        ),
                        ParameterSearchWindow(
                            name="train-2026-04-06",
                            start_time="2026-04-06T00:00:00Z",
                            end_time="2026-04-06T23:59:59Z",
                        ),
                    ),
                    # Untouched during selection; the true test of an edge.
                    holdout_windows=(
                        ParameterSearchWindow(
                            name="holdout-2026-04-07",
                            start_time="2026-04-07T00:00:00Z",
                            end_time="2026-04-07T23:59:59Z",
                        ),
                    ),
                    max_trials=12,
                    random_seed=7,
                    holdout_top_k=5,
                    initial_cash=100.0,
                    probability_window=30,
                    min_book_events=500,
                    min_price_range=0.005,
                    min_fills_per_window=1,
                    execution=ExecutionModelConfig(
                        queue_position=True,
                        latency_model=StaticLatencyConfig(
                            base_latency_ms=75.0,
                            insert_latency_ms=10.0,
                            update_latency_ms=5.0,
                            cancel_latency_ms=5.0,
                        ),
                    ),
                ),
            )
        )

    _run()


if __name__ == "__main__":
    run()
