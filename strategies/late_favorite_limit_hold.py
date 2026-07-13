# Derived from NautilusTrader prediction-market example code.
# Distributed under the GNU Lesser General Public License Version 3.0 or later.
# Modified in this repository on 2026-03-11 and 2026-03-16.
# See the repository NOTICE file for provenance and licensing scope.

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.model.enums import BookType, OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import StrategyConfig

from strategies._validation import (
    require_finite_nonnegative_float,
    require_positive_decimal,
    require_probability,
)
from strategies.core import LongOnlyPredictionMarketStrategy


def _validate_late_favorite_config(
    *,
    trade_size: Decimal,
    entry_price: float,
    activation_start_time_ns: int,
    market_close_time_ns: int,
) -> None:
    if trade_size <= 0:
        raise ValueError(f"trade_size must be > 0, got {trade_size}")
    if not 0.0 <= float(entry_price) <= 1.0:
        raise ValueError(f"entry_price must be in [0.0, 1.0], got {entry_price}")
    if int(activation_start_time_ns) < 0:
        raise ValueError(f"activation_start_time_ns must be >= 0, got {activation_start_time_ns}")
    if int(market_close_time_ns) < 0:
        raise ValueError(f"market_close_time_ns must be >= 0, got {market_close_time_ns}")
    if (
        int(activation_start_time_ns) > 0
        and int(market_close_time_ns) > 0
        and int(activation_start_time_ns) > int(market_close_time_ns)
    ):
        raise ValueError(
            "activation_start_time_ns must be <= market_close_time_ns when both are set"
        )


class BookLateFavoriteLimitHoldConfig(StrategyConfig, frozen=True):  # type: ignore[call-arg]
    instrument_id: InstrumentId
    trade_size: Decimal = Decimal(25)
    activation_start_time_ns: int = 0
    market_close_time_ns: int = 0
    entry_price: float = 0.90

    def __post_init__(self) -> None:
        _validate_late_favorite_config(
            trade_size=self.trade_size,
            entry_price=self.entry_price,
            activation_start_time_ns=self.activation_start_time_ns,
            market_close_time_ns=self.market_close_time_ns,
        )


class _LateFavoriteLimitHoldBase(LongOnlyPredictionMarketStrategy):
    """
    Submit one limit buy once a late-game favorite reaches the entry threshold.

    This strategy is intended for resolved-market backtests which mark any
    remaining position to settlement after the backtest completes.
    """

    def __init__(self, config: BookLateFavoriteLimitHoldConfig) -> None:
        super().__init__(config)
        self._entered_once = False

    def _on_price(
        self,
        *,
        signal_price: float,
        order_price: float,
        ts_event_ns: int,
        visible_size: float | None = None,
        exit_visible_size: float | None = None,
    ) -> None:
        self._remember_market_context(
            entry_reference_price=order_price,
            entry_visible_size=visible_size,
            exit_visible_size=exit_visible_size,
        )
        if self._pending or self._in_position() or self._entered_once:
            return

        if int(self.config.activation_start_time_ns) > 0 and ts_event_ns < int(
            self.config.activation_start_time_ns
        ):
            return
        if int(self.config.market_close_time_ns) > 0 and ts_event_ns > int(
            self.config.market_close_time_ns
        ):
            return

        if signal_price < float(self.config.entry_price):
            return

        assert self._instrument is not None
        quantity = self._entry_quantity(reference_price=order_price, visible_size=visible_size)
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=self._instrument.make_price(order_price),
            time_in_force=TimeInForce.GTC,
        )
        self.submit_order(order)
        self._pending = True

    def on_order_filled(self, event) -> None:  # type: ignore[no-untyped-def]
        super().on_order_filled(event)
        if event.order_side == OrderSide.BUY:
            self._entered_once = True

    def on_order_expired(self, event) -> None:  # type: ignore[no-untyped-def]
        super().on_order_expired(event)

    def on_order_accepted(self, event) -> None:  # type: ignore[no-untyped-def]
        self._pending = False
        self._entered_once = True

    def on_stop(self) -> None:
        # Leave filled positions open so the runner can mark them to settlement.
        self.cancel_all_orders(self.config.instrument_id)

    def on_reset(self) -> None:
        super().on_reset()
        self._entered_once = False


class BookLateFavoriteLimitHoldStrategy(_LateFavoriteLimitHoldBase):
    def _subscribe(self) -> None:
        self.subscribe_order_book_deltas(
            instrument_id=self.config.instrument_id,
            book_type=BookType.L2_MBP,
        )

    def on_order_book(self, order_book) -> None:  # type: ignore[no-untyped-def]
        bid = order_book.best_bid_price()
        ask = order_book.best_ask_price()
        if bid is None or ask is None:
            return
        mid = (float(bid) + float(ask)) / 2.0
        ask_size = order_book.best_ask_size()
        self._on_price(
            signal_price=mid,
            order_price=float(ask),
            ts_event_ns=int(order_book.ts_event),
            visible_size=float(ask_size) if ask_size is not None else None,
        )


def _late_favorite_signal(
    *,
    config,  # type: ignore[no-untyped-def]
    bid: float,
    ask: float,
    midpoint: float,
    spread: float,
    ask_size: float | None,
) -> bool:
    """
    Shared late-favorite entry gate.

    Returns ``True`` when the current top-of-book satisfies the favorite (or
    optional cheap-complement) entry conditions. Both the taker and the
    maker-at-bid strategies call this so their *entry decision* is identical and
    only the *execution style* (marketable IOC at the ask vs passive GTC at the
    bid) differs. ``config`` must expose the ``min_midpoint``/``min_bid_price``/
    ``max_entry_price``/``max_spread``/``min_visible_size`` fields (plus the
    cheap-NO fields) shared by both hold configs.
    """
    if ask <= bid or spread <= 0.0:
        return False
    favorite_signal = (
        midpoint >= float(config.min_midpoint)
        and bid >= float(config.min_bid_price)
        and ask <= float(config.max_entry_price)
        and spread <= float(config.max_spread)
    )
    cheap_no_signal = (
        bool(config.enable_cheap_no_entry)
        and midpoint <= float(config.max_cheap_no_midpoint)
        and ask <= float(config.max_cheap_no_entry_price)
        and spread <= float(config.max_cheap_no_spread)
    )
    if not favorite_signal and not cheap_no_signal:
        return False
    if ask_size is None or ask_size < float(config.min_visible_size):
        return False
    return True


def _validate_late_favorite_hold_config(config) -> None:  # type: ignore[no-untyped-def]
    require_positive_decimal("trade_size", config.trade_size)
    require_probability("min_midpoint", config.min_midpoint)
    require_probability("min_bid_price", config.min_bid_price)
    require_probability("max_entry_price", config.max_entry_price)
    require_probability("max_spread", config.max_spread)
    require_probability("max_cheap_no_entry_price", config.max_cheap_no_entry_price)
    require_probability("max_cheap_no_midpoint", config.max_cheap_no_midpoint)
    require_probability("max_cheap_no_spread", config.max_cheap_no_spread)
    require_finite_nonnegative_float("min_visible_size", config.min_visible_size)
    if int(config.activation_start_time_ns) < 0:
        raise ValueError(
            f"activation_start_time_ns must be >= 0, got {config.activation_start_time_ns}"
        )
    if int(config.market_close_time_ns) < 0:
        raise ValueError(f"market_close_time_ns must be >= 0, got {config.market_close_time_ns}")
    if (
        int(config.activation_start_time_ns) > 0
        and int(config.market_close_time_ns) > 0
        and int(config.activation_start_time_ns) > int(config.market_close_time_ns)
    ):
        raise ValueError("activation_start_time_ns must be <= market_close_time_ns when both are set")


class BookLateFavoriteTakerHoldConfig(StrategyConfig, frozen=True):  # type: ignore[call-arg]
    instrument_id: InstrumentId
    trade_size: Decimal = Decimal(5)
    activation_start_time_ns: int = 0
    market_close_time_ns: int = 0
    min_midpoint: float = 0.90
    min_bid_price: float = 0.88
    max_entry_price: float = 0.99
    max_spread: float = 0.04
    min_visible_size: float = 5.0
    enable_cheap_no_entry: bool = False
    max_cheap_no_entry_price: float = 0.05
    max_cheap_no_midpoint: float = 0.10
    max_cheap_no_spread: float = 0.05

    def __post_init__(self) -> None:
        _validate_late_favorite_hold_config(self)


class BookLateFavoriteTakerHoldStrategy(LongOnlyPredictionMarketStrategy):
    """
    Buy a late-window favorite, optionally also taking cheap complementary tails.

    This is intentionally more conservative than ``BookLateFavoriteLimitHoldStrategy``:
    it requires the late book to show a high midpoint, high bid support, a bounded
    executable ask, enough visible ask size, and a bounded spread before submitting
    a marketable IOC favorite entry. If enabled, the cheap complementary path uses
    separate low-price and spread thresholds. Positions are left open for the binary
    settlement PnL policy instead of being force-exited at strategy stop.
    """

    def __init__(self, config: BookLateFavoriteTakerHoldConfig) -> None:
        super().__init__(config)
        self._entered_once = False

    def _subscribe(self) -> None:
        self.subscribe_order_book_deltas(
            instrument_id=self.config.instrument_id,
            book_type=BookType.L2_MBP,
        )

    def on_order_book(self, order_book) -> None:  # type: ignore[no-untyped-def]
        bid = order_book.best_bid_price()
        ask = order_book.best_ask_price()
        if bid is None or ask is None:
            return
        bid_float = float(bid)
        ask_float = float(ask)
        ask_size = order_book.best_ask_size()
        spread = ask_float - bid_float
        self._on_book_signal(
            bid=bid_float,
            ask=ask_float,
            midpoint=(bid_float + ask_float) / 2.0,
            spread=spread,
            ask_size=float(ask_size) if ask_size is not None else None,
            ts_event_ns=int(order_book.ts_event),
        )

    def _entry_window_is_open(self, ts_event_ns: int) -> bool:
        activation_start_ns = int(self.config.activation_start_time_ns)
        if activation_start_ns > 0 and ts_event_ns < activation_start_ns:
            return False

        market_close_ns = int(self.config.market_close_time_ns)
        if market_close_ns > 0 and ts_event_ns > market_close_ns:
            return False

        return True

    def _on_book_signal(
        self,
        *,
        bid: float,
        ask: float,
        midpoint: float,
        spread: float,
        ask_size: float | None,
        ts_event_ns: int,
    ) -> None:
        self._remember_market_context(
            entry_reference_price=ask,
            entry_visible_size=ask_size,
            exit_visible_size=None,
        )
        if self._pending or self._in_position() or self._entered_once:
            return
        if not self._entry_window_is_open(ts_event_ns):
            return
        if not _late_favorite_signal(
            config=self.config,
            bid=bid,
            ask=ask,
            midpoint=midpoint,
            spread=spread,
            ask_size=ask_size,
        ):
            return

        self._submit_entry(reference_price=ask, visible_size=ask_size)

    def on_order_filled(self, event) -> None:  # type: ignore[no-untyped-def]
        super().on_order_filled(event)
        if event.order_side == OrderSide.BUY:
            self._entered_once = True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)

    def on_reset(self) -> None:
        super().on_reset()
        self._entered_once = False


class BookLateFavoriteMakerHoldConfig(StrategyConfig, frozen=True):  # type: ignore[call-arg]
    instrument_id: InstrumentId
    trade_size: Decimal = Decimal(5)
    activation_start_time_ns: int = 0
    market_close_time_ns: int = 0
    min_midpoint: float = 0.90
    min_bid_price: float = 0.88
    max_entry_price: float = 0.99
    max_spread: float = 0.04
    min_visible_size: float = 5.0
    enable_cheap_no_entry: bool = False
    max_cheap_no_entry_price: float = 0.05
    max_cheap_no_midpoint: float = 0.10
    max_cheap_no_spread: float = 0.05

    def __post_init__(self) -> None:
        _validate_late_favorite_hold_config(self)


class BookLateFavoriteMakerHoldStrategy(LongOnlyPredictionMarketStrategy):
    """
    Truly-passive counterpart to ``BookLateFavoriteTakerHoldStrategy``.

    It uses the *identical* entry gate (via ``_late_favorite_signal``) so the
    entry decision matches the taker exactly, but instead of a marketable IOC at
    the ask it posts a single GTC limit **at the current best bid**. This is a
    real maker order: it earns the spread and (post fee-model fix) a maker rebate
    when it fills, but it may rest unfilled or fill under adverse selection. Any
    filled position is left open for the binary settlement PnL policy.
    """

    def __init__(self, config: BookLateFavoriteMakerHoldConfig) -> None:
        super().__init__(config)
        self._entered_once = False

    def _subscribe(self) -> None:
        self.subscribe_order_book_deltas(
            instrument_id=self.config.instrument_id,
            book_type=BookType.L2_MBP,
        )

    def _entry_window_is_open(self, ts_event_ns: int) -> bool:
        activation_start_ns = int(self.config.activation_start_time_ns)
        if activation_start_ns > 0 and ts_event_ns < activation_start_ns:
            return False
        market_close_ns = int(self.config.market_close_time_ns)
        if market_close_ns > 0 and ts_event_ns > market_close_ns:
            return False
        return True

    def on_order_book(self, order_book) -> None:  # type: ignore[no-untyped-def]
        bid = order_book.best_bid_price()
        ask = order_book.best_ask_price()
        if bid is None or ask is None:
            return
        bid_float = float(bid)
        ask_float = float(ask)
        ask_size = order_book.best_ask_size()
        bid_size = order_book.best_bid_size()
        spread = ask_float - bid_float

        # Post passively at the bid; size against bid-side visible liquidity.
        self._remember_market_context(
            entry_reference_price=bid_float,
            entry_visible_size=float(bid_size) if bid_size is not None else None,
            exit_visible_size=None,
        )
        if self._pending or self._in_position() or self._entered_once:
            return
        if not self._entry_window_is_open(int(order_book.ts_event)):
            return
        # Identical entry decision to the taker (gate reads the ask side).
        if not _late_favorite_signal(
            config=self.config,
            bid=bid_float,
            ask=ask_float,
            midpoint=(bid_float + ask_float) / 2.0,
            spread=spread,
            ask_size=float(ask_size) if ask_size is not None else None,
        ):
            return

        assert self._instrument is not None
        quantity = self._entry_quantity(
            reference_price=bid_float,
            visible_size=float(bid_size) if bid_size is not None else None,
        )
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=self._instrument.make_price(bid_float),
            time_in_force=TimeInForce.GTC,
            tags=self._order_tags(
                intent="entry",
                visible_size=float(bid_size) if bid_size is not None else None,
            ),
        )
        self._pending = True
        try:
            self.submit_order(order)
        except Exception:
            self._pending = False
            raise

    def on_order_filled(self, event) -> None:  # type: ignore[no-untyped-def]
        super().on_order_filled(event)
        if event.order_side == OrderSide.BUY:
            self._entered_once = True

    def on_order_accepted(self, event) -> None:  # type: ignore[no-untyped-def]
        # One passive attempt per market: once the resting bid is live, do not
        # re-post if the top-of-book keeps re-triggering the gate.
        self._pending = False
        self._entered_once = True

    def on_stop(self) -> None:
        # Leave any filled position open for settlement; just drop resting orders.
        self.cancel_all_orders(self.config.instrument_id)

    def on_reset(self) -> None:
        super().on_reset()
        self._entered_once = False
