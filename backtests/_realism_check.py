# Reusable realism-bar checks for repo-owned research runners.
# Implements HANDOFF §7 #4: require >=100 trades before believing a stat, confirm
# fees + spread are actually modeled, and surface a few fills for hand inspection.
# Distributed under the GNU Lesser General Public License Version 3.0 or later.
# See the repository NOTICE file for provenance and licensing scope.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# Handoff realism bar: don't trust a strategy statistic below this many fills.
MIN_TRADES_FOR_TRUST = 100


def _as_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _iter_fill_events(results: Sequence[Mapping[str, Any]]):
    for result in results:
        events = result.get("fill_events") or []
        for event in events:
            if isinstance(event, Mapping):
                yield event


def summarize_realism(
    results: Sequence[Mapping[str, Any]],
    *,
    initial_cash: float,
    min_trades: int = MIN_TRADES_FOR_TRUST,
) -> dict[str, Any]:
    """
    Compute realism-bar metrics from a list of per-market backtest result dicts.

    Each result dict is the shape produced by the framework runner: it carries
    ``fills`` (int), ``pnl`` (float) and ``fill_events`` (list of dicts with
    ``action``/``price``/``quantity``/``commission``). Commission sign encodes
    liquidity side: a positive value is a taker fee paid, a negative value is a
    maker rebate credited (post fee-model fix, only genuine passive fills).
    """
    total_markets = len(results)
    markets_with_fills = sum(1 for r in results if int(_as_float(r.get("fills"))) > 0)
    total_fills = sum(int(_as_float(r.get("fills"))) for r in results)
    total_pnl = sum(_as_float(r.get("pnl")) for r in results)

    buy_qty = 0.0
    buy_notional = 0.0
    fees_paid = 0.0
    rebates_credited = 0.0
    for event in _iter_fill_events(results):
        commission = _as_float(event.get("commission"))
        if commission > 0:
            fees_paid += commission
        elif commission < 0:
            rebates_credited += -commission
        if str(event.get("action", "")).lower() == "buy":
            qty = _as_float(event.get("quantity"))
            buy_qty += qty
            buy_notional += qty * _as_float(event.get("price"))

    avg_buy_price = (buy_notional / buy_qty) if buy_qty > 0 else None

    return {
        "total_markets": total_markets,
        "markets_with_fills": markets_with_fills,
        "fill_rate": (markets_with_fills / total_markets) if total_markets else 0.0,
        "total_fills": total_fills,
        "total_pnl": total_pnl,
        "return_pct": (total_pnl / initial_cash * 100.0) if initial_cash else 0.0,
        "fees_paid": fees_paid,
        "rebates_credited": rebates_credited,
        "net_commission": fees_paid - rebates_credited,
        "avg_buy_price": avg_buy_price,
        "meets_trade_bar": total_fills >= min_trades,
        "min_trades": min_trades,
    }


def realism_report(
    results: Sequence[Mapping[str, Any]],
    *,
    label: str,
    initial_cash: float,
    min_trades: int = MIN_TRADES_FOR_TRUST,
    sample: int = 5,
) -> dict[str, Any]:
    """Print a realism-bar report for one run and return the computed metrics."""
    m = summarize_realism(results, initial_cash=initial_cash, min_trades=min_trades)

    print(f"\n===== REALISM CHECK: {label} =====")
    print(
        f"markets: {m['markets_with_fills']}/{m['total_markets']} filled "
        f"(fill rate {m['fill_rate']:.0%})"
    )
    print(f"fills:   {m['total_fills']} total")
    avg_px = "n/a" if m["avg_buy_price"] is None else f"{m['avg_buy_price']:.4f}"
    print(f"avg buy fill price: {avg_px}")
    print(
        f"commission: fees +{m['fees_paid']:.5f} | rebates -{m['rebates_credited']:.5f} "
        f"| net {m['net_commission']:+.5f} pUSD"
    )
    print(f"PnL: {m['total_pnl']:+.4f} pUSD ({m['return_pct']:+.2f}% of {initial_cash:.0f})")

    # --- realism-bar flags ---
    if not m["meets_trade_bar"]:
        print(
            f"  [WARN] only {m['total_fills']} fills (< {min_trades}); "
            "treat this statistic as unproven (HANDOFF §7 #4)."
        )
    if m["fees_paid"] <= 0 and m["rebates_credited"] <= 0:
        print("  [WARN] no commission modeled on any fill — confirm the market charges fees.")
    else:
        print("  [ok] fees/rebates modeled on fills.")

    # --- hand-inspect a few fills ---
    printed = 0
    print(f"  sample fills (first {sample}):")
    for event in _iter_fill_events(results):
        if printed >= sample:
            break
        commission = _as_float(event.get("commission"))
        liq = "rebate" if commission < 0 else ("fee" if commission > 0 else "flat")
        print(
            f"    {str(event.get('action', '?')).upper():4s} "
            f"{_as_float(event.get('quantity')):>7.2f} @ {_as_float(event.get('price')):.4f} "
            f"commission {commission:+.5f} ({liq})"
        )
        printed += 1
    if printed == 0:
        print("    (no fills)")
    print("=" * (len(label) + 22))
    return m


__all__ = ["MIN_TRADES_FOR_TRUST", "realism_report", "summarize_realism"]
