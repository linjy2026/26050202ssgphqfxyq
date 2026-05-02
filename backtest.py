import os
import csv
import json
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Callable, Iterator, Union
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np
import threading
import signal

from indicators import IndicatorEngine
from alerts import AlertManager, SignalDetector, Alert, AlertType, AlertSeverity
from market_data import TickData, StockSimulator, OrderEnforcer, RateLimiter
from storage import StorageEngine, CSVStorage


UTC = timezone.utc


def get_utc_now() -> float:
    return datetime.now(UTC).timestamp()


def utc_from_timestamp(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=UTC)


@dataclass
class Trade:
    trade_id: str
    symbol: str
    timestamp: float
    action: str
    price: float
    quantity: float
    commission: float
    signal_type: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["datetime"] = utc_from_timestamp(self.timestamp).isoformat()
        return data


@dataclass
class Position:
    symbol: str
    entry_timestamp: float
    entry_price: float
    quantity: float
    current_price: float
    unrealized_pnl: float
    realized_pnl: float

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["entry_datetime"] = utc_from_timestamp(self.entry_timestamp).isoformat()
        return data


@dataclass
class BacktestResult:
    symbol: str
    start_time: float
    end_time: float
    start_price: float
    end_price: float
    buy_and_hold_return: float
    strategy_return: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    max_drawdown: float
    sharpe_ratio: float
    total_pnl: float
    total_commission: float
    trades: List[Trade]
    alerts: List[Alert]
    equity_curve: List[Dict]

    def to_dict(self) -> Dict:
        return {
            "symbol": self.symbol,
            "start_time": self.start_time,
            "start_datetime": utc_from_timestamp(self.start_time).isoformat(),
            "end_time": self.end_time,
            "end_datetime": utc_from_timestamp(self.end_time).isoformat(),
            "start_price": self.start_price,
            "end_price": self.end_price,
            "buy_and_hold_return": self.buy_and_hold_return,
            "strategy_return": self.strategy_return,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": self.win_rate,
            "max_drawdown": self.max_drawdown,
            "sharpe_ratio": self.sharpe_ratio,
            "total_pnl": self.total_pnl,
            "total_commission": self.total_commission
        }


class Strategy(ABC):
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def on_tick(self, tick: TickData, indicator_data: Dict) -> Optional[str]:
        pass


class MACrossoverStrategy(Strategy):
    def __init__(self, fast_period: int = 5, slow_period: int = 20, use_ema: bool = False):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.use_ema = use_ema
        self.prev_fast = None
        self.prev_slow = None

    def name(self) -> str:
        indicator_type = "EMA" if self.use_ema else "SMA"
        return f"{indicator_type}_{self.fast_period}_{self.slow_period}_Crossover"

    def on_tick(self, tick: TickData, indicator_data: Dict) -> Optional[str]:
        key = "ema" if self.use_ema else "sma"
        fast = indicator_data.get(key, {}).get(self.fast_period)
        slow = indicator_data.get(key, {}).get(self.slow_period)

        if fast is None or slow is None:
            return None

        signal = None

        if self.prev_fast is not None and self.prev_slow is not None:
            if self.prev_fast <= self.prev_slow and fast > slow:
                signal = "BUY"
            elif self.prev_fast >= self.prev_slow and fast < slow:
                signal = "SELL"

        self.prev_fast = fast
        self.prev_slow = slow

        return signal


class MACDStrategy(Strategy):
    def __init__(self):
        self.prev_macd = None
        self.prev_signal = None

    def name(self) -> str:
        return "MACD_Crossover"

    def on_tick(self, tick: TickData, indicator_data: Dict) -> Optional[str]:
        macd_data = indicator_data.get("macd")
        if not macd_data:
            return None

        macd = macd_data.get("macd")
        signal = macd_data.get("signal")

        if macd is None or signal is None:
            return None

        trade_signal = None

        if self.prev_macd is not None and self.prev_signal is not None:
            if self.prev_macd <= self.prev_signal and macd > signal:
                trade_signal = "BUY"
            elif self.prev_macd >= self.prev_signal and macd < signal:
                trade_signal = "SELL"

        self.prev_macd = macd
        self.prev_signal = signal

        return trade_signal


class RSIStrategy(Strategy):
    def __init__(self, oversold: float = 30.0, overbought: float = 70.0):
        self.oversold = oversold
        self.overbought = overbought
        self.prev_rsi = None

    def name(self) -> str:
        return f"RSI_{self.oversold}_{self.overbought}"

    def on_tick(self, tick: TickData, indicator_data: Dict) -> Optional[str]:
        rsi = indicator_data.get("rsi")

        if rsi is None:
            return None

        signal = None

        if self.prev_rsi is not None:
            if self.prev_rsi <= self.oversold and rsi > self.oversold:
                signal = "BUY"
            elif self.prev_rsi >= self.overbought and rsi < self.overbought:
                signal = "SELL"

        self.prev_rsi = rsi

        return signal


class CombinedStrategy(Strategy):
    def __init__(self, strategies: List[Strategy], require_all: bool = False):
        self.strategies = strategies
        self.require_all = require_all

    def name(self) -> str:
        return "Combined_" + "_".join([s.name() for s in self.strategies])

    def on_tick(self, tick: TickData, indicator_data: Dict) -> Optional[str]:
        signals = []
        for strategy in self.strategies:
            signal = strategy.on_tick(tick, indicator_data)
            if signal:
                signals.append(signal)

        if not signals:
            return None

        if self.require_all:
            if all(s == signals[0] for s in signals):
                return signals[0]
            return None

        buy_count = sum(1 for s in signals if s == "BUY")
        sell_count = sum(1 for s in signals if s == "SELL")

        if buy_count > sell_count:
            return "BUY"
        elif sell_count > buy_count:
            return "SELL"

        return None


class BacktestEngine:
    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.001,
        position_size: float = 1.0,
        storage: Optional[StorageEngine] = None
    ):
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.position_size = position_size
        self.storage = storage or CSVStorage()

        self._current_capital = initial_capital
        self._positions: Dict[str, Position] = {}
        self._trades: List[Trade] = []
        self._trade_count = 0
        self._equity_curve: List[Dict] = []
        self._equity_curve_max_size = 5000

        self._alert_manager = AlertManager(cooldown_seconds=0, enable_content_dedup=False)
        self._signal_detector = SignalDetector(self._alert_manager)

        self._indicator_engines: Dict[str, IndicatorEngine] = {}
        self._prev_indicator_data: Dict[str, Optional[Dict]] = {}
        self._lock = threading.Lock()
        self._running = True
        self._shutdown_event = threading.Event()

    def _get_indicator_engine(self, symbol: str) -> IndicatorEngine:
        with self._lock:
            if symbol not in self._indicator_engines:
                self._indicator_engines[symbol] = IndicatorEngine()
                self._prev_indicator_data[symbol] = None
            return self._indicator_engines[symbol]

    def _reset_state(self):
        with self._lock:
            self._current_capital = self.initial_capital
            self._positions.clear()
            self._trades.clear()
            self._equity_curve.clear()
            self._trade_count = 0
            self._indicator_engines.clear()
            self._prev_indicator_data.clear()
            self._running = True
            self._shutdown_event.clear()

    def _record_equity(self, timestamp: float, price_data: Dict[str, float]):
        total_value = self._current_capital

        with self._lock:
            for symbol, position in list(self._positions.items()):
                if symbol in price_data:
                    position.current_price = price_data[symbol]
                    position.unrealized_pnl = (position.current_price - position.entry_price) * position.quantity
                total_value += position.unrealized_pnl

            equity_record = {
                "timestamp": timestamp,
                "datetime": utc_from_timestamp(timestamp).isoformat(),
                "cash": self._current_capital,
                "equity": total_value,
                "positions": {s: p.to_dict() for s, p in self._positions.items()}
            }

            if len(self._equity_curve) >= self._equity_curve_max_size:
                step = len(self._equity_curve) // self._equity_curve_max_size
                self._equity_curve = self._equity_curve[::step][:self._equity_curve_max_size]

            self._equity_curve.append(equity_record)

    def _execute_trade(
        self,
        symbol: str,
        action: str,
        price: float,
        timestamp: float,
        signal_type: str
    ) -> Optional[Trade]:
        with self._lock:
            if action == "BUY":
                max_quantity = (self._current_capital / price) * self.position_size
                quantity = max_quantity

                if quantity <= 0:
                    return None

                cost = quantity * price
                commission = cost * self.commission_rate
                total_cost = cost + commission

                if total_cost > self._current_capital:
                    quantity = (self._current_capital * 0.99) / price
                    cost = quantity * price
                    commission = cost * self.commission_rate
                    total_cost = cost + commission

                self._current_capital -= total_cost

                self._trade_count += 1
                trade = Trade(
                    trade_id=f"trade_{self._trade_count}_{int(timestamp*1000)}",
                    symbol=symbol,
                    timestamp=timestamp,
                    action="BUY",
                    price=price,
                    quantity=quantity,
                    commission=commission,
                    signal_type=signal_type,
                    metadata={}
                )

                if symbol in self._positions:
                    pos = self._positions[symbol]
                    total_quantity = pos.quantity + quantity
                    avg_price = (pos.entry_price * pos.quantity + price * quantity) / total_quantity
                    pos.entry_price = avg_price
                    pos.quantity = total_quantity
                    pos.realized_pnl += pos.unrealized_pnl
                    pos.unrealized_pnl = 0
                else:
                    self._positions[symbol] = Position(
                        symbol=symbol,
                        entry_timestamp=timestamp,
                        entry_price=price,
                        quantity=quantity,
                        current_price=price,
                        unrealized_pnl=0,
                        realized_pnl=0
                    )

                self._trades.append(trade)
                return trade

            elif action == "SELL":
                if symbol not in self._positions:
                    return None

                position = self._positions[symbol]
                quantity = position.quantity

                revenue = quantity * price
                commission = revenue * self.commission_rate
                net_revenue = revenue - commission

                pnl = (price - position.entry_price) * quantity - commission
                position.realized_pnl += pnl
                position.unrealized_pnl = 0

                self._current_capital += net_revenue

                self._trade_count += 1
                trade = Trade(
                    trade_id=f"trade_{self._trade_count}_{int(timestamp*1000)}",
                    symbol=symbol,
                    timestamp=timestamp,
                    action="SELL",
                    price=price,
                    quantity=quantity,
                    commission=commission,
                    signal_type=signal_type,
                    metadata={"pnl": pnl, "entry_price": position.entry_price}
                )

                self._trades.append(trade)
                del self._positions[symbol]

                return trade

            return None

    def _process_tick(
        self,
        tick: TickData,
        indicator_engine: IndicatorEngine,
        strategy: Strategy,
        tick_index: int,
        total_ticks: int,
        store_data: bool = True
    ) -> bool:
        if not self._running:
            return False

        indicator_data = indicator_engine.update(tick.price)

        indicator_data["sma_crossover"] = indicator_engine.detect_sma_crossover()
        indicator_data["ema_crossover"] = indicator_engine.detect_ema_crossover()

        with self._lock:
            prev_data = self._prev_indicator_data.get(tick.symbol)

        self._signal_detector.check_all_signals(
            symbol=tick.symbol,
            indicator_data=indicator_data,
            prev_indicator_data=prev_data if prev_data is not None else None
        )

        with self._lock:
            self._prev_indicator_data[tick.symbol] = dict(indicator_data)

        if store_data and self.storage:
            try:
                self.storage.save_tick(tick)
                self.storage.save_indicator(tick.symbol, tick.timestamp, indicator_data)
            except Exception as e:
                print(f"Storage error: {e}")

        signal = strategy.on_tick(tick, indicator_data)

        if signal:
            print(f"[{tick_index+1}/{total_ticks}] {utc_from_timestamp(tick.timestamp)} "
                  f"- {signal} signal at ${tick.price:.2f}")

            if signal == "BUY" and tick.symbol not in self._positions:
                self._execute_trade(tick.symbol, "BUY", tick.price, tick.timestamp, strategy.name())
            elif signal == "SELL" and tick.symbol in self._positions:
                self._execute_trade(tick.symbol, "SELL", tick.price, tick.timestamp, strategy.name())

        self._record_equity(tick.timestamp, {tick.symbol: tick.price})

        return True

    def stop(self):
        self._running = False
        self._shutdown_event.set()

    def run_iter(
        self,
        symbol: str,
        data_iterator: Iterator[TickData],
        strategy: Strategy,
        store_data: bool = False
    ) -> BacktestResult:
        self._reset_state()

        indicator_engine = self._get_indicator_engine(symbol)

        first_tick = None
        last_tick = None
        tick_count = 0
        start_perf = time.perf_counter()

        for tick in data_iterator:
            if not self._running:
                break

            if first_tick is None:
                first_tick = tick
            last_tick = tick
            tick_count += 1

            self._process_tick(
                tick=tick,
                indicator_engine=indicator_engine,
                strategy=strategy,
                tick_index=tick_count - 1,
                total_ticks=tick_count,
                store_data=store_data
            )

            if tick_count % 10000 == 0:
                elapsed = time.time() - start_perf
                rate = tick_count / elapsed
                print(f"  Progress: {tick_count} ticks ({rate:.0f} ticks/sec)")

        if first_tick is None:
            raise ValueError("No data in iterator")

        if symbol in self._positions and last_tick:
            self._execute_trade(symbol, "SELL", last_tick.price, last_tick.timestamp, "Close_Position")
            self._record_equity(last_tick.timestamp, {symbol: last_tick.price})

        return self._build_result(symbol, first_tick, last_tick, tick_count, start_perf)

    def run(
        self,
        symbol: str,
        historical_data: Union[List[TickData], Iterator[TickData]],
        strategy: Strategy,
        output_csv: Optional[str] = None,
        store_data: bool = False
    ) -> BacktestResult:
        if isinstance(historical_data, list):
            return self.run_with_list(symbol, historical_data, strategy, output_csv, store_data)
        else:
            return self.run_iter(symbol, historical_data, strategy, store_data)

    def run_with_list(
        self,
        symbol: str,
        historical_data: List[TickData],
        strategy: Strategy,
        output_csv: Optional[str] = None,
        store_data: bool = False
    ) -> BacktestResult:
        if not historical_data:
            raise ValueError("No historical data provided")

        print(f"\n{'='*60}")
        print(f"Starting backtest for {symbol}")
        print(f"Strategy: {strategy.name()}")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"Data points: {len(historical_data)}")
        print(f"{'='*60}\n")

        self._reset_state()

        indicator_engine = self._get_indicator_engine(symbol)

        start_time = historical_data[0].timestamp
        end_time = historical_data[-1].timestamp
        start_price = historical_data[0].price
        end_price = historical_data[-1].price

        buy_and_hold_return = (end_price - start_price) / start_price if start_price != 0 else 0

        total_ticks = len(historical_data)
        start_perf = time.time()

        for i, tick in enumerate(historical_data):
            if not self._running:
                break

            self._process_tick(
                tick=tick,
                indicator_engine=indicator_engine,
                strategy=strategy,
                tick_index=i,
                total_ticks=total_ticks,
                store_data=store_data
            )

            if (i + 1) % 10000 == 0:
                elapsed = time.time() - start_perf
                rate = (i + 1) / elapsed
                print(f"  Progress: {i+1}/{total_ticks} ticks ({rate:.0f} ticks/sec)")

        if symbol in self._positions and historical_data:
            last_tick = historical_data[-1]
            self._execute_trade(symbol, "SELL", last_tick.price, last_tick.timestamp, "Close_Position")
            self._record_equity(last_tick.timestamp, {symbol: last_tick.price})

        result = self._build_result(
            symbol,
            historical_data[0],
            historical_data[-1],
            total_ticks,
            start_perf
        )

        if output_csv:
            self._export_results(result, output_csv)

        return result

    def _build_result(
        self,
        symbol: str,
        first_tick: TickData,
        last_tick: TickData,
        total_ticks: int,
        start_perf: float
    ) -> BacktestResult:
        perf_time = time.time() - start_perf
        tick_rate = total_ticks / perf_time if perf_time > 0 else 0
        avg_latency_ms = (perf_time / total_ticks) * 1000 if total_ticks > 0 else 0

        final_equity = self._current_capital
        for pos in self._positions.values():
            final_equity += pos.unrealized_pnl

        strategy_return = (final_equity - self.initial_capital) / self.initial_capital if self.initial_capital != 0 else 0

        sell_trades = [t for t in self._trades if t.action == "SELL"]
        winning_trades = sum(1 for t in sell_trades if t.metadata.get("pnl", 0) > 0)
        losing_trades = sum(1 for t in sell_trades if t.metadata.get("pnl", 0) <= 0)
        total_trades = len(sell_trades)

        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        total_pnl = sum(t.metadata.get("pnl", 0) for t in sell_trades)
        total_commission = sum(t.commission for t in self._trades)

        max_drawdown = self._calculate_max_drawdown()
        sharpe_ratio = self._calculate_sharpe_ratio()

        alerts = self._alert_manager.get_alert_history(symbol=symbol)

        result = BacktestResult(
            symbol=symbol,
            start_time=first_tick.timestamp,
            end_time=last_tick.timestamp,
            start_price=first_tick.price,
            end_price=last_tick.price,
            buy_and_hold_return=(last_tick.price - first_tick.price) / first_tick.price if first_tick.price != 0 else 0,
            strategy_return=strategy_return,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe_ratio,
            total_pnl=total_pnl,
            total_commission=total_commission,
            trades=list(self._trades),
            alerts=alerts,
            equity_curve=list(self._equity_curve)
        )

        print(f"\n{'='*60}")
        print(f"Backtest Results for {symbol}")
        print(f"{'='*60}")
        print(f"Performance:")
        print(f"  Total ticks processed: {total_ticks}")
        print(f"  Total time: {perf_time:.2f} seconds")
        print(f"  Processing rate: {tick_rate:.0f} ticks/sec")
        print(f"  Average latency: {avg_latency_ms:.3f} ms/tick")
        print(f"\nReturns:")
        print(f"  Buy & Hold Return: {result.buy_and_hold_return*100:.2f}%")
        print(f"  Strategy Return: {strategy_return*100:.2f}%")
        print(f"  Initial Capital: ${self.initial_capital:,.2f}")
        print(f"  Final Capital: ${final_equity:,.2f}")
        print(f"\nTrades:")
        print(f"  Total Trades: {total_trades}")
        print(f"  Winning Trades: {winning_trades}")
        print(f"  Losing Trades: {losing_trades}")
        print(f"  Win Rate: {win_rate*100:.2f}%")
        print(f"  Total P&L: ${total_pnl:,.2f}")
        print(f"  Total Commission: ${total_commission:,.2f}")
        print(f"\nRisk Metrics:")
        print(f"  Max Drawdown: {max_drawdown*100:.2f}%")
        print(f"  Sharpe Ratio: {sharpe_ratio:.4f}")
        print(f"{'='*60}\n")

        return result

    def _calculate_max_drawdown(self) -> float:
        if not self._equity_curve:
            return 0.0

        equity_values = [e["equity"] for e in self._equity_curve]
        if not equity_values:
            return 0.0

        peak = equity_values[0]
        max_dd = 0.0

        for value in equity_values:
            if value > peak:
                peak = value
            if peak > 0:
                dd = (peak - value) / peak
                if dd > max_dd:
                    max_dd = dd

        return max_dd

    def _calculate_sharpe_ratio(self, risk_free_rate: float = 0.0, periods_per_year: float = 252.0) -> float:
        if len(self._equity_curve) < 2:
            return 0.0

        equity_values = [e["equity"] for e in self._equity_curve]
        returns = []

        for i in range(1, len(equity_values)):
            if equity_values[i-1] != 0:
                ret = (equity_values[i] - equity_values[i-1]) / equity_values[i-1]
                returns.append(ret)

        if not returns:
            return 0.0

        daily_returns = np.array(returns)
        excess_returns = daily_returns - (risk_free_rate / periods_per_year)

        std_dev = np.std(excess_returns)
        if std_dev == 0:
            return 0.0

        sharpe = np.mean(excess_returns) / std_dev * np.sqrt(periods_per_year)

        if np.isnan(sharpe) or np.isinf(sharpe):
            return 0.0

        return sharpe

    def _export_results(self, result: BacktestResult, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)

        summary_file = os.path.join(output_dir, f"{result.symbol}_summary.csv")
        with open(summary_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(result.to_dict().keys()))
            writer.writeheader()
            writer.writerow(result.to_dict())

        trades_file = os.path.join(output_dir, f"{result.symbol}_trades.csv")
        if result.trades:
            with open(trades_file, "w", newline="", encoding="utf-8") as f:
                fieldnames = list(result.trades[0].to_dict().keys())
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for trade in result.trades:
                    writer.writerow(trade.to_dict())

        equity_file = os.path.join(output_dir, f"{result.symbol}_equity_curve.csv")
        if result.equity_curve:
            with open(equity_file, "w", newline="", encoding="utf-8") as f:
                fieldnames = ["timestamp", "datetime", "cash", "equity"]
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for eq in result.equity_curve:
                    writer.writerow({
                        "timestamp": eq["timestamp"],
                        "datetime": eq["datetime"],
                        "cash": eq["cash"],
                        "equity": eq["equity"]
                    })

        alerts_file = os.path.join(output_dir, f"{result.symbol}_alerts.csv")
        if result.alerts:
            with open(alerts_file, "w", newline="", encoding="utf-8") as f:
                fieldnames = list(result.alerts[0].to_dict().keys())
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for alert in result.alerts:
                    writer.writerow(alert.to_dict())

        print(f"Results exported to: {output_dir}")
        print(f"  - Summary: {summary_file}")
        print(f"  - Trades: {trades_file}")
        print(f"  - Equity Curve: {equity_file}")
        print(f"  - Alerts: {alerts_file}")


class LiveTradingEngine(BacktestEngine):
    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.001,
        position_size: float = 1.0,
        storage: Optional[StorageEngine] = None
    ):
        super().__init__(initial_capital, commission_rate, position_size, storage)
        self._order_enforcer = OrderEnforcer()
        self._rate_limiter = RateLimiter(max_messages=1000, window_seconds=1)

    def _process_tick(
        self,
        tick: TickData,
        indicator_engine: IndicatorEngine,
        strategy: Strategy,
        tick_index: int = 0,
        total_ticks: int = 0,
        store_data: bool = True
    ) -> bool:
        if not self._running:
            return False

        if not self._order_enforcer.check_order(tick.symbol, tick.timestamp):
            return False

        if not self._rate_limiter.try_acquire():
            return False

        return super()._process_tick(tick, indicator_engine, strategy, tick_index, total_ticks, store_data)
