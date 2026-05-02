import os
import csv
import json
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np

from indicators import IndicatorEngine
from alerts import AlertManager, SignalDetector, Alert, AlertType, AlertSeverity
from market_data import TickData, StockSimulator
from storage import StorageEngine, CSVStorage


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
        data["datetime"] = datetime.fromtimestamp(self.timestamp).isoformat()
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
        data["entry_datetime"] = datetime.fromtimestamp(self.entry_timestamp).isoformat()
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
            "start_datetime": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_time": self.end_time,
            "end_datetime": datetime.fromtimestamp(self.end_time).isoformat(),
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
        
        self.current_capital = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.trade_count = 0
        self.equity_curve: List[Dict] = []
        
        self.alert_manager = AlertManager(cooldown_seconds=0)
        self.signal_detector = SignalDetector(self.alert_manager)
        
        self.indicator_engines: Dict[str, IndicatorEngine] = {}
        self.prev_indicator_data: Dict[str, Optional[Dict]] = {}
    
    def _get_indicator_engine(self, symbol: str) -> IndicatorEngine:
        if symbol not in self.indicator_engines:
            self.indicator_engines[symbol] = IndicatorEngine()
            self.prev_indicator_data[symbol] = None
        return self.indicator_engines[symbol]
    
    def _record_equity(self, timestamp: float, price_data: Dict[str, float]):
        total_value = self.current_capital
        
        for symbol, position in self.positions.items():
            if symbol in price_data:
                position.current_price = price_data[symbol]
                position.unrealized_pnl = (position.current_price - position.entry_price) * position.quantity
            total_value += position.unrealized_pnl
        
        self.equity_curve.append({
            "timestamp": timestamp,
            "datetime": datetime.fromtimestamp(timestamp).isoformat(),
            "cash": self.current_capital,
            "equity": total_value,
            "positions": {s: p.to_dict() for s, p in self.positions.items()}
        })
    
    def _execute_trade(
        self,
        symbol: str,
        action: str,
        price: float,
        timestamp: float,
        signal_type: str
    ) -> Optional[Trade]:
        if action == "BUY":
            max_quantity = (self.current_capital / price) * self.position_size
            quantity = max_quantity
            
            if quantity <= 0:
                return None
            
            cost = quantity * price
            commission = cost * self.commission_rate
            total_cost = cost + commission
            
            if total_cost > self.current_capital:
                quantity = (self.current_capital * 0.99) / price
                cost = quantity * price
                commission = cost * self.commission_rate
                total_cost = cost + commission
            
            self.current_capital -= total_cost
            
            self.trade_count += 1
            trade = Trade(
                trade_id=f"trade_{self.trade_count}_{int(timestamp*1000)}",
                symbol=symbol,
                timestamp=timestamp,
                action="BUY",
                price=price,
                quantity=quantity,
                commission=commission,
                signal_type=signal_type,
                metadata={}
            )
            
            if symbol in self.positions:
                pos = self.positions[symbol]
                total_quantity = pos.quantity + quantity
                avg_price = (pos.entry_price * pos.quantity + price * quantity) / total_quantity
                pos.entry_price = avg_price
                pos.quantity = total_quantity
                pos.realized_pnl += pos.unrealized_pnl
                pos.unrealized_pnl = 0
            else:
                self.positions[symbol] = Position(
                    symbol=symbol,
                    entry_timestamp=timestamp,
                    entry_price=price,
                    quantity=quantity,
                    current_price=price,
                    unrealized_pnl=0,
                    realized_pnl=0
                )
            
            self.trades.append(trade)
            return trade
        
        elif action == "SELL":
            if symbol not in self.positions:
                return None
            
            position = self.positions[symbol]
            quantity = position.quantity
            
            revenue = quantity * price
            commission = revenue * self.commission_rate
            net_revenue = revenue - commission
            
            pnl = (price - position.entry_price) * quantity - commission
            position.realized_pnl += pnl
            position.unrealized_pnl = 0
            
            self.current_capital += net_revenue
            
            self.trade_count += 1
            trade = Trade(
                trade_id=f"trade_{self.trade_count}_{int(timestamp*1000)}",
                symbol=symbol,
                timestamp=timestamp,
                action="SELL",
                price=price,
                quantity=quantity,
                commission=commission,
                signal_type=signal_type,
                metadata={"pnl": pnl, "entry_price": position.entry_price}
            )
            
            self.trades.append(trade)
            del self.positions[symbol]
            
            return trade
        
        return None
    
    def run(
        self,
        symbol: str,
        historical_data: List[TickData],
        strategy: Strategy,
        output_csv: Optional[str] = None
    ) -> BacktestResult:
        if not historical_data:
            raise ValueError("No historical data provided")
        
        print(f"\n{'='*60}")
        print(f"Starting backtest for {symbol}")
        print(f"Strategy: {strategy.name()}")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"{'='*60}\n")
        
        self.current_capital = self.initial_capital
        self.positions.clear()
        self.trades.clear()
        self.equity_curve.clear()
        self.trade_count = 0
        
        start_time = historical_data[0].timestamp
        end_time = historical_data[-1].timestamp
        start_price = historical_data[0].price
        end_price = historical_data[-1].price
        
        buy_and_hold_return = (end_price - start_price) / start_price
        
        indicator_engine = self._get_indicator_engine(symbol)
        
        total_ticks = len(historical_data)
        start_perf = time.time()
        
        for i, tick in enumerate(historical_data):
            indicator_data = indicator_engine.update(tick.price)
            
            indicator_data["sma_crossover"] = indicator_engine.detect_sma_crossover()
            indicator_data["ema_crossover"] = indicator_engine.detect_ema_crossover()
            
            self.signal_detector.check_all_signals(
                symbol=symbol,
                indicator_data=indicator_data,
                prev_indicator_data=self.prev_indicator_data[symbol]
            )
            
            self.prev_indicator_data[symbol] = dict(indicator_data)
            
            if self.storage:
                self.storage.save_tick(tick)
                self.storage.save_indicator(symbol, tick.timestamp, indicator_data)
            
            signal = strategy.on_tick(tick, indicator_data)
            
            if signal:
                print(f"[{i+1}/{total_ticks}] {datetime.fromtimestamp(tick.timestamp)} "
                      f"- {signal} signal at ${tick.price:.2f}")
                
                if signal == "BUY" and symbol not in self.positions:
                    self._execute_trade(symbol, "BUY", tick.price, tick.timestamp, strategy.name())
                elif signal == "SELL" and symbol in self.positions:
                    self._execute_trade(symbol, "SELL", tick.price, tick.timestamp, strategy.name())
            
            self._record_equity(tick.timestamp, {symbol: tick.price})
            
            if (i + 1) % 1000 == 0:
                elapsed = time.time() - start_perf
                rate = (i + 1) / elapsed
                print(f"  Progress: {i+1}/{total_ticks} ticks ({rate:.0f} ticks/sec)")
        
        if symbol in self.positions:
            last_tick = historical_data[-1]
            self._execute_trade(symbol, "SELL", last_tick.price, last_tick.timestamp, "Close_Position")
            self._record_equity(last_tick.timestamp, {symbol: last_tick.price})
        
        perf_time = time.time() - start_perf
        tick_rate = total_ticks / perf_time
        avg_latency_ms = (perf_time / total_ticks) * 1000
        
        final_equity = self.current_capital
        strategy_return = (final_equity - self.initial_capital) / self.initial_capital
        
        winning_trades = sum(1 for t in self.trades if t.action == "SELL" and t.metadata.get("pnl", 0) > 0)
        losing_trades = sum(1 for t in self.trades if t.action == "SELL" and t.metadata.get("pnl", 0) <= 0)
        total_trades = sum(1 for t in self.trades if t.action == "SELL")
        
        win_rate = (winning_trades / total_trades) if total_trades > 0 else 0
        
        total_pnl = sum(t.metadata.get("pnl", 0) for t in self.trades if t.action == "SELL")
        total_commission = sum(t.commission for t in self.trades)
        
        max_drawdown = self._calculate_max_drawdown()
        sharpe_ratio = self._calculate_sharpe_ratio()
        
        alerts = self.alert_manager.get_alert_history(symbol=symbol)
        
        result = BacktestResult(
            symbol=symbol,
            start_time=start_time,
            end_time=end_time,
            start_price=start_price,
            end_price=end_price,
            buy_and_hold_return=buy_and_hold_return,
            strategy_return=strategy_return,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            max_drawdown=max_drawdown,
            sharpe_ratio=sharpe_ratio,
            total_pnl=total_pnl,
            total_commission=total_commission,
            trades=self.trades,
            alerts=alerts,
            equity_curve=self.equity_curve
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
        print(f"  Buy & Hold Return: {buy_and_hold_return*100:.2f}%")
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
        
        if output_csv:
            self._export_results(result, output_csv)
        
        return result
    
    def _calculate_max_drawdown(self) -> float:
        if not self.equity_curve:
            return 0.0
        
        equity_values = [e["equity"] for e in self.equity_curve]
        peak = equity_values[0]
        max_dd = 0.0
        
        for value in equity_values:
            if value > peak:
                peak = value
            dd = (peak - value) / peak
            if dd > max_dd:
                max_dd = dd
        
        return max_dd
    
    def _calculate_sharpe_ratio(self, risk_free_rate: float = 0.0, periods_per_year: float = 252.0) -> float:
        if len(self.equity_curve) < 2:
            return 0.0
        
        equity_values = [e["equity"] for e in self.equity_curve]
        returns = []
        
        for i in range(1, len(equity_values)):
            ret = (equity_values[i] - equity_values[i-1]) / equity_values[i-1]
            returns.append(ret)
        
        if not returns:
            return 0.0
        
        daily_returns = np.array(returns)
        excess_returns = daily_returns - (risk_free_rate / periods_per_year)
        
        if np.std(excess_returns) == 0:
            return 0.0
        
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(periods_per_year)
        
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
