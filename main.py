import asyncio
import argparse
import json
import time
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional
from dataclasses import asdict
import signal
import sys

from market_data import (
    MarketDataFeed, 
    TickData, 
    GracefulShutdown,
    WebSocketMarketServer,
    WebSocketMarketClient
)
from indicators import IndicatorEngine
from alerts import AlertManager, SignalDetector, Alert, AlertType, AlertSeverity
from storage import StorageEngine, CSVStorage, SQLiteStorage, BufferedStorage
from backtest import (
    BacktestEngine, 
    LiveTradingEngine,
    StockSimulator,
    MACrossoverStrategy,
    MACDStrategy,
    RSIStrategy,
    CombinedStrategy
)


DEFAULT_SYMBOLS = ["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]


class StockAnalyzerEngine:
    def __init__(
        self,
        symbols: List[str] = None,
        update_interval: float = 1.0,
        storage_type: str = "csv",
        data_dir: str = "./data",
        enable_websocket: bool = False
    ):
        self.symbols = symbols or DEFAULT_SYMBOLS
        self.update_interval = update_interval
        self.enable_websocket = enable_websocket

        if storage_type == "sqlite":
            base_storage = SQLiteStorage(db_path=f"{data_dir}/market_data.db")
        else:
            base_storage = CSVStorage(data_dir=data_dir)

        self.storage = BufferedStorage(base_storage, buffer_size=1000, flush_interval=1.0)

        self.alert_manager = AlertManager(cooldown_seconds=60.0)
        self.signal_detector = SignalDetector(self.alert_manager)

        self.indicator_engines: Dict[str, IndicatorEngine] = {}
        self.prev_indicator_data: Dict[str, Optional[Dict]] = {}

        for symbol in self.symbols:
            self.indicator_engines[symbol] = IndicatorEngine()
            self.prev_indicator_data[symbol] = None

        self.feed: Optional[MarketDataFeed] = None
        self.running = False
        self._shutdown = GracefulShutdown()
        self._shutdown.register_shutdown_handler(self._on_shutdown)

        self._tick_count = 0
        self._start_time = 0.0
        self._lock = threading.Lock()

    def _on_shutdown(self):
        print("\n[SHUTDOWN] Initiating graceful shutdown...")
        self.stop()

    def _on_tick(self, tick: TickData):
        symbol = tick.symbol

        if symbol not in self.indicator_engines:
            return

        start_process = time.perf_counter()

        indicator_engine = self.indicator_engines[symbol]
        indicator_data = indicator_engine.update(tick.price)

        indicator_data["sma_crossover"] = indicator_engine.detect_sma_crossover()
        indicator_data["ema_crossover"] = indicator_engine.detect_ema_crossover()

        self.signal_detector.check_all_signals(
            symbol=symbol,
            indicator_data=indicator_data,
            prev_indicator_data=self.prev_indicator_data[symbol]
        )

        self.prev_indicator_data[symbol] = dict(indicator_data)

        self.storage.save_tick(tick)
        self.storage.save_indicator(symbol, tick.timestamp, indicator_data)

        with self._lock:
            self._tick_count += 1

        process_time_ms = (time.perf_counter() - start_process) * 1000

        if process_time_ms > 10:
            print(f"[WARNING] Processing {symbol} took {process_time_ms:.2f}ms (target: <10ms)")

    def get_status(self) -> Dict:
        with self._lock:
            tick_count = self._tick_count
            start_time = self._start_time

        elapsed = time.time() - start_time if start_time > 0 else 0
        rate = tick_count / elapsed if elapsed > 0 else 0

        current_prices = {}
        if self.feed:
            for symbol in self.symbols:
                price = self.feed.get_current_price(symbol)
                current_prices[symbol] = price

        indicator_snapshots = {}
        for symbol in self.symbols:
            engine = self.indicator_engines[symbol]
            snapshot = {
                "sma": {},
                "ema": {},
                "rsi": None,
                "macd": None
            }
            for period, ind in engine._sma_indicators.items():
                snapshot["sma"][period] = ind.get_value()
            for period, ind in engine._ema_indicators.items():
                snapshot["ema"][period] = ind.get_value()
            snapshot["rsi"] = engine._rsi.get_value()
            snapshot["macd"] = engine._macd.get_value()
            indicator_snapshots[symbol] = snapshot

        return {
            "running": self.running,
            "symbols": self.symbols,
            "ticks_processed": tick_count,
            "elapsed_seconds": elapsed,
            "processing_rate_tps": rate,
            "current_prices": current_prices,
            "indicators": indicator_snapshots,
            "alert_stats": self.alert_manager.get_stats()
        }

    def start(self):
        print(f"\n{'='*60}")
        print("Stock Analysis Engine Starting...")
        print(f"{'='*60}")
        print(f"Symbols: {', '.join(self.symbols)}")
        print(f"Update Interval: {self.update_interval}s")
        print(f"WebSocket: {'Enabled' if self.enable_websocket else 'Disabled'}")
        print(f"{'='*60}\n")

        self.feed = MarketDataFeed(
            symbols=self.symbols,
            update_interval=self.update_interval
        )

        self.feed.add_callback(self._on_tick)

        self.running = True
        self._tick_count = 0
        self._start_time = time.time()

        self.feed.start(use_thread=True)

        print("Engine started. Press Ctrl+C to stop...\n")

    def stop(self):
        print("\n[INFO] Stopping Stock Analysis Engine...")

        self.running = False

        if self.feed:
            self.feed.stop()

        print("[INFO] Flushing buffered data...")
        self.storage.flush()
        
        print("[INFO] Closing storage...")
        self.storage.close()

        status = self.get_status()
        print(f"\n{'='*60}")
        print("Engine Stopped. Summary:")
        print(f"{'='*60}")
        print(f"  Ticks processed: {status['ticks_processed']}")
        print(f"  Elapsed time: {status['elapsed_seconds']:.2f}s")
        print(f"  Processing rate: {status['processing_rate_tps']:.0f} ticks/sec")
        print(f"  Average latency: {(status['elapsed_seconds']/status['ticks_processed']*1000) if status['ticks_processed'] > 0 else 0:.3f} ms/tick")
        print(f"\nAlert Stats: {json.dumps(status['alert_stats'], indent=2)}")
        print(f"{'='*60}\n")


def run_realtime_mode(args):
    symbols = args.symbols if args.symbols else DEFAULT_SYMBOLS

    engine = StockAnalyzerEngine(
        symbols=symbols,
        update_interval=args.interval,
        storage_type=args.storage,
        data_dir=args.data_dir,
        enable_websocket=args.websocket
    )

    try:
        engine.start()

        while engine.running:
            time.sleep(5)
            status = engine.get_status()
            print(f"\n[STATUS] {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"  Ticks: {status['ticks_processed']} | "
                  f"Rate: {status['processing_rate_tps']:.1f}/s")
            for symbol, price in status['current_prices'].items():
                print(f"  {symbol}: ${price:.2f}" if price else f"  {symbol}: --")

    except KeyboardInterrupt:
        engine.stop()


def run_backtest_mode(args):
    symbols = args.symbols if args.symbols else ["AAPL"]

    strategies = {
        "sma": MACrossoverStrategy(fast_period=5, slow_period=20, use_ema=False),
        "ema": MACrossoverStrategy(fast_period=5, slow_period=20, use_ema=True),
        "macd": MACDStrategy(),
        "rsi": RSIStrategy(oversold=30.0, overbought=70.0),
        "combined": CombinedStrategy([
            MACrossoverStrategy(fast_period=5, slow_period=20, use_ema=True),
            MACDStrategy()
        ])
    }

    strategy = strategies.get(args.strategy, strategies["ema"])

    backtest_engine = BacktestEngine(
        initial_capital=args.capital,
        commission_rate=args.commission,
        position_size=args.position_size
    )

    output_dir = args.output or f"./backtest_results/{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    all_results = []

    for symbol in symbols:
        print(f"\n{'='*60}")
        print(f"Generating historical data for {symbol}...")
        print(f"{'='*60}")

        simulator = StockSimulator(
            symbol=symbol,
            base_price=args.base_price or 100.0,
            volatility=args.volatility,
            trend=args.trend
        )

        historical_data = simulator.generate_historical_data(
            days=args.days,
            interval=args.tick_interval
        )

        print(f"Generated {len(historical_data)} data points for {symbol}")
        print(f"Date range: {datetime.fromtimestamp(historical_data[0].timestamp, timezone.utc)} -> "
              f"{datetime.fromtimestamp(historical_data[-1].timestamp, timezone.utc)}")

        result = backtest_engine.run(
            symbol=symbol,
            historical_data=historical_data,
            strategy=strategy,
            output_csv=output_dir if args.save_results else None
        )

        all_results.append(result)

    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("Aggregate Backtest Results")
        print(f"{'='*60}")

        total_trades = sum(r.total_trades for r in all_results)
        avg_return = sum(r.strategy_return for r in all_results) / len(all_results)
        avg_win_rate = sum(r.win_rate for r in all_results) / len(all_results)
        avg_dd = sum(r.max_drawdown for r in all_results) / len(all_results)

        print(f"  Symbols tested: {len(all_results)}")
        print(f"  Total trades: {total_trades}")
        print(f"  Average return: {avg_return*100:.2f}%")
        print(f"  Average win rate: {avg_win_rate*100:.2f}%")
        print(f"  Average max drawdown: {avg_dd*100:.2f}%")
        print(f"{'='*60}")


def run_compare_strategies(args):
    symbols = args.symbols if args.symbols else ["AAPL"]

    strategies = {
        "SMA Crossover": MACrossoverStrategy(fast_period=5, slow_period=20, use_ema=False),
        "EMA Crossover": MACrossoverStrategy(fast_period=5, slow_period=20, use_ema=True),
        "MACD": MACDStrategy(),
        "RSI Mean Reversion": RSIStrategy(oversold=30.0, overbought=70.0),
    }

    comparison_results = {}

    for symbol in symbols:
        print(f"\n{'='*60}")
        print(f"Generating historical data for {symbol}...")
        print(f"{'='*60}")

        simulator = StockSimulator(
            symbol=symbol,
            base_price=args.base_price or 100.0,
            volatility=args.volatility,
            trend=args.trend
        )

        historical_data = simulator.generate_historical_data(
            days=args.days,
            interval=args.tick_interval
        )

        print(f"Generated {len(historical_data)} data points\n")

        comparison_results[symbol] = {}

        for name, strategy in strategies.items():
            print(f"Testing {name}...")

            backtest_engine = BacktestEngine(
                initial_capital=args.capital,
                commission_rate=args.commission,
                position_size=args.position_size
            )

            result = backtest_engine.run(
                symbol=symbol,
                historical_data=historical_data,
                strategy=strategy
            )

            comparison_results[symbol][name] = {
                "return": result.strategy_return,
                "win_rate": result.win_rate,
                "trades": result.total_trades,
                "max_dd": result.max_drawdown,
                "sharpe": result.sharpe_ratio
            }

    print(f"\n{'='*70}")
    print("STRATEGY COMPARISON RESULTS")
    print(f"{'='*70}")
    print(f"{'Strategy':<25} {'Return':>12} {'Win Rate':>10} {'Trades':>8} {'Max DD':>10} {'Sharpe':>10}")
    print(f"{'-'*70}")

    for symbol, results in comparison_results.items():
        print(f"\n{symbol}:")
        for name, metrics in results.items():
            print(f"  {name:<23} "
                  f"{metrics['return']*100:>+10.2f}% "
                  f"{metrics['win_rate']*100:>9.1f}% "
                  f"{metrics['trades']:>8} "
                  f"{metrics['max_dd']*100:>9.2f}% "
                  f"{metrics['sharpe']:>10.4f}")

    print(f"\n{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="Stock Market Analysis Engine - Real-time & Backtest",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run real-time monitoring
  python main.py --symbols AAPL GOOGL MSFT --interval 1.0

  # Run backtest with EMA crossover strategy
  python main.py backtest --symbols AAPL --strategy ema --days 30

  # Compare multiple strategies
  python main.py compare --symbols AAPL TSLA --days 60
        """
    )

    parser.add_argument(
        "--symbols", "-s",
        nargs="+",
        default=None,
        help="Stock symbols to monitor (default: AAPL GOOGL MSFT AMZN TSLA)"
    )
    parser.add_argument(
        "--interval", "-i",
        type=float,
        default=1.0,
        help="Update interval in seconds for real-time mode (default: 1.0)"
    )
    parser.add_argument(
        "--storage",
        choices=["csv", "sqlite"],
        default="csv",
        help="Storage type (default: csv)"
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Directory for data storage (default: ./data)"
    )
    parser.add_argument(
        "--websocket",
        action="store_true",
        help="Enable WebSocket server"
    )

    subparsers = parser.add_subparsers(dest="mode", help="Operation mode")

    backtest_parser = subparsers.add_parser("backtest", help="Run historical backtest")
    backtest_parser.add_argument(
        "--strategy",
        choices=["sma", "ema", "macd", "rsi", "combined"],
        default="ema",
        help="Trading strategy (default: ema)"
    )
    backtest_parser.add_argument(
        "--days", "-d",
        type=int,
        default=30,
        help="Number of days of historical data to generate (default: 30)"
    )
    backtest_parser.add_argument(
        "--tick-interval",
        type=float,
        default=60.0,
        help="Interval between ticks in seconds (default: 60)"
    )
    backtest_parser.add_argument(
        "--capital",
        type=float,
        default=100000.0,
        help="Initial capital (default: 100000.0)"
    )
    backtest_parser.add_argument(
        "--commission",
        type=float,
        default=0.001,
        help="Commission rate (default: 0.001 = 0.1%%)"
    )
    backtest_parser.add_argument(
        "--position-size",
        type=float,
        default=1.0,
        help="Position size as fraction of capital (default: 1.0)"
    )
    backtest_parser.add_argument(
        "--volatility",
        type=float,
        default=0.02,
        help="Price volatility (default: 0.02)"
    )
    backtest_parser.add_argument(
        "--trend",
        type=float,
        default=0.0,
        help="Price trend drift per tick (default: 0.0)"
    )
    backtest_parser.add_argument(
        "--base-price",
        type=float,
        default=None,
        help="Base price for simulation (default: random 10-500)"
    )
    backtest_parser.add_argument(
        "--save-results",
        action="store_true",
        help="Save results to CSV files"
    )
    backtest_parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output directory for results"
    )

    compare_parser = subparsers.add_parser("compare", help="Compare multiple strategies")
    compare_parser.add_argument(
        "--days", "-d",
        type=int,
        default=30,
        help="Number of days of historical data"
    )
    compare_parser.add_argument(
        "--tick-interval",
        type=float,
        default=60.0,
        help="Interval between ticks"
    )
    compare_parser.add_argument(
        "--capital",
        type=float,
        default=100000.0,
        help="Initial capital"
    )
    compare_parser.add_argument(
        "--commission",
        type=float,
        default=0.001,
        help="Commission rate"
    )
    compare_parser.add_argument(
        "--position-size",
        type=float,
        default=1.0,
        help="Position size"
    )
    compare_parser.add_argument(
        "--volatility",
        type=float,
        default=0.02,
        help="Price volatility"
    )
    compare_parser.add_argument(
        "--trend",
        type=float,
        default=0.0,
        help="Price trend drift"
    )
    compare_parser.add_argument(
        "--base-price",
        type=float,
        default=None,
        help="Base price"
    )

    args = parser.parse_args()

    if args.mode == "backtest":
        run_backtest_mode(args)
    elif args.mode == "compare":
        run_compare_strategies(args)
    else:
        run_realtime_mode(args)


if __name__ == "__main__":
    main()
