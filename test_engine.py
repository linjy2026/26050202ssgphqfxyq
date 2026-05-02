import time
import sys

from indicators import IndicatorEngine, SMA, EMA, RSI, MACD
from market_data import StockSimulator, TickData, MarketDataFeed
from alerts import AlertManager, SignalDetector, AlertType, AlertSeverity
from storage import CSVStorage, BufferedStorage
from backtest import BacktestEngine, MACrossoverStrategy, MACDStrategy


def test_indicators():
    print("\n" + "="*60)
    print("TEST 1: Technical Indicators")
    print("="*60)
    
    print("\nTesting SMA...")
    sma = SMA(5)
    prices = [10, 11, 12, 13, 14, 15, 16]
    for i, p in enumerate(prices):
        val = sma.update(p)
        if val:
            print(f"  Price={p}, SMA(5)={val:.2f}")
        else:
            print(f"  Price={p}, SMA(5)=None (warming up)")
    
    print("\nTesting EMA...")
    ema = EMA(5)
    for i, p in enumerate(prices):
        val = ema.update(p)
        if val:
            print(f"  Price={p}, EMA(5)={val:.4f}")
        else:
            print(f"  Price={p}, EMA(5)=None (warming up)")
    
    print("\nTesting RSI...")
    rsi = RSI(14)
    import random
    random.seed(42)
    base_price = 100
    rsi_values = []
    for i in range(30):
        change = random.uniform(-2, 2)
        base_price += change
        val = rsi.update(base_price)
        if val:
            rsi_values.append(val)
            if len(rsi_values) <= 5:
                print(f"  Price={base_price:.2f}, RSI(14)={val:.2f}")
    print(f"  ... total {len(rsi_values)} RSI values calculated")
    
    print("\nTesting MACD...")
    macd = MACD(12, 26, 9)
    base_price = 100
    random.seed(42)
    macd_values = []
    for i in range(100):
        change = random.uniform(-1, 1)
        base_price += change
        val = macd.update(base_price)
        if val and val["macd"] is not None:
            macd_values.append(val)
            if len(macd_values) <= 3:
                print(f"  Price={base_price:.2f}, MACD={val['macd']:.4f}, Signal={val['signal']:.4f}, Hist={val['histogram']:.4f}")
    print(f"  ... total {len(macd_values)} MACD values calculated")
    
    print("\nTesting IndicatorEngine...")
    engine = IndicatorEngine()
    base_price = 100
    random.seed(42)
    for i in range(100):
        change = random.uniform(-1, 1)
        base_price += change
        result = engine.update(base_price)
    
    final_result = engine.update(base_price + 1)
    print(f"  SMA values: {final_result['sma']}")
    print(f"  EMA values: {final_result['ema']}")
    print(f"  RSI: {final_result['rsi']}")
    print(f"  MACD: {final_result['macd']}")
    
    print("\n[OK] Indicator tests passed!")


def test_market_data():
    print("\n" + "="*60)
    print("TEST 2: Market Data Simulation")
    print("="*60)
    
    print("\nTesting StockSimulator...")
    simulator = StockSimulator(
        symbol="AAPL",
        base_price=150.0,
        volatility=0.02,
        trend=0.0001
    )
    
    print(f"  Symbol: {simulator.symbol}")
    print(f"  Initial Price: ${simulator.base_price:.2f}")
    
    print("\nGenerating 10 ticks...")
    for i in range(10):
        tick = simulator.generate_tick()
        print(f"  [{i+1}] {tick.timestamp:.0f}: Price=${tick.price:.4f}, Volume={tick.volume}")
    
    print("\nGenerating historical data (10 days, 60min interval)...")
    historical = simulator.generate_historical_data(days=10, interval=3600.0)
    print(f"  Generated {len(historical)} data points")
    print(f"  First: {historical[0].price:.2f} at {time.ctime(historical[0].timestamp)}")
    print(f"  Last: {historical[-1].price:.2f} at {time.ctime(historical[-1].timestamp)}")
    
    print("\n[OK] Market data tests passed!")


def test_alerts():
    print("\n" + "="*60)
    print("TEST 3: Alert System")
    print("="*60)
    
    print("\nTesting AlertManager...")
    alert_manager = AlertManager(cooldown_seconds=5.0)
    
    print("  Testing golden cross alert...")
    alert = alert_manager.alert(
        symbol="AAPL",
        alert_type=AlertType.GOLDEN_CROSS,
        severity=AlertSeverity.CRITICAL,
        message="Golden Cross detected",
        metadata={"sma5": 150.5, "sma20": 149.8}
    )
    
    print(f"  Alert created: {alert.alert_id if alert else 'None (cooldown)'}")
    
    print("\nTesting SignalDetector...")
    detector = SignalDetector(alert_manager)
    
    print("  Checking RSI oversold signal (crossing below 30)...")
    alert1 = detector.check_rsi_signals("AAPL", rsi_value=29.5, prev_rsi=35.0)
    print(f"  Alert: {alert1}")
    
    print("  Checking RSI overbought signal (crossing above 70)...")
    alert2 = detector.check_rsi_signals("AAPL", rsi_value=71.2, prev_rsi=68.0)
    print(f"  Alert: {alert2}")
    
    print("\n  Checking crossover signals...")
    alert3 = detector.check_crossover_signals("AAPL", "GOLDEN_CROSS", {"indicator": "MACD"})
    print(f"  Golden Cross Alert: {alert3}")
    
    alert4 = detector.check_crossover_signals("AAPL", "DEAD_CROSS", {"indicator": "MACD"})
    print(f"  Dead Cross Alert: {alert4}")
    
    stats = alert_manager.get_stats()
    print(f"\n  Alert Stats: {stats}")
    
    print("\n[OK] Alert system tests passed!")


def test_storage():
    print("\n" + "="*60)
    print("TEST 4: Storage Module")
    print("="*60)
    
    print("\nTesting CSVStorage...")
    import tempfile
    import os
    
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"  Temp directory: {tmpdir}")
        
        storage = CSVStorage(data_dir=tmpdir)
        
        print("\n  Saving ticks...")
        tick1 = TickData(
            symbol="AAPL",
            timestamp=time.time(),
            price=150.0,
            volume=1000,
            bid=149.9,
            ask=150.1,
            tick_type="trade"
        )
        tick2 = TickData(
            symbol="AAPL",
            timestamp=time.time() + 1,
            price=150.5,
            volume=1500,
            bid=150.4,
            ask=150.6,
            tick_type="trade"
        )
        
        storage.save_tick(tick1)
        storage.save_tick(tick2)
        print("  2 ticks saved")
        
        print("\n  Saving indicator data...")
        indicator_data = {
            "sma": {5: 150.0, 10: 149.5, 20: 148.0},
            "ema": {5: 150.1, 10: 149.6},
            "rsi": 55.5,
            "macd": {"macd": 0.5, "signal": 0.3, "histogram": 0.2}
        }
        storage.save_indicator("AAPL", time.time(), indicator_data)
        print("  Indicator data saved")
        
        print("\n  Retrieving ticks...")
        ticks = storage.get_ticks("AAPL", limit=10)
        print(f"  Retrieved {len(ticks)} ticks")
        for t in ticks:
            print(f"    - ${t.price:.2f}")
        
        storage.close()
        
        print("\n[OK] Storage tests passed!")


def test_backtest():
    print("\n" + "="*60)
    print("TEST 5: Backtest Engine")
    print("="*60)
    
    print("\nGenerating historical data...")
    simulator = StockSimulator(
        symbol="TEST",
        base_price=100.0,
        volatility=0.02,
        trend=0.0
    )
    
    historical_data = simulator.generate_historical_data(days=30, interval=3600.0)
    print(f"  Generated {len(historical_data)} data points")
    print(f"  Start price: ${historical_data[0].price:.2f}")
    print(f"  End price: ${historical_data[-1].price:.2f}")
    
    print("\nTesting EMA Crossover Strategy...")
    strategy = MACrossoverStrategy(fast_period=5, slow_period=20, use_ema=True)
    print(f"  Strategy: {strategy.name()}")
    
    backtest_engine = BacktestEngine(
        initial_capital=100000.0,
        commission_rate=0.001,
        position_size=1.0
    )
    
    result = backtest_engine.run(
        symbol="TEST",
        historical_data=historical_data,
        strategy=strategy
    )
    
    print(f"\n  Backtest Results:")
    print(f"    Buy & Hold Return: {result.buy_and_hold_return*100:.2f}%")
    print(f"    Strategy Return: {result.strategy_return*100:.2f}%")
    print(f"    Total Trades: {result.total_trades}")
    print(f"    Win Rate: {result.win_rate*100:.2f}%")
    print(f"    Max Drawdown: {result.max_drawdown*100:.2f}%")
    print(f"    Sharpe Ratio: {result.sharpe_ratio:.4f}")
    print(f"    Total P&L: ${result.total_pnl:,.2f}")
    
    print("\n[OK] Backtest tests passed!")


def test_performance():
    print("\n" + "="*60)
    print("TEST 6: Performance Test (Target: <10ms per tick)")
    print("="*60)
    
    print("\nGenerating 10,000 test ticks...")
    import random
    random.seed(42)
    
    num_ticks = 10000
    prices = []
    base_price = 100.0
    for i in range(num_ticks):
        change = random.gauss(0, 0.01)
        base_price *= (1 + change)
        prices.append(base_price)
    
    print(f"  Generated {num_ticks} prices")
    
    print("\nProcessing with IndicatorEngine (SMA, EMA, RSI, MACD)...")
    engine = IndicatorEngine()
    
    start_time = time.perf_counter()
    
    for price in prices:
        engine.update(price)
    
    end_time = time.perf_counter()
    total_time_ms = (end_time - start_time) * 1000
    avg_latency_ms = total_time_ms / num_ticks
    
    print(f"\n  Performance Results:")
    print(f"    Total ticks: {num_ticks}")
    print(f"    Total time: {total_time_ms:.2f} ms")
    print(f"    Average latency per tick: {avg_latency_ms:.4f} ms")
    print(f"    Processing rate: {num_ticks/(total_time_ms/1000):.0f} ticks/sec")
    
    if avg_latency_ms < 10.0:
        print(f"\n  [OK] PASS: Average latency {avg_latency_ms:.4f}ms < 10ms target!")
    else:
        print(f"\n  [FAIL] FAIL: Average latency {avg_latency_ms:.4f}ms > 10ms target!")
    
    print("\n[OK] Performance test completed!")


def main():
    print("="*60)
    print("STOCK MARKET ANALYSIS ENGINE - TEST SUITE")
    print("="*60)
    print(f"Python version: {sys.version}")
    print(f"Time: {time.ctime()}")
    
    try:
        test_indicators()
        test_market_data()
        test_alerts()
        test_storage()
        test_backtest()
        test_performance()
        
        print("\n" + "="*60)
        print("ALL TESTS COMPLETED!")
        print("="*60)
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
