import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple


class SMA:
    def __init__(self, period: int):
        self.period = period
        self.prices = deque(maxlen=period)
        self.sum = 0.0

    def update(self, price: float) -> Optional[float]:
        if len(self.prices) == self.period:
            self.sum -= self.prices[0]
        self.prices.append(price)
        self.sum += price
        if len(self.prices) == self.period:
            return self.sum / self.period
        return None

    def get_value(self) -> Optional[float]:
        if len(self.prices) == self.period:
            return self.sum / self.period
        return None


class EMA:
    def __init__(self, period: int):
        self.period = period
        self.alpha = 2.0 / (period + 1)
        self.current = None
        self.initialized = False

    def update(self, price: float) -> Optional[float]:
        if not self.initialized:
            self.current = price
            self.initialized = True
            return None
        self.current = (price * self.alpha) + (self.current * (1 - self.alpha))
        return self.current

    def get_value(self) -> Optional[float]:
        return self.current


class RSI:
    def __init__(self, period: int = 14):
        self.period = period
        self.gains = deque(maxlen=period)
        self.losses = deque(maxlen=period)
        self.prev_price = None
        self.avg_gain = 0.0
        self.avg_loss = 0.0

    def update(self, price: float) -> Optional[float]:
        if self.prev_price is None:
            self.prev_price = price
            return None
        
        delta = price - self.prev_price
        gain = max(delta, 0)
        loss = max(-delta, 0)
        
        if len(self.gains) < self.period:
            self.gains.append(gain)
            self.losses.append(loss)
            self.avg_gain = sum(self.gains) / len(self.gains)
            self.avg_loss = sum(self.losses) / len(self.losses)
            self.prev_price = price
            
            if len(self.gains) == self.period:
                rs = self.avg_gain / self.avg_loss if self.avg_loss != 0 else 100
                rsi = 100 - (100 / (1 + rs))
                return rsi
            return None
        
        old_gain = self.gains[0]
        old_loss = self.losses[0]
        self.gains.append(gain)
        self.losses.append(loss)
        
        self.avg_gain = (self.avg_gain * (self.period - 1) + gain) / self.period
        self.avg_loss = (self.avg_loss * (self.period - 1) + loss) / self.period
        
        self.prev_price = price
        
        rs = self.avg_gain / self.avg_loss if self.avg_loss != 0 else 100
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def get_value(self) -> Optional[float]:
        if len(self.gains) >= self.period:
            rs = self.avg_gain / self.avg_loss if self.avg_loss != 0 else 100
            rsi = 100 - (100 / (1 + rs))
            return rsi
        return None


class MACD:
    def __init__(self, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9):
        self.fast_ema = EMA(fast_period)
        self.slow_ema = EMA(slow_period)
        self.signal_ema = EMA(signal_period)
        self.macd_line = None
        self.signal_line = None
        self.histogram = None
        self.prev_macd = None
        self.prev_signal = None
        self.signal_ready = False

    def update(self, price: float) -> Optional[Dict[str, Optional[float]]]:
        fast = self.fast_ema.update(price)
        slow = self.slow_ema.update(price)
        
        if fast is not None and slow is not None:
            self.prev_macd = self.macd_line
            self.macd_line = fast - slow
            
            self.prev_signal = self.signal_line
            signal = self.signal_ema.update(self.macd_line)
            
            if self.signal_ready:
                self.signal_line = signal
                self.histogram = self.macd_line - self.signal_line
                return {
                    "macd": self.macd_line,
                    "signal": self.signal_line,
                    "histogram": self.histogram
                }
            
            if signal is not None:
                self.signal_ready = True
                self.signal_line = signal
                self.histogram = self.macd_line - self.signal_line
                return {
                    "macd": self.macd_line,
                    "signal": self.signal_line,
                    "histogram": self.histogram
                }
        return None

    def get_value(self) -> Optional[Dict[str, Optional[float]]]:
        if self.macd_line is not None and self.signal_line is not None:
            return {
                "macd": self.macd_line,
                "signal": self.signal_line,
                "histogram": self.histogram
            }
        return None

    def detect_crossover(self) -> Optional[str]:
        if self.prev_macd is None or self.prev_signal is None:
            return None
        if self.macd_line is None or self.signal_line is None:
            return None
        
        prev_above = self.prev_macd > self.prev_signal
        current_above = self.macd_line > self.signal_line
        
        if not prev_above and current_above:
            return "GOLDEN_CROSS"
        elif prev_above and not current_above:
            return "DEAD_CROSS"
        return None


class IndicatorEngine:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {
            "sma": [5, 10, 20, 60],
            "ema": [5, 10, 20, 60],
            "rsi": 14,
            "macd": {"fast": 12, "slow": 26, "signal": 9}
        }
        
        self.sma_indicators = {p: SMA(p) for p in self.config["sma"]}
        self.ema_indicators = {p: EMA(p) for p in self.config["ema"]}
        self.rsi = RSI(self.config["rsi"])
        self.macd = MACD(
            self.config["macd"]["fast"],
            self.config["macd"]["slow"],
            self.config["macd"]["signal"]
        )
        
        self.history: List[Dict] = []

    def update(self, price: float) -> Dict:
        result = {
            "sma": {},
            "ema": {},
            "rsi": None,
            "macd": None,
            "crossover": None
        }
        
        for period, indicator in self.sma_indicators.items():
            value = indicator.update(price)
            result["sma"][period] = value
        
        for period, indicator in self.ema_indicators.items():
            value = indicator.update(price)
            result["ema"][period] = value
        
        result["rsi"] = self.rsi.update(price)
        result["macd"] = self.macd.update(price)
        result["crossover"] = self.macd.detect_crossover()
        
        self.history.append(result)
        return result

    def detect_sma_crossover(self) -> Optional[str]:
        short_sma = self.sma_indicators[5].get_value() if 5 in self.sma_indicators else None
        long_sma = self.sma_indicators[20].get_value() if 20 in self.sma_indicators else None
        
        if short_sma is None or long_sma is None:
            return None
        
        if len(self.history) < 2:
            return None
        
        prev = self.history[-2]
        prev_short = prev["sma"].get(5)
        prev_long = prev["sma"].get(20)
        
        if prev_short is None or prev_long is None:
            return None
        
        if prev_short <= prev_long and short_sma > long_sma:
            return "GOLDEN_CROSS"
        elif prev_short >= prev_long and short_sma < long_sma:
            return "DEAD_CROSS"
        
        return None

    def detect_ema_crossover(self) -> Optional[str]:
        short_ema = self.ema_indicators[5].get_value() if 5 in self.ema_indicators else None
        long_ema = self.ema_indicators[20].get_value() if 20 in self.ema_indicators else None
        
        if short_ema is None or long_ema is None:
            return None
        
        if len(self.history) < 2:
            return None
        
        prev = self.history[-2]
        prev_short = prev["ema"].get(5)
        prev_long = prev["ema"].get(20)
        
        if prev_short is None or prev_long is None:
            return None
        
        if prev_short <= prev_long and short_ema > long_ema:
            return "GOLDEN_CROSS"
        elif prev_short >= prev_long and short_ema < long_ema:
            return "DEAD_CROSS"
        
        return None
