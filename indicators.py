import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple
import math


class SMA:
    def __init__(self, period: int):
        if period <= 0:
            raise ValueError(f"Period must be positive, got {period}")
        self.period = period
        self.prices = deque(maxlen=period)
        self.sum = 0.0
        self._count = 0

    def update(self, price: float) -> Optional[float]:
        if len(self.prices) == self.period:
            self.sum -= self.prices[0]
        else:
            self._count += 1
        self.prices.append(price)
        self.sum += price
        if len(self.prices) == self.period:
            return self.sum / self.period
        return None

    def get_value(self) -> Optional[float]:
        if len(self.prices) == self.period and self.period > 0:
            return self.sum / self.period
        return None

    def is_ready(self) -> bool:
        return len(self.prices) >= self.period


class EMA:
    def __init__(self, period: int):
        if period <= 0:
            raise ValueError(f"Period must be positive, got {period}")
        self.period = period
        self.alpha = 2.0 / (period + 1)
        self.current = None
        self.initialized = False
        self._count = 0

    def update(self, price: float) -> Optional[float]:
        if not self.initialized:
            self.current = price
            self.initialized = True
            self._count = 1
            return None
        self._count += 1
        self.current = (price * self.alpha) + (self.current * (1 - self.alpha))
        return self.current

    def get_value(self) -> Optional[float]:
        return self.current

    def is_ready(self) -> bool:
        return self.initialized


class RSI:
    def __init__(self, period: int = 14):
        if period <= 0:
            raise ValueError(f"Period must be positive, got {period}")
        self.period = period
        self.gains = deque(maxlen=period)
        self.losses = deque(maxlen=period)
        self.prev_price = None
        self.avg_gain = 0.0
        self.avg_loss = 0.0
        self._count = 0

    def update(self, price: float) -> Optional[float]:
        if self.prev_price is None:
            self.prev_price = price
            return None

        delta = price - self.prev_price
        gain = max(delta, 0)
        loss = max(-delta, 0)

        self.gains.append(gain)
        self.losses.append(loss)
        self._count += 1

        if len(self.gains) < self.period:
            self.avg_gain = sum(self.gains) / len(self.gains) if self.gains else 0.0
            self.avg_loss = sum(self.losses) / len(self.losses) if self.losses else 0.0
            self.prev_price = price

            if len(self.gains) == self.period:
                return self._calculate_rsi()
            return None

        self.avg_gain = (self.avg_gain * (self.period - 1) + gain) / self.period
        self.avg_loss = (self.avg_loss * (self.period - 1) + loss) / self.period

        self.prev_price = price

        return self._calculate_rsi()

    def _calculate_rsi(self) -> float:
        if self.avg_loss == 0:
            return 100.0 if self.avg_gain > 0 else 50.0
        rs = self.avg_gain / self.avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))
        if math.isnan(rsi) or math.isinf(rsi):
            return 50.0
        return max(0.0, min(100.0, rsi))

    def get_value(self) -> Optional[float]:
        if len(self.gains) >= self.period:
            return self._calculate_rsi()
        return None

    def is_ready(self) -> bool:
        return len(self.gains) >= self.period


class MACD:
    def __init__(self, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9):
        if fast_period <= 0 or slow_period <= 0 or signal_period <= 0:
            raise ValueError("All periods must be positive")
        if fast_period >= slow_period:
            raise ValueError(f"Fast period ({fast_period}) must be less than slow period ({slow_period})")
        self.fast_ema = EMA(fast_period)
        self.slow_ema = EMA(slow_period)
        self.signal_ema = EMA(signal_period)
        self.macd_line = None
        self.signal_line = None
        self.histogram = None
        self.prev_macd = None
        self.prev_signal = None
        self.signal_ready = False
        self._count = 0

    def update(self, price: float) -> Optional[Dict[str, Optional[float]]]:
        fast = self.fast_ema.update(price)
        slow = self.slow_ema.update(price)

        if fast is not None and slow is not None:
            self.prev_macd = self.macd_line
            self.macd_line = fast - slow
            self._count += 1

            self.prev_signal = self.signal_line
            signal = self.signal_ema.update(self.macd_line)

            if self.signal_ready and signal is not None:
                self.signal_line = signal
                self.histogram = self.macd_line - self.signal_line
                return self._build_result()

            if signal is not None:
                self.signal_ready = True
                self.signal_line = signal
                self.histogram = self.macd_line - self.signal_line
                return self._build_result()
        return None

    def _build_result(self) -> Dict[str, Optional[float]]:
        return {
            "macd": self.macd_line,
            "signal": self.signal_line,
            "histogram": self.histogram
        }

    def get_value(self) -> Optional[Dict[str, Optional[float]]]:
        if self.macd_line is not None and self.signal_line is not None:
            return self._build_result()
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

    def is_ready(self) -> bool:
        return self.signal_ready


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
        self._max_history = 1000

    def update(self, price: float) -> Dict:
        result = {
            "sma": {},
            "ema": {},
            "rsi": None,
            "macd": None,
            "crossover": None
        }

        for period, indicator in list(self.sma_indicators.items()):
            value = indicator.update(price)
            result["sma"][period] = value

        for period, indicator in list(self.ema_indicators.items()):
            value = indicator.update(price)
            result["ema"][period] = value

        result["rsi"] = self.rsi.update(price)
        result["macd"] = self.macd.update(price)
        result["crossover"] = self.macd.detect_crossover()

        if len(self.history) >= self._max_history:
            self.history = self.history[-self._max_history:]
        self.history.append(result)
        return result

    def detect_sma_crossover(self) -> Optional[str]:
        if 5 not in self.sma_indicators or 20 not in self.sma_indicators:
            return None
        short_sma = self.sma_indicators[5].get_value()
        long_sma = self.sma_indicators[20].get_value()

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
        if 5 not in self.ema_indicators or 20 not in self.ema_indicators:
            return None
        short_ema = self.ema_indicators[5].get_value()
        long_ema = self.ema_indicators[20].get_value()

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

    def is_ready(self) -> bool:
        return (self.rsi.is_ready() and
                self.macd.is_ready() and
                all(ind.is_ready() for ind in self.sma_indicators.values()) and
                all(ind.is_ready() for ind in self.ema_indicators.values()))
