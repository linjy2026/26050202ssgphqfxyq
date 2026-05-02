import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple
import math
import threading
from copy import deepcopy


class SMA:
    def __init__(self, period: int):
        if period <= 0:
            raise ValueError(f"Period must be positive, got {period}")
        self.period = period
        self._prices = deque(maxlen=period)
        self._sum = 0.0
        self._count = 0
        self._lock = threading.Lock()

    def update(self, price: float) -> Optional[float]:
        with self._lock:
            if len(self._prices) == self.period:
                self._sum -= self._prices[0]
            else:
                self._count += 1
            self._prices.append(price)
            self._sum += price
            if len(self._prices) == self.period:
                return self._sum / self.period
            return None

    def get_value(self) -> Optional[float]:
        with self._lock:
            if len(self._prices) == self.period and self.period > 0:
                return self._sum / self.period
            return None

    def is_ready(self) -> bool:
        with self._lock:
            return len(self._prices) >= self.period

    def reset(self):
        with self._lock:
            self._prices.clear()
            self._sum = 0.0
            self._count = 0


class EMA:
    def __init__(self, period: int):
        if period <= 0:
            raise ValueError(f"Period must be positive, got {period}")
        self.period = period
        self.alpha = 2.0 / (period + 1)
        self._current = None
        self._initialized = False
        self._count = 0
        self._lock = threading.Lock()

    def update(self, price: float) -> Optional[float]:
        with self._lock:
            if not self._initialized:
                self._current = price
                self._initialized = True
                self._count = 1
                return None
            self._count += 1
            self._current = (price * self.alpha) + (self._current * (1 - self.alpha))
            return self._current

    def get_value(self) -> Optional[float]:
        with self._lock:
            return self._current

    def is_ready(self) -> bool:
        with self._lock:
            return self._initialized

    def reset(self):
        with self._lock:
            self._current = None
            self._initialized = False
            self._count = 0


class RSI:
    def __init__(self, period: int = 14):
        if period <= 0:
            raise ValueError(f"Period must be positive, got {period}")
        self.period = period
        self._gains = deque(maxlen=period)
        self._losses = deque(maxlen=period)
        self._prev_price = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self._lock = threading.Lock()

    def update(self, price: float) -> Optional[float]:
        with self._lock:
            if self._prev_price is None:
                self._prev_price = price
                return None

            delta = price - self._prev_price
            gain = max(delta, 0)
            loss = max(-delta, 0)

            self._gains.append(gain)
            self._losses.append(loss)
            self._count += 1

            if len(self._gains) < self.period:
                self._avg_gain = sum(self._gains) / len(self._gains) if self._gains else 0.0
                self._avg_loss = sum(self._losses) / len(self._losses) if self._losses else 0.0
                self._prev_price = price

                if len(self._gains) == self.period:
                    return self._calculate_rsi()
                return None

            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period

            self._prev_price = price

            return self._calculate_rsi()

    def _calculate_rsi(self) -> float:
        if self._avg_loss == 0:
            return 100.0 if self._avg_gain > 0 else 50.0
        rs = self._avg_gain / self._avg_loss
        rsi = 100.0 - (100.0 / (1.0 + rs))
        if math.isnan(rsi) or math.isinf(rsi):
            return 50.0
        return max(0.0, min(100.0, rsi))

    def get_value(self) -> Optional[float]:
        with self._lock:
            if len(self._gains) >= self.period:
                return self._calculate_rsi()
            return None

    def is_ready(self) -> bool:
        with self._lock:
            return len(self._gains) >= self.period

    def reset(self):
        with self._lock:
            self._gains.clear()
            self._losses.clear()
            self._prev_price = None
            self._avg_gain = 0.0
            self._avg_loss = 0.0
            self._count = 0


class MACD:
    def __init__(self, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9):
        if fast_period <= 0 or slow_period <= 0 or signal_period <= 0:
            raise ValueError("All periods must be positive")
        if fast_period >= slow_period:
            raise ValueError(f"Fast period ({fast_period}) must be less than slow period ({slow_period})")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self._fast_ema = EMA(fast_period)
        self._slow_ema = EMA(slow_period)
        self._signal_ema = EMA(signal_period)
        self._macd_line = None
        self._signal_line = None
        self._histogram = None
        self._prev_macd = None
        self._prev_signal = None
        self._signal_ready = False
        self._count = 0
        self._lock = threading.Lock()

    def update(self, price: float) -> Optional[Dict[str, Optional[float]]]:
        with self._lock:
            fast = self._fast_ema.update(price)
            slow = self._slow_ema.update(price)

            if fast is not None and slow is not None:
                self._prev_macd = self._macd_line
                self._macd_line = fast - slow
                self._count += 1

                self._prev_signal = self._signal_line
                signal = self._signal_ema.update(self._macd_line)

                if self._signal_ready and signal is not None:
                    self._signal_line = signal
                    self._histogram = self._macd_line - self._signal_line
                    return self._build_result()

                if signal is not None:
                    self._signal_ready = True
                    self._signal_line = signal
                    self._histogram = self._macd_line - self._signal_line
                    return self._build_result()
        return None

    def _build_result(self) -> Dict[str, Optional[float]]:
        return {
            "macd": self._macd_line,
            "signal": self._signal_line,
            "histogram": self._histogram
        }

    def get_value(self) -> Optional[Dict[str, Optional[float]]]:
        with self._lock:
            if self._macd_line is not None and self._signal_line is not None:
                return self._build_result()
            return None

    def detect_crossover(self) -> Optional[str]:
        with self._lock:
            if self._prev_macd is None or self._prev_signal is None:
                return None
            if self._macd_line is None or self._signal_line is None:
                return None

            prev_above = self._prev_macd > self._prev_signal
            current_above = self._macd_line > self._signal_line

            if not prev_above and current_above:
                return "GOLDEN_CROSS"
            elif prev_above and not current_above:
                return "DEAD_CROSS"
            return None

    def is_ready(self) -> bool:
        with self._lock:
            return self._signal_ready

    def reset(self):
        with self._lock:
            self._fast_ema.reset()
            self._slow_ema.reset()
            self._signal_ema.reset()
            self._macd_line = None
            self._signal_line = None
            self._histogram = None
            self._prev_macd = None
            self._prev_signal = None
            self._signal_ready = False
            self._count = 0


class IndicatorEngine:
    def __init__(self, config: Optional[Dict] = None):
        self._config = config or {
            "sma": [5, 10, 20, 60],
            "ema": [5, 10, 20, 60],
            "rsi": 14,
            "macd": {"fast": 12, "slow": 26, "signal": 9}
        }

        self._sma_indicators = {p: SMA(p) for p in self._config["sma"]}
        self._ema_indicators = {p: EMA(p) for p in self._config["ema"]}
        self._rsi = RSI(self._config["rsi"])
        self._macd = MACD(
            self._config["macd"]["fast"],
            self._config["macd"]["slow"],
            self._config["macd"]["signal"]
        )

        self._history: List[Dict] = []
        self._max_history = 1000
        self._lock = threading.Lock()

    def update(self, price: float) -> Dict:
        result = {
            "sma": {},
            "ema": {},
            "rsi": None,
            "macd": None,
            "crossover": None
        }

        for period in self._config["sma"]:
            value = self._sma_indicators[period].update(price)
            result["sma"][period] = value

        for period in self._config["ema"]:
            value = self._ema_indicators[period].update(price)
            result["ema"][period] = value

        result["rsi"] = self._rsi.update(price)
        result["macd"] = self._macd.update(price)
        result["crossover"] = self._macd.detect_crossover()

        with self._lock:
            if len(self._history) >= self._max_history:
                self._history = self._history[-self._max_history:]
            self._history.append(result)
        return result

    def detect_sma_crossover(self) -> Optional[str]:
        if 5 not in self._sma_indicators or 20 not in self._sma_indicators:
            return None
        short_sma = self._sma_indicators[5].get_value()
        long_sma = self._sma_indicators[20].get_value()

        if short_sma is None or long_sma is None:
            return None

        with self._lock:
            if len(self._history) < 2:
                return None
            prev = self._history[-2]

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
        if 5 not in self._ema_indicators or 20 not in self._ema_indicators:
            return None
        short_ema = self._ema_indicators[5].get_value()
        long_ema = self._ema_indicators[20].get_value()

        if short_ema is None or long_ema is None:
            return None

        with self._lock:
            if len(self._history) < 2:
                return None
            prev = self._history[-2]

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
        return (self._rsi.is_ready() and
                self._macd.is_ready() and
                all(ind.is_ready() for ind in self._sma_indicators.values()) and
                all(ind.is_ready() for ind in self._ema_indicators.values()))

    def reset(self):
        with self._lock:
            for ind in self._sma_indicators.values():
                ind.reset()
            for ind in self._ema_indicators.values():
                ind.reset()
            self._rsi.reset()
            self._macd.reset()
            self._history.clear()

    def get_snapshot(self) -> Dict:
        with self._lock:
            snapshot = {
                "sma": {p: ind.get_value() for p, ind in self._sma_indicators.items()},
                "ema": {p: ind.get_value() for p, ind in self._ema_indicators.items()},
                "rsi": self._rsi.get_value(),
                "macd": self._macd.get_value()
            }
        return snapshot
