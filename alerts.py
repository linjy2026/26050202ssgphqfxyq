import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Callable, Any, Set, Tuple
from enum import Enum
import json


UTC = timezone.utc


def get_utc_now() -> float:
    return datetime.now(UTC).timestamp()


class AlertType(Enum):
    GOLDEN_CROSS = "golden_cross"
    DEAD_CROSS = "dead_cross"
    RSI_OVERSOLD = "rsi_oversold"
    RSI_OVERBOUGHT = "rsi_overbought"
    MACD_CROSSOVER = "macd_crossover"
    SMA_CROSSOVER = "sma_crossover"
    EMA_CROSSOVER = "ema_crossover"
    PRICE_BREAKOUT = "price_breakout"


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Alert:
    alert_id: str
    symbol: str
    alert_type: AlertType
    severity: AlertSeverity
    timestamp: float
    message: str
    metadata: Dict[str, Any]
    content_hash: str = ""

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["alert_type"] = self.alert_type.value
        data["severity"] = self.severity.value
        data["datetime"] = datetime.fromtimestamp(self.timestamp, tz=UTC).isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "Alert":
        return cls(
            alert_id=data["alert_id"],
            symbol=data["symbol"],
            alert_type=AlertType(data["alert_type"]),
            severity=AlertSeverity(data["severity"]),
            timestamp=data["timestamp"],
            message=data["message"],
            metadata=data.get("metadata", {}),
            content_hash=data.get("content_hash", "")
        )

    def compute_content_hash(self) -> str:
        content = f"{self.symbol}|{self.alert_type.value}|{self.message}"
        return str(hash(content))


class AlertChannel(ABC):
    @abstractmethod
    def send(self, alert: Alert) -> bool:
        pass

    @abstractmethod
    def name(self) -> str:
        pass


class ConsoleAlertChannel(AlertChannel):
    def name(self) -> str:
        return "console"

    def send(self, alert: Alert) -> bool:
        timestamp = datetime.fromtimestamp(alert.timestamp, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[ALERT] {timestamp} - {alert.severity.value.upper()}")
        print(f"  Symbol: {alert.symbol}")
        print(f"  Type: {alert.alert_type.value}")
        print(f"  Message: {alert.message}")
        if alert.metadata:
            print(f"  Details: {alert.metadata}")
        print("-" * 60)
        return True


class FileAlertChannel(AlertChannel):
    def __init__(self, filepath: str):
        self.filepath = filepath
        self._lock = threading.Lock()

    def name(self) -> str:
        return "file"

    def send(self, alert: Alert) -> bool:
        with self._lock:
            try:
                with open(self.filepath, "a", encoding="utf-8") as f:
                    f.write(json.dumps(alert.to_dict(), ensure_ascii=False) + "\n")
                return True
            except Exception as e:
                print(f"Error writing alert to file: {e}")
                return False


class CallbackAlertChannel(AlertChannel):
    def __init__(self, callback: Callable[[Alert], None]):
        self.callback = callback

    def name(self) -> str:
        return "callback"

    def send(self, alert: Alert) -> bool:
        try:
            self.callback(alert)
            return True
        except Exception as e:
            print(f"Error in callback channel: {e}")
            return False


class AlertManager:
    def __init__(self, cooldown_seconds: float = 60.0, enable_content_dedup: bool = True):
        self.channels: List[AlertChannel] = []
        self.cooldown_seconds = cooldown_seconds
        self.enable_content_dedup = enable_content_dedup
        self._last_alerts: Dict[str, Dict[AlertType, float]] = {}
        self._alert_history: List[Alert] = []
        self._alert_count = 0
        self._lock = threading.Lock()
        self._sent_hashes: Set[str] = set()
        self._max_hash_history = 10000

        self.add_channel(ConsoleAlertChannel())

    def add_channel(self, channel: AlertChannel):
        with self._lock:
            self.channels.append(channel)
            print(f"Added alert channel: {channel.name()}")

    def remove_channel(self, channel: AlertChannel):
        with self._lock:
            if channel in self.channels:
                self.channels.remove(channel)
                print(f"Removed alert channel: {channel.name()}")

    def _should_send_alert(self, symbol: str, alert_type: AlertType, content_hash: str = "") -> bool:
        now = get_utc_now()

        with self._lock:
            if self.enable_content_dedup and content_hash:
                if content_hash in self._sent_hashes:
                    return False

            if symbol not in self._last_alerts:
                self._last_alerts[symbol] = {}

            if alert_type not in self._last_alerts[symbol]:
                self._last_alerts[symbol][alert_type] = now
                return True

            last_time = self._last_alerts[symbol][alert_type]
            if (now - last_time) >= self.cooldown_seconds:
                self._last_alerts[symbol][alert_type] = now
                return True

            return False

    def _mark_hash_sent(self, content_hash: str):
        if not content_hash:
            return
        with self._lock:
            self._sent_hashes.add(content_hash)
            if len(self._sent_hashes) > self._max_hash_history:
                oldest = list(self._sent_hashes)[:len(self._sent_hashes) - self._max_hash_history]
                for h in oldest:
                    self._sent_hashes.discard(h)

    def create_alert(
        self,
        symbol: str,
        alert_type: AlertType,
        severity: AlertSeverity,
        message: str,
        metadata: Optional[Dict[str, Any]] = None,
        respect_cooldown: bool = True,
        content_hash: str = ""
    ) -> Optional[Alert]:
        if not content_hash and self.enable_content_dedup:
            temp_alert = Alert(
                alert_id="",
                symbol=symbol,
                alert_type=alert_type,
                severity=severity,
                timestamp=get_utc_now(),
                message=message,
                metadata=metadata or {}
            )
            content_hash = temp_alert.compute_content_hash()

        if respect_cooldown and not self._should_send_alert(symbol, alert_type, content_hash):
            return None

        self._alert_count += 1
        alert = Alert(
            alert_id=f"alert_{self._alert_count}_{int(get_utc_now()*1000)}",
            symbol=symbol,
            alert_type=alert_type,
            severity=severity,
            timestamp=get_utc_now(),
            message=message,
            metadata=metadata or {},
            content_hash=content_hash
        )

        with self._lock:
            self._alert_history.append(alert)

        if content_hash:
            self._mark_hash_sent(content_hash)

        return alert

    def send_alert(self, alert: Alert) -> bool:
        success = True
        channels_snapshot = []
        with self._lock:
            channels_snapshot = list(self.channels)

        for channel in channels_snapshot:
            try:
                if not channel.send(alert):
                    success = False
            except Exception as e:
                print(f"Error sending alert via {channel.name()}: {e}")
                success = False

        return success

    def alert(
        self,
        symbol: str,
        alert_type: AlertType,
        severity: AlertSeverity,
        message: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[Alert]:
        alert = self.create_alert(symbol, alert_type, severity, message, metadata)
        if alert:
            self.send_alert(alert)
        return alert

    def get_alert_history(self, symbol: Optional[str] = None, limit: int = 100) -> List[Alert]:
        with self._lock:
            if symbol:
                filtered = [a for a in self._alert_history if a.symbol == symbol]
                return list(filtered[-limit:]) if limit else list(filtered)
            return list(self._alert_history[-limit:]) if limit else list(self._alert_history)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            by_type = {}
            by_severity = {}
            by_symbol = {}

            for alert in self._alert_history:
                type_key = alert.alert_type.value
                severity_key = alert.severity.value
                symbol_key = alert.symbol

                by_type[type_key] = by_type.get(type_key, 0) + 1
                by_severity[severity_key] = by_severity.get(severity_key, 0) + 1
                by_symbol[symbol_key] = by_symbol.get(symbol_key, 0) + 1

            return {
                "total_alerts": len(self._alert_history),
                "by_type": by_type,
                "by_severity": by_severity,
                "by_symbol": by_symbol
            }

    def clear_sent_hashes(self):
        with self._lock:
            self._sent_hashes.clear()


class SignalDetector:
    def __init__(self, alert_manager: AlertManager):
        self.alert_manager = alert_manager
        self.rsi_oversold_level = 30.0
        self.rsi_overbought_level = 70.0
        self._last_crossover_alerts: Dict[str, Dict[str, float]] = {}

    def check_crossover_signals(
        self,
        symbol: str,
        crossover_type: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[Alert]:
        if crossover_type == "GOLDEN_CROSS":
            return self.alert_manager.create_alert(
                symbol=symbol,
                alert_type=AlertType.GOLDEN_CROSS,
                severity=AlertSeverity.CRITICAL,
                message=f"{symbol} Golden Cross detected - Bullish signal",
                metadata=metadata,
                content_hash=f"{symbol}|golden_cross|{metadata.get('indicator', 'unknown')}" if metadata else None
            )
        elif crossover_type == "DEAD_CROSS":
            return self.alert_manager.create_alert(
                symbol=symbol,
                alert_type=AlertType.DEAD_CROSS,
                severity=AlertSeverity.CRITICAL,
                message=f"{symbol} Dead Cross detected - Bearish signal",
                metadata=metadata,
                content_hash=f"{symbol}|dead_cross|{metadata.get('indicator', 'unknown')}" if metadata else None
            )
        return None

    def check_rsi_signals(
        self,
        symbol: str,
        rsi_value: float,
        prev_rsi: Optional[float] = None
    ) -> Optional[Alert]:
        if rsi_value is None:
            return None

        metadata = {"rsi": rsi_value}

        if prev_rsi is not None:
            if prev_rsi >= self.rsi_oversold_level and rsi_value < self.rsi_oversold_level:
                return self.alert_manager.create_alert(
                    symbol=symbol,
                    alert_type=AlertType.RSI_OVERSOLD,
                    severity=AlertSeverity.WARNING,
                    message=f"{symbol} RSI {rsi_value:.2f} - Oversold condition",
                    metadata=metadata,
                    content_hash=f"{symbol}|rsi_oversold|{rsi_value:.2f}"
                )
            elif prev_rsi <= self.rsi_overbought_level and rsi_value > self.rsi_overbought_level:
                return self.alert_manager.create_alert(
                    symbol=symbol,
                    alert_type=AlertType.RSI_OVERBOUGHT,
                    severity=AlertSeverity.WARNING,
                    message=f"{symbol} RSI {rsi_value:.2f} - Overbought condition",
                    metadata=metadata,
                    content_hash=f"{symbol}|rsi_overbought|{rsi_value:.2f}"
                )

        return None

    def check_all_signals(
        self,
        symbol: str,
        indicator_data: Dict[str, Any],
        prev_indicator_data: Optional[Dict[str, Any]] = None
    ) -> List[Alert]:
        alerts = []

        crossover_detected = indicator_data.get("crossover")
        sma_crossover_detected = indicator_data.get("sma_crossover")
        ema_crossover_detected = indicator_data.get("ema_crossover")

        if crossover_detected:
            alert = self.check_crossover_signals(
                symbol=symbol,
                crossover_type=crossover_detected,
                metadata={"indicator": "MACD", "macd_data": indicator_data.get("macd")}
            )
            if alert:
                alerts.append(alert)
                self.alert_manager.send_alert(alert)

        if sma_crossover_detected:
            alert = self.check_crossover_signals(
                symbol=symbol,
                crossover_type=sma_crossover_detected,
                metadata={"indicator": "SMA"}
            )
            if alert:
                alerts.append(alert)
                self.alert_manager.send_alert(alert)

        if ema_crossover_detected:
            alert = self.check_crossover_signals(
                symbol=symbol,
                crossover_type=ema_crossover_detected,
                metadata={"indicator": "EMA"}
            )
            if alert:
                alerts.append(alert)
                self.alert_manager.send_alert(alert)

        if "rsi" in indicator_data and indicator_data["rsi"] is not None:
            prev_rsi = None
            if prev_indicator_data:
                prev_rsi = prev_indicator_data.get("rsi")

            alert = self.check_rsi_signals(
                symbol=symbol,
                rsi_value=indicator_data["rsi"],
                prev_rsi=prev_rsi
            )
            if alert:
                alerts.append(alert)
                self.alert_manager.send_alert(alert)

        return alerts
