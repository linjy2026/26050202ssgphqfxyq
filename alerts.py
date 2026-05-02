import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, List, Optional, Callable, Any
from enum import Enum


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
    
    def to_dict(self) -> Dict:
        data = asdict(self)
        data["alert_type"] = self.alert_type.value
        data["severity"] = self.severity.value
        data["datetime"] = datetime.fromtimestamp(self.timestamp).isoformat()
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
            metadata=data.get("metadata", {})
        )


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
        timestamp = datetime.fromtimestamp(alert.timestamp).strftime("%Y-%m-%d %H:%M:%S")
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
    def __init__(self, cooldown_seconds: float = 60.0):
        self.channels: List[AlertChannel] = []
        self.cooldown_seconds = cooldown_seconds
        self._last_alerts: Dict[str, Dict[AlertType, float]] = {}
        self._alert_history: List[Alert] = []
        self._alert_count = 0
        self._lock = threading.Lock()
        
        self.add_channel(ConsoleAlertChannel())
    
    def add_channel(self, channel: AlertChannel):
        self.channels.append(channel)
        print(f"Added alert channel: {channel.name()}")
    
    def remove_channel(self, channel: AlertChannel):
        if channel in self.channels:
            self.channels.remove(channel)
            print(f"Removed alert channel: {channel.name()}")
    
    def _should_send_alert(self, symbol: str, alert_type: AlertType) -> bool:
        now = time.time()
        
        with self._lock:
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
    
    def create_alert(
        self,
        symbol: str,
        alert_type: AlertType,
        severity: AlertSeverity,
        message: str,
        metadata: Optional[Dict[str, Any]] = None,
        respect_cooldown: bool = True
    ) -> Optional[Alert]:
        if respect_cooldown and not self._should_send_alert(symbol, alert_type):
            return None
        
        self._alert_count += 1
        alert = Alert(
            alert_id=f"alert_{self._alert_count}_{int(time.time()*1000)}",
            symbol=symbol,
            alert_type=alert_type,
            severity=severity,
            timestamp=time.time(),
            message=message,
            metadata=metadata or {}
        )
        
        with self._lock:
            self._alert_history.append(alert)
        
        return alert
    
    def send_alert(self, alert: Alert) -> bool:
        success = True
        for channel in self.channels:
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
                return filtered[-limit:] if limit else filtered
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


class SignalDetector:
    def __init__(self, alert_manager: AlertManager):
        self.alert_manager = alert_manager
        self.rsi_oversold_level = 30.0
        self.rsi_overbought_level = 70.0
    
    def check_crossover_signals(
        self,
        symbol: str,
        crossover_type: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[Alert]:
        if crossover_type == "GOLDEN_CROSS":
            return self.alert_manager.alert(
                symbol=symbol,
                alert_type=AlertType.GOLDEN_CROSS,
                severity=AlertSeverity.CRITICAL,
                message=f"{symbol} Golden Cross detected - Bullish signal",
                metadata=metadata
            )
        elif crossover_type == "DEAD_CROSS":
            return self.alert_manager.alert(
                symbol=symbol,
                alert_type=AlertType.DEAD_CROSS,
                severity=AlertSeverity.CRITICAL,
                message=f"{symbol} Dead Cross detected - Bearish signal",
                metadata=metadata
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
                return self.alert_manager.alert(
                    symbol=symbol,
                    alert_type=AlertType.RSI_OVERSOLD,
                    severity=AlertSeverity.WARNING,
                    message=f"{symbol} RSI {rsi_value:.2f} - Oversold condition",
                    metadata=metadata
                )
            elif prev_rsi <= self.rsi_overbought_level and rsi_value > self.rsi_overbought_level:
                return self.alert_manager.alert(
                    symbol=symbol,
                    alert_type=AlertType.RSI_OVERBOUGHT,
                    severity=AlertSeverity.WARNING,
                    message=f"{symbol} RSI {rsi_value:.2f} - Overbought condition",
                    metadata=metadata
                )
        
        return None
    
    def check_all_signals(
        self,
        symbol: str,
        indicator_data: Dict[str, Any],
        prev_indicator_data: Optional[Dict[str, Any]] = None
    ) -> List[Alert]:
        alerts = []
        
        if "crossover" in indicator_data and indicator_data["crossover"]:
            alert = self.check_crossover_signals(
                symbol=symbol,
                crossover_type=indicator_data["crossover"],
                metadata={"indicator": "MACD", "macd_data": indicator_data.get("macd")}
            )
            if alert:
                alerts.append(alert)
        
        if "sma_crossover" in indicator_data and indicator_data["sma_crossover"]:
            alert = self.check_crossover_signals(
                symbol=symbol,
                crossover_type=indicator_data["sma_crossover"],
                metadata={"indicator": "SMA"}
            )
            if alert:
                alerts.append(alert)
        
        if "ema_crossover" in indicator_data and indicator_data["ema_crossover"]:
            alert = self.check_crossover_signals(
                symbol=symbol,
                crossover_type=indicator_data["ema_crossover"],
                metadata={"indicator": "EMA"}
            )
            if alert:
                alerts.append(alert)
        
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
        
        return alerts


import json
