import os
import csv
import json
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from collections import deque
from dataclasses import asdict
import pandas as pd

from market_data import TickData
from alerts import Alert


class StorageEngine(ABC):
    @abstractmethod
    def save_tick(self, tick: TickData) -> bool:
        pass
    
    @abstractmethod
    def save_indicator(self, symbol: str, timestamp: float, indicator_data: Dict) -> bool:
        pass
    
    @abstractmethod
    def save_alert(self, alert: Alert) -> bool:
        pass
    
    @abstractmethod
    def get_ticks(self, symbol: str, start_time: Optional[float] = None, end_time: Optional[float] = None, limit: int = 1000) -> List[TickData]:
        pass
    
    @abstractmethod
    def get_indicators(self, symbol: str, start_time: Optional[float] = None, end_time: Optional[float] = None) -> pd.DataFrame:
        pass
    
    @abstractmethod
    def get_alerts(self, symbol: Optional[str] = None, start_time: Optional[float] = None) -> List[Alert]:
        pass
    
    @abstractmethod
    def flush(self):
        pass
    
    @abstractmethod
    def close(self):
        pass


class CSVStorage(StorageEngine):
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.tick_dir = os.path.join(data_dir, "ticks")
        self.indicator_dir = os.path.join(data_dir, "indicators")
        self.alert_file = os.path.join(data_dir, "alerts.csv")
        self._locks: Dict[str, threading.Lock] = {}
        self._global_lock = threading.Lock()
        
        self._init_directories()
    
    def _init_directories(self):
        os.makedirs(self.tick_dir, exist_ok=True)
        os.makedirs(self.indicator_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.alert_file), exist_ok=True)
        
        if not os.path.exists(self.alert_file):
            with open(self.alert_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "alert_id", "symbol", "alert_type", "severity",
                    "timestamp", "datetime", "message", "metadata"
                ])
    
    def _get_tick_file(self, symbol: str, date_str: str) -> str:
        symbol_dir = os.path.join(self.tick_dir, symbol.upper())
        os.makedirs(symbol_dir, exist_ok=True)
        return os.path.join(symbol_dir, f"ticks_{date_str}.csv")
    
    def _get_indicator_file(self, symbol: str, date_str: str) -> str:
        symbol_dir = os.path.join(self.indicator_dir, symbol.upper())
        os.makedirs(symbol_dir, exist_ok=True)
        return os.path.join(symbol_dir, f"indicators_{date_str}.csv")
    
    def _get_lock(self, filepath: str) -> threading.Lock:
        with self._global_lock:
            if filepath not in self._locks:
                self._locks[filepath] = threading.Lock()
            return self._locks[filepath]
    
    def save_tick(self, tick: TickData) -> bool:
        dt = datetime.fromtimestamp(tick.timestamp)
        date_str = dt.strftime("%Y%m%d")
        filepath = self._get_tick_file(tick.symbol, date_str)
        
        lock = self._get_lock(filepath)
        with lock:
            file_exists = os.path.exists(filepath)
            with open(filepath, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        "symbol", "timestamp", "datetime", "price",
                        "volume", "bid", "ask", "tick_type"
                    ])
                writer.writerow([
                    tick.symbol,
                    tick.timestamp,
                    dt.isoformat(),
                    tick.price,
                    tick.volume,
                    tick.bid,
                    tick.ask,
                    tick.tick_type
                ])
        return True
    
    def save_indicator(self, symbol: str, timestamp: float, indicator_data: Dict) -> bool:
        dt = datetime.fromtimestamp(timestamp)
        date_str = dt.strftime("%Y%m%d")
        filepath = self._get_indicator_file(symbol, date_str)
        
        lock = self._get_lock(filepath)
        with lock:
            flat_data = {
                "symbol": symbol,
                "timestamp": timestamp,
                "datetime": dt.isoformat()
            }
            
            for period, value in indicator_data.get("sma", {}).items():
                if value is not None:
                    flat_data[f"sma_{period}"] = value
            
            for period, value in indicator_data.get("ema", {}).items():
                if value is not None:
                    flat_data[f"ema_{period}"] = value
            
            if indicator_data.get("rsi") is not None:
                flat_data["rsi"] = indicator_data["rsi"]
            
            macd_data = indicator_data.get("macd")
            if macd_data:
                if macd_data.get("macd") is not None:
                    flat_data["macd_line"] = macd_data["macd"]
                if macd_data.get("signal") is not None:
                    flat_data["macd_signal"] = macd_data["signal"]
                if macd_data.get("histogram") is not None:
                    flat_data["macd_histogram"] = macd_data["histogram"]
            
            if indicator_data.get("crossover"):
                flat_data["macd_crossover"] = indicator_data["crossover"]
            if indicator_data.get("sma_crossover"):
                flat_data["sma_crossover"] = indicator_data["sma_crossover"]
            if indicator_data.get("ema_crossover"):
                flat_data["ema_crossover"] = indicator_data["ema_crossover"]
            
            file_exists = os.path.exists(filepath)
            
            with open(filepath, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=flat_data.keys())
                if not file_exists:
                    writer.writeheader()
                writer.writerow(flat_data)
        
        return True
    
    def save_alert(self, alert: Alert) -> bool:
        lock = self._get_lock(self.alert_file)
        with lock:
            with open(self.alert_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    alert.alert_id,
                    alert.symbol,
                    alert.alert_type.value,
                    alert.severity.value,
                    alert.timestamp,
                    datetime.fromtimestamp(alert.timestamp).isoformat(),
                    alert.message,
                    json.dumps(alert.metadata, ensure_ascii=False)
                ])
        return True
    
    def get_ticks(self, symbol: str, start_time: Optional[float] = None, end_time: Optional[float] = None, limit: int = 1000) -> List[TickData]:
        symbol_dir = os.path.join(self.tick_dir, symbol.upper())
        if not os.path.exists(symbol_dir):
            return []
        
        ticks = []
        
        for filename in sorted(os.listdir(symbol_dir)):
            if not filename.startswith("ticks_") or not filename.endswith(".csv"):
                continue
            
            filepath = os.path.join(symbol_dir, filename)
            try:
                df = pd.read_csv(filepath)
                
                if start_time is not None:
                    df = df[df["timestamp"] >= start_time]
                if end_time is not None:
                    df = df[df["timestamp"] <= end_time]
                
                for _, row in df.iterrows():
                    ticks.append(TickData(
                        symbol=row["symbol"],
                        timestamp=row["timestamp"],
                        price=row["price"],
                        volume=row["volume"],
                        bid=row["bid"],
                        ask=row["ask"],
                        tick_type=row["tick_type"]
                    ))
                    
                    if len(ticks) >= limit:
                        return ticks
                        
            except Exception as e:
                print(f"Error reading tick file {filepath}: {e}")
        
        return ticks
    
    def get_indicators(self, symbol: str, start_time: Optional[float] = None, end_time: Optional[float] = None) -> pd.DataFrame:
        symbol_dir = os.path.join(self.indicator_dir, symbol.upper())
        if not os.path.exists(symbol_dir):
            return pd.DataFrame()
        
        all_dfs = []
        
        for filename in sorted(os.listdir(symbol_dir)):
            if not filename.startswith("indicators_") or not filename.endswith(".csv"):
                continue
            
            filepath = os.path.join(symbol_dir, filename)
            try:
                df = pd.read_csv(filepath)
                all_dfs.append(df)
            except Exception as e:
                print(f"Error reading indicator file {filepath}: {e}")
        
        if not all_dfs:
            return pd.DataFrame()
        
        result = pd.concat(all_dfs, ignore_index=True)
        result = result.sort_values("timestamp")
        
        if start_time is not None:
            result = result[result["timestamp"] >= start_time]
        if end_time is not None:
            result = result[result["timestamp"] <= end_time]
        
        return result
    
    def get_alerts(self, symbol: Optional[str] = None, start_time: Optional[float] = None) -> List[Alert]:
        if not os.path.exists(self.alert_file):
            return []
        
        try:
            df = pd.read_csv(self.alert_file)
            
            if symbol is not None:
                df = df[df["symbol"] == symbol.upper()]
            if start_time is not None:
                df = df[df["timestamp"] >= start_time]
            
            alerts = []
            for _, row in df.iterrows():
                try:
                    metadata = json.loads(row["metadata"]) if pd.notna(row["metadata"]) else {}
                except:
                    metadata = {}
                
                from alerts import AlertType, AlertSeverity
                alerts.append(Alert(
                    alert_id=row["alert_id"],
                    symbol=row["symbol"],
                    alert_type=AlertType(row["alert_type"]),
                    severity=AlertSeverity(row["severity"]),
                    timestamp=row["timestamp"],
                    message=row["message"],
                    metadata=metadata
                ))
            
            return alerts
        except Exception as e:
            print(f"Error reading alerts: {e}")
            return []
    
    def flush(self):
        pass
    
    def close(self):
        pass


class SQLiteStorage(StorageEngine):
    def __init__(self, db_path: str = "./data/market_data.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._conn: Optional[sqlite3.Connection] = None
        
        self._init_database()
    
    def _init_database(self):
        with self._lock:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            cursor = self._conn.cursor()
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ticks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    price REAL NOT NULL,
                    volume REAL,
                    bid REAL,
                    ask REAL,
                    tick_type TEXT,
                    UNIQUE(symbol, timestamp)
                )
            """)
            
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_ticks_symbol ON ticks(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_ticks_timestamp ON ticks(timestamp)")
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS indicators (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE(symbol, timestamp)
                )
            """)
            
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_indicators_symbol ON indicators(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_indicators_timestamp ON indicators(timestamp)")
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    timestamp REAL NOT NULL,
                    message TEXT,
                    metadata TEXT
                )
            """)
            
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_symbol ON alerts(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp)")
            
            self._conn.commit()
    
    def save_tick(self, tick: TickData) -> bool:
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO ticks 
                    (symbol, timestamp, price, volume, bid, ask, tick_type)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    tick.symbol.upper(),
                    tick.timestamp,
                    tick.price,
                    tick.volume,
                    tick.bid,
                    tick.ask,
                    tick.tick_type
                ))
                self._conn.commit()
                return True
            except Exception as e:
                print(f"Error saving tick: {e}")
                return False
    
    def save_indicator(self, symbol: str, timestamp: float, indicator_data: Dict) -> bool:
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO indicators 
                    (symbol, timestamp, data)
                    VALUES (?, ?, ?)
                """, (
                    symbol.upper(),
                    timestamp,
                    json.dumps(indicator_data, ensure_ascii=False)
                ))
                self._conn.commit()
                return True
            except Exception as e:
                print(f"Error saving indicator: {e}")
                return False
    
    def save_alert(self, alert: Alert) -> bool:
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO alerts 
                    (alert_id, symbol, alert_type, severity, timestamp, message, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    alert.alert_id,
                    alert.symbol.upper(),
                    alert.alert_type.value,
                    alert.severity.value,
                    alert.timestamp,
                    alert.message,
                    json.dumps(alert.metadata, ensure_ascii=False)
                ))
                self._conn.commit()
                return True
            except Exception as e:
                print(f"Error saving alert: {e}")
                return False
    
    def get_ticks(self, symbol: str, start_time: Optional[float] = None, end_time: Optional[float] = None, limit: int = 1000) -> List[TickData]:
        with self._lock:
            try:
                cursor = self._conn.cursor()
                query = "SELECT symbol, timestamp, price, volume, bid, ask, tick_type FROM ticks WHERE symbol = ?"
                params = [symbol.upper()]
                
                if start_time is not None:
                    query += " AND timestamp >= ?"
                    params.append(start_time)
                if end_time is not None:
                    query += " AND timestamp <= ?"
                    params.append(end_time)
                
                query += " ORDER BY timestamp ASC LIMIT ?"
                params.append(limit)
                
                cursor.execute(query, params)
                rows = cursor.fetchall()
                
                ticks = []
                for row in rows:
                    ticks.append(TickData(
                        symbol=row[0],
                        timestamp=row[1],
                        price=row[2],
                        volume=row[3],
                        bid=row[4],
                        ask=row[5],
                        tick_type=row[6]
                    ))
                
                return ticks
            except Exception as e:
                print(f"Error getting ticks: {e}")
                return []
    
    def get_indicators(self, symbol: str, start_time: Optional[float] = None, end_time: Optional[float] = None) -> pd.DataFrame:
        with self._lock:
            try:
                cursor = self._conn.cursor()
                query = "SELECT timestamp, data FROM indicators WHERE symbol = ?"
                params = [symbol.upper()]
                
                if start_time is not None:
                    query += " AND timestamp >= ?"
                    params.append(start_time)
                if end_time is not None:
                    query += " AND timestamp <= ?"
                    params.append(end_time)
                
                query += " ORDER BY timestamp ASC"
                
                cursor.execute(query, params)
                rows = cursor.fetchall()
                
                all_data = []
                for row in rows:
                    timestamp = row[0]
                    data = json.loads(row[1])
                    
                    flat_data = {"timestamp": timestamp, "datetime": datetime.fromtimestamp(timestamp).isoformat()}
                    
                    for period, value in data.get("sma", {}).items():
                        if value is not None:
                            flat_data[f"sma_{period}"] = value
                    
                    for period, value in data.get("ema", {}).items():
                        if value is not None:
                            flat_data[f"ema_{period}"] = value
                    
                    if data.get("rsi") is not None:
                        flat_data["rsi"] = data["rsi"]
                    
                    macd_data = data.get("macd")
                    if macd_data:
                        if macd_data.get("macd") is not None:
                            flat_data["macd_line"] = macd_data["macd"]
                        if macd_data.get("signal") is not None:
                            flat_data["macd_signal"] = macd_data["signal"]
                        if macd_data.get("histogram") is not None:
                            flat_data["macd_histogram"] = macd_data["histogram"]
                    
                    all_data.append(flat_data)
                
                return pd.DataFrame(all_data)
            except Exception as e:
                print(f"Error getting indicators: {e}")
                return pd.DataFrame()
    
    def get_alerts(self, symbol: Optional[str] = None, start_time: Optional[float] = None) -> List[Alert]:
        from alerts import Alert, AlertType, AlertSeverity
        
        with self._lock:
            try:
                cursor = self._conn.cursor()
                query = "SELECT alert_id, symbol, alert_type, severity, timestamp, message, metadata FROM alerts WHERE 1=1"
                params = []
                
                if symbol is not None:
                    query += " AND symbol = ?"
                    params.append(symbol.upper())
                if start_time is not None:
                    query += " AND timestamp >= ?"
                    params.append(start_time)
                
                query += " ORDER BY timestamp ASC"
                
                cursor.execute(query, params)
                rows = cursor.fetchall()
                
                alerts = []
                for row in rows:
                    try:
                        metadata = json.loads(row[6]) if row[6] else {}
                    except:
                        metadata = {}
                    
                    alerts.append(Alert(
                        alert_id=row[0],
                        symbol=row[1],
                        alert_type=AlertType(row[2]),
                        severity=AlertSeverity(row[3]),
                        timestamp=row[4],
                        message=row[5] or "",
                        metadata=metadata
                    ))
                
                return alerts
            except Exception as e:
                print(f"Error getting alerts: {e}")
                return []
    
    def flush(self):
        with self._lock:
            if self._conn:
                self._conn.commit()
    
    def close(self):
        with self._lock:
            if self._conn:
                self._conn.commit()
                self._conn.close()
                self._conn = None


class BufferedStorage:
    def __init__(self, storage: StorageEngine, buffer_size: int = 1000, flush_interval: float = 1.0):
        self.storage = storage
        self.buffer_size = buffer_size
        self.flush_interval = flush_interval
        
        self._tick_buffer: deque = deque()
        self._indicator_buffer: deque = deque()
        self._alert_buffer: deque = deque()
        
        self._lock = threading.Lock()
        self._last_flush = time.time()
        self._running = True
        self._flush_thread: Optional[threading.Thread] = None
        
        self._start_flush_thread()
    
    def _start_flush_thread(self):
        def flush_loop():
            while self._running:
                try:
                    time.sleep(self.flush_interval)
                    self.flush()
                except Exception as e:
                    print(f"Flush thread error: {e}")
        
        self._flush_thread = threading.Thread(target=flush_loop, daemon=True)
        self._flush_thread.start()
    
    def save_tick(self, tick: TickData) -> bool:
        with self._lock:
            self._tick_buffer.append(tick)
            
            if len(self._tick_buffer) >= self.buffer_size:
                self._flush_ticks()
        
        return True
    
    def save_indicator(self, symbol: str, timestamp: float, indicator_data: Dict) -> bool:
        with self._lock:
            self._indicator_buffer.append((symbol, timestamp, indicator_data))
            
            if len(self._indicator_buffer) >= self.buffer_size:
                self._flush_indicators()
        
        return True
    
    def save_alert(self, alert: Alert) -> bool:
        with self._lock:
            self._alert_buffer.append(alert)
            self.storage.save_alert(alert)
        
        return True
    
    def _flush_ticks(self):
        while self._tick_buffer:
            tick = self._tick_buffer.popleft()
            self.storage.save_tick(tick)
    
    def _flush_indicators(self):
        while self._indicator_buffer:
            symbol, timestamp, data = self._indicator_buffer.popleft()
            self.storage.save_indicator(symbol, timestamp, data)
    
    def _flush_alerts(self):
        while self._alert_buffer:
            alert = self._alert_buffer.popleft()
            self.storage.save_alert(alert)
    
    def flush(self):
        with self._lock:
            try:
                self._flush_ticks()
                self._flush_indicators()
                self._flush_alerts()
                self.storage.flush()
                self._last_flush = time.time()
            except Exception as e:
                print(f"Flush error: {e}")
    
    def close(self):
        self._running = False
        if self._flush_thread:
            self._flush_thread.join(timeout=5.0)
        self.flush()
        self.storage.close()
    
    def get_ticks(self, *args, **kwargs):
        return self.storage.get_ticks(*args, **kwargs)
    
    def get_indicators(self, *args, **kwargs):
        return self.storage.get_indicators(*args, **kwargs)
    
    def get_alerts(self, *args, **kwargs):
        return self.storage.get_alerts(*args, **kwargs)
