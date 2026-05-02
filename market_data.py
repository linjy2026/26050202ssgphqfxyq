import asyncio
import json
import random
import time
import websockets
from datetime import datetime, timezone
from typing import Dict, List, Optional, Callable, Any, Iterator
from dataclasses import dataclass, asdict
import threading
from collections import deque
import signal


UTC = timezone.utc


def get_utc_now() -> float:
    return datetime.now(UTC).timestamp()


def utc_from_timestamp(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=UTC)


@dataclass
class TickData:
    symbol: str
    timestamp: float
    price: float
    volume: float
    bid: float
    ask: float
    tick_type: str = "trade"

    def to_dict(self) -> Dict:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: Dict) -> "TickData":
        return cls(**data)

    def get_datetime_utc(self) -> datetime:
        return utc_from_timestamp(self.timestamp)


class OrderEnforcer:
    def __init__(self, max_latency_ms: int = 1000):
        self._max_latency_ms = max_latency_ms
        self._last_timestamp = {}
        self._lock = threading.Lock()

    def check_order(self, symbol: str, timestamp: float) -> bool:
        with self._lock:
            last_ts = self._last_timestamp.get(symbol, 0)
            if timestamp < last_ts:
                latency_ms = (last_ts - timestamp) * 1000
                if latency_ms > self._max_latency_ms:
                    print(f"[WARN] Out-of-order tick rejected: {symbol}, "
                          f"current={timestamp}, last={last_ts}, "
                          f"latency={latency_ms:.1f}ms")
                    return False
            self._last_timestamp[symbol] = timestamp
        return True


class RateLimiter:
    def __init__(self, max_messages: int = 1000, window_seconds: int = 1):
        self._max_messages = max_messages
        self._window_seconds = window_seconds
        self._timestamps = deque(maxlen=max_messages)
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            now = get_utc_now()
            while self._timestamps and self._timestamps[0] < now - self._window_seconds:
                self._timestamps.popleft()
            if len(self._timestamps) < self._max_messages:
                self._timestamps.append(now)
                return True
            return False

    def get_current_rate(self) -> float:
        with self._lock:
            if not self._timestamps:
                return 0.0
            now = get_utc_now()
            valid = [t for t in self._timestamps if t >= now - self._window_seconds]
            return len(valid) / self._window_seconds


class StockSimulator:
    def __init__(self, symbol: str, base_price: float = 100.0, volatility: float = 0.02, trend: float = 0.0):
        self.symbol = symbol
        self.base_price = base_price
        self.current_price = base_price
        self.volatility = volatility
        self.trend = trend
        self.tick_count = 0
        self.last_update = get_utc_now()
        self._lock = threading.Lock()

    def generate_tick(self) -> TickData:
        with self._lock:
            now = get_utc_now()
            time_delta = max(now - self.last_update, 0.001)

            drift = self.trend * time_delta
            random_change = random.gauss(0, self.volatility * time_delta)
            price_change = drift + random_change

            self.current_price = self.current_price * (1 + price_change)
            self.current_price = max(0.01, self.current_price)

            spread = self.current_price * 0.001
            bid = self.current_price - spread / 2
            ask = self.current_price + spread / 2

            volume = random.randint(100, 10000)

            tick = TickData(
                symbol=self.symbol,
                timestamp=now,
                price=self.current_price,
                volume=volume,
                bid=bid,
                ask=ask,
                tick_type="trade" if random.random() > 0.3 else "quote"
            )

            self.last_update = now
            self.tick_count += 1

            return tick

    def generate_historical_data(self, days: int = 30, interval: float = 60.0) -> List[TickData]:
        ticks = []
        end_time = get_utc_now()
        start_time = end_time - (days * 24 * 60 * 60)
        num_ticks = int(days * 24 * 60 * 60 / interval)

        temp_price = self.base_price
        for i in range(num_ticks):
            timestamp = start_time + (i * interval)

            random_change = random.gauss(0, self.volatility)
            price_change = self.trend * interval + random_change * 0.001

            temp_price = temp_price * (1 + price_change)
            temp_price = max(0.01, min(temp_price, self.base_price * 100))

            spread = temp_price * 0.001
            bid = temp_price - spread / 2
            ask = temp_price + spread / 2

            volume = random.randint(100, 10000)

            tick = TickData(
                symbol=self.symbol,
                timestamp=timestamp,
                price=temp_price,
                volume=volume,
                bid=bid,
                ask=ask,
                tick_type="trade"
            )

            ticks.append(tick)

        self.current_price = temp_price
        return ticks

    def generate_historical_data_gen(self, days: int = 30, interval: float = 60.0) -> Iterator[TickData]:
        end_time = get_utc_now()
        start_time = end_time - (days * 24 * 60 * 60)
        num_ticks = int(days * 24 * 60 * 60 / interval)

        temp_price = self.base_price
        for i in range(num_ticks):
            timestamp = start_time + (i * interval)

            random_change = random.gauss(0, self.volatility)
            price_change = self.trend * interval + random_change * 0.001

            temp_price = temp_price * (1 + price_change)
            temp_price = max(0.01, min(temp_price, self.base_price * 100))

            spread = temp_price * 0.001
            bid = temp_price - spread / 2
            ask = temp_price + spread / 2

            volume = random.randint(100, 10000)

            tick = TickData(
                symbol=self.symbol,
                timestamp=timestamp,
                price=temp_price,
                volume=volume,
                bid=bid,
                ask=ask,
                tick_type="trade"
            )

            self.current_price = temp_price
            yield tick


class MarketDataFeed:
    def __init__(
        self,
        symbols: List[str],
        update_interval: float = 1.0,
        max_queue_size: int = 10000,
        enable_backpressure: bool = True,
        max_tps: int = 1000
    ):
        self.symbols = list(symbols)
        self.update_interval = update_interval
        self.max_queue_size = max_queue_size
        self.enable_backpressure = enable_backpressure
        self.max_tps = max_tps

        self._simulators: Dict[str, StockSimulator] = {}
        self._callbacks: List[Callable[[TickData], None]] = []
        self._tick_queue: deque = deque()
        self._queue_semaphore = asyncio.Semaphore(max_queue_size)

        self.running = False
        self._task: Optional[asyncio.Task] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.RLock()
        self._order_enforcer = OrderEnforcer()
        self._rate_limiter = RateLimiter(max_messages=max_tps, window_seconds=1)

        for symbol in self.symbols:
            base_price = random.uniform(10.0, 500.0)
            volatility = random.uniform(0.01, 0.05)
            trend = random.uniform(-0.001, 0.001)
            self._simulators[symbol] = StockSimulator(
                symbol=symbol,
                base_price=base_price,
                volatility=volatility,
                trend=trend
            )

    def add_callback(self, callback: Callable[[TickData], None]):
        with self._lock:
            self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[TickData], None]):
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    @property
    def callbacks(self) -> List[Callable[[TickData], None]]:
        with self._lock:
            return list(self._callbacks)

    @property
    def queue_size(self) -> int:
        return len(self._tick_queue)

    async def _async_run(self):
        self.running = True
        target_next_time = get_utc_now()

        while self.running:
            start_time = get_utc_now()

            if self.enable_backpressure and not self._rate_limiter.try_acquire():
                await asyncio.sleep(0.001)
                continue

            symbols_snapshot = list(self.symbols)

            for symbol in symbols_snapshot:
                if not self.running:
                    break

                try:
                    tick = self._simulators[symbol].generate_tick()

                    if not self._order_enforcer.check_order(symbol, tick.timestamp):
                        continue

                    if self.enable_backpressure:
                        await self._queue_semaphore.acquire()

                    self._tick_queue.append(tick)

                    callbacks_snapshot = self.callbacks
                    for callback in callbacks_snapshot:
                        try:
                            callback(tick)
                        except Exception as e:
                            print(f"Callback error: {e}")

                except Exception as e:
                    print(f"Error generating tick for {symbol}: {e}")

            if self._tick_queue:
                while self._tick_queue:
                    tick = self._tick_queue.popleft()
                    if self.enable_backpressure:
                        self._queue_semaphore.release()

            target_next_time += self.update_interval
            elapsed = get_utc_now() - start_time
            sleep_time = max(0.0, target_next_time - get_utc_now())
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

    def _thread_run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._async_run())
        except Exception as e:
            print(f"Error in market data feed: {e}")
        finally:
            self._loop.close()

    def start(self, use_thread: bool = True):
        if use_thread:
            self._thread = threading.Thread(target=self._thread_run, daemon=True)
            self._thread.start()
        else:
            return self._async_run()

    def stop(self):
        self.running = False
        if self._task:
            self._task.cancel()
        if self._thread:
            self._thread.join(timeout=5.0)

    def get_current_price(self, symbol: str) -> Optional[float]:
        with self._lock:
            if symbol in self._simulators:
                return self._simulators[symbol].current_price
        return None

    def get_historical_data(self, symbol: str, days: int = 30, interval: float = 60.0) -> List[TickData]:
        with self._lock:
            if symbol in self._simulators:
                return self._simulators[symbol].generate_historical_data(days, interval)
        return []

    def get_historical_data_gen(self, symbol: str, days: int = 30, interval: float = 60.0) -> Iterator[TickData]:
        with self._lock:
            if symbol in self._simulators:
                return self._simulators[symbol].generate_historical_data_gen(days, interval)
        return iter([])


class GracefulShutdown:
    def __init__(self):
        self._shutdown_event = threading.Event()
        self._registered_handlers: List[Callable[[], None]] = []
        self._lock = threading.Lock()
        self._register_signals()

    def _register_signals(self):
        try:
            signal.signal(signal.SIGINT, self._handle_signal)
            signal.signal(signal.SIGTERM, self._handle_signal)
        except Exception:
            pass

    def _handle_signal(self, signum, frame):
        print(f"\nReceived signal {signum}, initiating graceful shutdown...")
        self.initiate_shutdown()

    def register_shutdown_handler(self, handler: Callable[[], None]):
        with self._lock:
            self._registered_handlers.append(handler)

    def initiate_shutdown(self):
        self._shutdown_event.set()
        with self._lock:
            for handler in self._registered_handlers:
                try:
                    handler()
                except Exception as e:
                    print(f"Error in shutdown handler: {e}")

    def wait_for_shutdown(self, timeout: Optional[float] = None):
        return self._shutdown_event.wait(timeout)

    @property
    def is_shutting_down(self) -> bool:
        return self._shutdown_event.is_set()


class WebSocketMarketServer:
    def __init__(self, feed: MarketDataFeed, host: str = "localhost", port: int = 8765):
        self.feed = feed
        self.host = host
        self.port = port
        self.clients = set()
        self.running = False
        self._server = None
        self._lock = threading.Lock()
        self._shutdown = GracefulShutdown()
        self._shutdown.register_shutdown_handler(self.stop)

    async def _handle_client(self, websocket):
        with self._lock:
            self.clients.add(websocket)
        print(f"New client connected. Total clients: {len(self.clients)}")
        try:
            async for message in websocket:
                try:
                    data = json.loads(message)
                    if data.get("action") == "subscribe":
                        symbols = data.get("symbols", [])
                        print(f"Client subscribed to: {symbols}")
                    elif data.get("action") == "unsubscribe":
                        symbols = data.get("symbols", [])
                        print(f"Client unsubscribed from: {symbols}")
                except json.JSONDecodeError:
                    pass
        finally:
            with self._lock:
                self.clients.discard(websocket)
            print(f"Client disconnected. Total clients: {len(self.clients)}")

    def _on_tick(self, tick: TickData):
        with self._lock:
            if not self.clients:
                return
            clients_snapshot = list(self.clients)

        message = json.dumps(tick.to_dict())
        for ws in clients_snapshot:
            try:
                if not ws.closed:
                    asyncio.create_task(ws.send(message))
            except Exception as e:
                print(f"Error sending to client: {e}")

    async def start(self):
        self.feed.add_callback(self._on_tick)
        self._server = await websockets.serve(self._handle_client, self.host, self.port)
        print(f"WebSocket server started on ws://{self.host}:{self.port}")

        await self.feed.start(use_thread=False)

    async def stop(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        self.feed.stop()


class WebSocketMarketClient:
    def __init__(
        self,
        uri: str = "ws://localhost:8765",
        max_reconnect_attempts: int = 10,
        reconnect_delay: float = 1.0,
        max_reconnect_delay: float = 60.0,
        max_queue_size: int = 10000
    ):
        self.uri = uri
        self.callbacks: List[Callable[[TickData], None]] = []
        self.running = False
        self._ws = None
        self._task: Optional[asyncio.Task] = None
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = max_reconnect_attempts
        self._reconnect_delay = reconnect_delay
        self._max_reconnect_delay = max_reconnect_delay
        self._current_delay = reconnect_delay
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._order_enforcer = OrderEnforcer()
        self._queue = deque(maxlen=max_queue_size)

    def add_callback(self, callback: Callable[[TickData], None]):
        with self._lock:
            self.callbacks.append(callback)

    def remove_callback(self, callback: Callable[[TickData], None]):
        with self._lock:
            if callback in self.callbacks:
                self.callbacks.remove(callback)

    @property
    def callbacks_snapshot(self) -> List[Callable[[TickData], None]]:
        with self._lock:
            return list(self.callbacks)

    async def connect(self):
        self._ws = await websockets.connect(self.uri)
        self.running = True
        self._reconnect_attempts = 0
        self._current_delay = self._reconnect_delay
        print(f"Connected to WebSocket server at {self.uri}")

    async def _attempt_reconnect(self) -> bool:
        if self._reconnect_attempts >= self._max_reconnect_attempts:
            print(f"Max reconnection attempts ({self._max_reconnect_attempts}) reached. Giving up.")
            return False

        self._reconnect_attempts += 1
        delay = min(self._current_delay * (2 ** (self._reconnect_attempts - 1)), self._max_reconnect_delay)
        print(f"Attempting to reconnect in {delay:.1f} seconds... (attempt {self._reconnect_attempts}/{self._max_reconnect_attempts})")

        await asyncio.sleep(delay)

        try:
            self._ws = await websockets.connect(self.uri)
            print(f"Successfully reconnected to {self.uri}")
            return True
        except Exception as e:
            print(f"Reconnection failed: {e}")
            return False

    async def subscribe(self, symbols: List[str]):
        if self._ws:
            message = json.dumps({
                "action": "subscribe",
                "symbols": symbols
            })
            await self._ws.send(message)

    async def start_listening(self):
        while self.running:
            try:
                if self._ws is None or self._ws.closed:
                    if not await self._attempt_reconnect():
                        break
                        continue

                message = await asyncio.wait_for(self._ws.recv(), timeout=30.0)
                data = json.loads(message)
                tick = TickData.from_dict(data)

                if not self._order_enforcer.check_order(tick.symbol, tick.timestamp):
                    continue

                self._queue.append(tick)

                callbacks = self.callbacks_snapshot
                for callback in callbacks:
                    try:
                        callback(tick)
                    except Exception as e:
                        print(f"Callback error: {e}")

            except asyncio.TimeoutError:
                continue
            except websockets.ConnectionClosed as e:
                print(f"WebSocket connection closed: {e}")
                self._ws = None
                if self.running:
                    if not await self._attempt_reconnect():
                        break
            except Exception as e:
                print(f"Error receiving message: {e}")
                await asyncio.sleep(1.0)

    async def disconnect(self):
        self.running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._ws:
            await self._ws.close()
