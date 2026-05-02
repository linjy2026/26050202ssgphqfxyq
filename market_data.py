import asyncio
import json
import random
import time
import websockets
from datetime import datetime
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, asdict
import threading
from collections import deque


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
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> "TickData":
        return cls(**data)


class StockSimulator:
    def __init__(self, symbol: str, base_price: float = 100.0, volatility: float = 0.02, trend: float = 0.0):
        self.symbol = symbol
        self.base_price = base_price
        self.current_price = base_price
        self.volatility = volatility
        self.trend = trend
        self.tick_count = 0
        self.last_update = time.time()
        
    def generate_tick(self) -> TickData:
        now = time.time()
        time_delta = now - self.last_update
        
        drift = self.trend * time_delta
        random_change = random.gauss(0, self.volatility * time_delta)
        price_change = drift + random_change
        
        self.current_price = self.current_price * (1 + price_change)
        self.current_price = max(1.0, self.current_price)
        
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
        start_time = time.time() - (days * 24 * 60 * 60)
        num_ticks = int(days * 24 * 60 * 60 / interval)
        
        temp_price = self.base_price
        for i in range(num_ticks):
            timestamp = start_time + (i * interval)
            
            random_change = random.gauss(0, self.volatility)
            price_change = self.trend * interval + random_change
            
            temp_price = temp_price * (1 + price_change)
            temp_price = max(1.0, temp_price)
            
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


class MarketDataFeed:
    def __init__(self, symbols: List[str], update_interval: float = 1.0):
        self.symbols = symbols
        self.update_interval = update_interval
        self.simulators: Dict[str, StockSimulator] = {}
        self.callbacks: List[Callable[[TickData], None]] = []
        self.running = False
        self._task: Optional[asyncio.Task] = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        
        for symbol in symbols:
            base_price = random.uniform(10.0, 500.0)
            volatility = random.uniform(0.01, 0.05)
            trend = random.uniform(-0.001, 0.001)
            self.simulators[symbol] = StockSimulator(
                symbol=symbol,
                base_price=base_price,
                volatility=volatility,
                trend=trend
            )
    
    def add_callback(self, callback: Callable[[TickData], None]):
        self.callbacks.append(callback)
    
    def remove_callback(self, callback: Callable[[TickData], None]):
        if callback in self.callbacks:
            self.callbacks.remove(callback)
    
    async def _async_run(self):
        self.running = True
        while self.running:
            start_time = time.time()
            
            for symbol in self.symbols:
                if not self.running:
                    break
                
                try:
                    tick = self.simulators[symbol].generate_tick()
                    
                    for callback in self.callbacks:
                        try:
                            callback(tick)
                        except Exception as e:
                            print(f"Callback error: {e}")
                            
                except Exception as e:
                    print(f"Error generating tick for {symbol}: {e}")
            
            elapsed = time.time() - start_time
            if elapsed < self.update_interval:
                await asyncio.sleep(self.update_interval - elapsed)
    
    def _thread_run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._async_run())
    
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
        if symbol in self.simulators:
            return self.simulators[symbol].current_price
        return None
    
    def get_historical_data(self, symbol: str, days: int = 30, interval: float = 60.0) -> List[TickData]:
        if symbol in self.simulators:
            return self.simulators[symbol].generate_historical_data(days, interval)
        return []


class WebSocketMarketServer:
    def __init__(self, feed: MarketDataFeed, host: str = "localhost", port: int = 8765):
        self.feed = feed
        self.host = host
        self.port = port
        self.clients = set()
        self.running = False
        self._server = None
    
    async def _handle_client(self, websocket):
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
            self.clients.remove(websocket)
            print(f"Client disconnected. Total clients: {len(self.clients)}")
    
    def _on_tick(self, tick: TickData):
        if not self.clients:
            return
        
        message = json.dumps(tick.to_dict())
        for ws in list(self.clients):
            asyncio.create_task(ws.send(message))
    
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
    def __init__(self, uri: str = "ws://localhost:8765"):
        self.uri = uri
        self.callbacks: List[Callable[[TickData], None]] = []
        self.running = False
        self._ws = None
        self._task: Optional[asyncio.Task] = None
    
    def add_callback(self, callback: Callable[[TickData], None]):
        self.callbacks.append(callback)
    
    async def connect(self):
        self._ws = await websockets.connect(self.uri)
        self.running = True
        print(f"Connected to WebSocket server at {self.uri}")
    
    async def subscribe(self, symbols: List[str]):
        if self._ws:
            message = json.dumps({
                "action": "subscribe",
                "symbols": symbols
            })
            await self._ws.send(message)
    
    async def start_listening(self):
        while self.running and self._ws:
            try:
                message = await self._ws.recv()
                data = json.loads(message)
                tick = TickData.from_dict(data)
                
                for callback in self.callbacks:
                    try:
                        callback(tick)
                    except Exception as e:
                        print(f"Callback error: {e}")
                        
            except websockets.ConnectionClosed:
                print("WebSocket connection closed")
                self.running = False
                break
            except Exception as e:
                print(f"Error receiving message: {e}")
                await asyncio.sleep(1.0)
    
    async def disconnect(self):
        self.running = False
        if self._task:
            self._task.cancel()
        if self._ws:
            await self._ws.close()
