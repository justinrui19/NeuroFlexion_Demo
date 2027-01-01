"""
The running system: headset → decoder → glove, with the console in the browser.

One asyncio loop moves samples from the source through the decoder and sends
every result to the console over a WebSocket. The glove has its own thread.
Only a decision made by the decoder can close the hand.
"""

from __future__ import annotations

import asyncio
import functools
import http.server
import json
import math
import signal
import socket
import threading
import time
import webbrowser
from pathlib import Path

from websockets.asyncio.server import broadcast, serve

from . import CHANNELS, FS, HOP, ROOT
from .decoder import Decoder
from .scoring import Score
from .session import Session
from .sources import SignalLost

WEB = Path(__file__).resolve().parent / "web"
LOGS = ROOT / "logs"
FRAME = 8                    # samples per block: 32 display updates a second


def log(text: str):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def _finite(x):
    """JSON has no NaN. Replace it, or the browser refuses the whole message."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


class Console:
    def __init__(self, source, classifier, glove_factory, mode: str = "run", tau: float = 0.65, votes: int = 2,
                 trials: int = 64, blocks: int = 1, seed: int | None = None):
        self.source, self.mode = source, mode
        self.decoder = Decoder(classifier, tau, votes)
        self.glove = glove_factory(self._glove_changed)
        self.clients: set = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.score = Score()                          # replayed recordings carry their own instructions
        self.session = Session(mode, self.decoder, self.emit, self.glove, trials, blocks, seed) if mode != "run" else None
        self.drives_glove = mode in ("run", "test")
        LOGS.mkdir(exist_ok=True)
        self._log = open(LOGS / time.strftime("%Y-%m-%d_%H%M%S.jsonl"), "w")

    # ------------------------------------------------------------- messages --
    def emit(self, msg: dict):
        text = json.dumps(_finite(msg), separators=(",", ":"))
        if msg["type"] not in ("samples", "status"):
            self._log.write(text + "\n")
        broadcast(self.clients, text)

    def status(self) -> dict:
        g = self.glove
        return {"type": "status", "source": self.source.name, "connected": self.source.connected, "fs": FS,
                "title": getattr(self.source, "title", None), "channels": CHANNELS, "mode": self.mode,
                "model": {"name": self.decoder.clf.name, "tau": self.decoder.rule.tau, "votes": self.decoder.rule.votes},
                "glove": {"state": g.state, "port": g.port, "valves": g.valves, "rtt_ms": g.rtt_ms},
                "contact": self.source.contact(), "level_uv": self.decoder.gate.level}

    def _glove_changed(self, text: str, rtt: float | None):
        """Called from the glove's thread."""
        if text not in ("ACK:HEARTBEAT", "hand"):
            log(f"glove  {text}" + (f"  {rtt:.0f} ms" if rtt else ""))
        if self.loop and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.emit, {
                "type": "glove", "text": text, "rtt_ms": rtt, "state": self.glove.state, "valves": self.glove.valves,
                "sample": self.decoder.sample})

    def on_message(self, raw: str):
        kind = json.loads(raw).get("type")
        if kind == "release":                         # Esc: open the hand, stop a guided session
            self.glove.open_hand()
            self.decoder.rule.reset()
            self.emit({"type": "event", "kind": "command", "cmd": "0", "sample": self.decoder.sample})
            if self.session:
                self.session.abort()
        elif kind == "start" and self.session:        # Space
            self.session.begin()
            log(f"{self.mode} started")

    # ----------------------------------------------------------- signal path --
    def process(self, block):
        """One block of samples through the whole system."""
        for msg in self.decoder.push(block):
            if msg["type"] == "hop":
                self._hop(msg)
            self.emit(msg)
        for sample, label in self.source.cues():
            if label == "flex":
                self.decoder.mark_active()
            self.score.cue(label, sample, 4.1)
            self.emit({"type": "event", "kind": "cue", "label": label, "sample": sample})
        if self.session:
            self.session.advance(block)

    def _hop(self, msg: dict):
        scored = self.session.hop(msg, HOP) if self.session else self.score.hop(msg, HOP) if self.score.trials else None
        change = msg.get("transition")
        if change is None:
            return
        if self.drives_glove:
            self.glove.close_hand() if change == "flex" else self.glove.open_hand()
            self.emit({"type": "event", "kind": "command", "cmd": "F" if change == "flex" else "0", "sample": msg["sample"]})
        if change == "flex":
            self.emit({"type": "event", "kind": "decision", "sample": msg["sample"], "score": scored})
        log(f"decoder {change}" + (f"  {msg['p_flex']:.2f}" if msg["p_flex"] is not None else f"  {msg.get('reason', '')}")
            + (f"  ({scored['kind']})" if scored else ""))

    def signal_lost(self, why: str):
        log(f"signal lost: {why}")
        self.glove.open_hand()
        self.decoder.restart()
        if self.session:
            self.session.signal_lost()
        self.emit({"type": "event", "kind": "signal_lost", "why": why, "sample": self.decoder.sample})
        self.emit(self.status())

    async def stream(self):
        next_status = 0.0
        waiting = False
        while not self.source.live and not self.clients:      # a replay starts when someone is watching
            await asyncio.sleep(0.05)
        while True:
            if not self.source.connected:
                if not waiting:
                    log("waiting for the headset: start the LSL outlet in EmotivPRO")
                    self.emit(self.status())
                    waiting = True
                if await asyncio.to_thread(self.source.connect):
                    log("headset connected")
                    waiting = False
                continue
            try:
                ready = self.source.available()
                while ready >= FRAME:
                    self.process(self.source.read(FRAME))
                    ready -= FRAME
            except SignalLost as e:
                self.signal_lost(str(e))
            if time.monotonic() >= next_status:
                next_status = time.monotonic() + 1.0
                self.emit(self.status())
                if self.mode == "test" or self.score.trials:
                    self.emit({"type": "metrics", **(self.session.score if self.session else self.score).summary(self.decoder.sample)})
            if getattr(self.source, "finished", False):
                log("end of recording")
                self.glove.open_hand()
                self.emit({"type": "event", "kind": "end", "sample": self.decoder.sample})
                return
            await asyncio.sleep(1 / 128)

    # ------------------------------------------------------------- lifecycle --
    async def run(self, port: int = 8765, browser: bool = True, keep_open: bool = True):
        self.loop = asyncio.get_running_loop()
        http_port, ws_port = _free_ports(port)
        origins = [f"http://{host}:{http_port}" for host in ("localhost", "127.0.0.1")]

        async def client(ws):
            self.clients.add(ws)
            try:
                await ws.send(json.dumps(_finite(self.status())))
                if self.session:
                    await ws.send(json.dumps(_finite(self.session.describe())))
                async for raw in ws:
                    self.on_message(raw)
            finally:
                self.clients.discard(ws)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", http_port), functools.partial(_Static, directory=str(WEB)))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.glove.start()
        try:
            # Only this console's own page may connect and send commands.
            async with serve(client, "127.0.0.1", ws_port, origins=origins):
                url = f"http://localhost:{http_port}"
                log(f"NeuroFlexion {self.mode}  {url}  model: {self.decoder.clf.name}")
                if browser:
                    webbrowser.open(url)
                await self.stream()
                if keep_open:
                    await asyncio.Event().wait()
        finally:
            self.glove.stop()
            httpd.shutdown()
            self._log.close()

    def main(self, **kwargs):
        def stop(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)           # closing the terminal still opens the hand
        signal.signal(signal.SIGHUP, stop)
        try:
            asyncio.run(self.run(**kwargs))
        except KeyboardInterrupt:
            log("stopped, hand open")


def _free_ports(port: int) -> tuple[int, int]:
    """The page on `port`, its WebSocket one above. Moves up if something else is using them."""
    def free(p):
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", p)) != 0
    while not (free(port) and free(port + 1)):
        port += 2
    return port, port + 1


class _Static(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
