"""
The whole system at once, in real time.

EEG is published over Lab Streaming Layer exactly as EmotivPRO publishes it. The
running server receives it, decodes it, and commands the real firmware over a
serial port, while a WebSocket client plays the part of the browser.
"""

import asyncio
import json
import threading
import time
import uuid

import numpy as np
import pytest
from conftest import wait_for
from test_decoder import Scripted, noise
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from neuroflexion import CHANNELS, FS, server
from neuroflexion.glove import Glove
from neuroflexion.server import Console
from neuroflexion.sources import Headset

pylsl = pytest.importorskip("pylsl")


class Outlet:
    """Publishes EEG in EmotivPRO's documented column layout."""

    COLUMNS = ["Timestamp", "Counter", "Interpolate", *CHANNELS, "HardwareMarker", "Markers"]

    def __init__(self, name):
        info = pylsl.StreamInfo(name, "EEG", len(self.COLUMNS), FS, "double64", uuid.uuid4().hex)
        desc = info.desc().append_child("channels")
        for c in self.COLUMNS:
            desc.append_child("channel").append_child_value("label", c)
        self.out, self.on = pylsl.StreamOutlet(info, chunk_size=8), True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        k, t0 = 0, time.perf_counter()
        eeg = noise(60)
        while self.on:
            while k < (time.perf_counter() - t0) * FS:
                x = eeg[:, k % eeg.shape[1]]
                self.out.push_sample([time.time(), k % 128, 0, *x, 0, 0])
                k += 1
            time.sleep(0.01)
        self.out = None                          # the stream disappears, as when EmotivPRO closes


def test_headset_to_valves(board, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOGS", tmp_path)
    grasping = {"on": False}
    name = f"NeuroFlexion-test-{uuid.uuid4().hex[:6]}"
    outlet = Outlet(name)
    console = Console(Headset(name), Scripted(lambda: 0.9 if grasping["on"] else 0.1),
                      lambda cb: Glove(port=board.port, hold_s=30, on_change=cb))
    seen = []

    async def scenario():
        running = asyncio.create_task(console.run(port=18765, browser=False))
        await asyncio.sleep(1)
        with pytest.raises(InvalidStatus):       # another website must not be able to reach the glove
            await connect("ws://127.0.0.1:18766", origin="http://example.com")
        async with connect("ws://127.0.0.1:18766", origin="http://localhost:18765", max_size=None) as ws:
            async def listen():
                async for raw in ws:
                    seen.append(json.loads(raw, parse_constant=lambda c: pytest.fail(f"{c} is not valid JSON")))
            listener = asyncio.create_task(listen())
            ok = lambda f, t: asyncio.to_thread(wait_for, f, t)

            assert await ok(lambda: console.decoder.ready and console.glove.state == "connected", 25)
            assert board.open

            grasping["on"] = True                # the decoder sees a grasp: the valves must switch on
            t0 = time.monotonic()
            assert await ok(lambda: board.closed, 3)
            assert time.monotonic() - t0 < 1.6   # two votes, 0.5 s apart, plus the link
            grasping["on"] = False
            assert await ok(lambda: board.open, 3)

            grasping["on"] = True
            assert await ok(lambda: board.closed, 3)
            await ws.send(json.dumps({"type": "release"}))        # Esc
            assert await ok(lambda: board.open, 1)

            assert await ok(lambda: board.closed, 3)
            outlet.on = False                    # the headset drops out while the hand is closed
            assert await ok(lambda: board.open, 4)
            listener.cancel()
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)

    asyncio.run(scenario())
    kinds = {m["type"] for m in seen}
    assert {"status", "samples", "hop", "monitor", "psd", "glove", "event"} <= kinds
    first = next(m for m in seen if m["type"] == "samples")
    assert np.shape(first["car"]) == (14, 8)
    assert any(m.get("kind") == "signal_lost" for m in seen)
