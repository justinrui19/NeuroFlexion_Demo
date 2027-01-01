import json
import os
import pty
import shutil
import subprocess
import sys
import threading
import time
import tty
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LSLAPICFG"] = str(Path(__file__).with_name("lsl.cfg"))


def wait_for(condition, timeout=10.0, every=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(every)
    return False


class Board:
    """NeuroFlexion.ino, compiled for this computer and attached to a serial port."""

    PINS = {26: "thumb", 27: "index", 25: "middle", 33: "ring", 32: "pinky"}

    def __init__(self, binary, speedup=1):
        self.master, slave = pty.openpty()
        tty.setraw(slave)
        self.port = os.ttyname(slave)
        self._slave = slave
        self.pins = dict.fromkeys(self.PINS.values(), False)
        self.history = []                       # (time, finger, on)
        self.process = subprocess.Popen([binary, str(self.master)], pass_fds=[self.master], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, env={**os.environ, "SPEEDUP": str(speedup)})
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        for line in self.process.stdout:
            if line.startswith("PIN "):
                _, pin, on = line.split()
                self.pins[self.PINS[int(pin)]] = on == "1"
                self.history.append((time.monotonic(), self.PINS[int(pin)], on == "1"))

    @property
    def closed(self):
        return all(self.pins.values())

    @property
    def open(self):
        return not any(self.pins.values())

    def stop(self):
        self.process.kill()
        self.process.wait()
        os.close(self.master)
        os.close(self._slave)


@pytest.fixture(scope="session")
def firmware(tmp_path_factory):
    if not shutil.which("clang++"):
        pytest.skip("needs clang++ (xcode-select --install)")
    out = tmp_path_factory.mktemp("firmware") / "board"
    host = ROOT / "tests" / "firmware_host"
    subprocess.run(["clang++", "-std=c++17", "-I", str(host), str(host / "main.cpp"), "-o", str(out)], check=True)
    return str(out)


@pytest.fixture
def board(firmware):
    b = Board(firmware)
    yield b
    b.stop()


@pytest.fixture
def fast_board(firmware):
    """The same firmware with its clock running 20 times faster, to reach the safety timers."""
    b = Board(firmware, speedup=20)
    yield b
    b.stop()
