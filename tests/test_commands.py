"""The command line, run the way a person runs it."""

import json
import os
import signal
import socket
import subprocess
import sys
import threading

import pytest
from conftest import ROOT, Board, wait_for
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from neuroflexion import WEIGHTS


def command(*args, **kw):
    return subprocess.Popen([sys.executable, "-m", "neuroflexion", *args], cwd=ROOT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}, **kw)


def reachable(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def watch(port):
    """Stand in for the open browser page until the program stops."""
    try:
        with connect(f"ws://127.0.0.1:{port + 1}", origin=f"http://localhost:{port}") as page:
            for _ in page:
                pass
    except ConnectionClosed:
        pass


def test_valves_exercises_every_finger(board):
    out, _ = command("valves", "--usb", "--port", board.port).communicate(timeout=60)
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        assert f"valves on: {finger}\n" in out, out
    assert "valves on: thumb, index, middle, ring, pinky" in out
    assert "NO REPLY" not in out
    assert wait_for(lambda: board.open)


def test_stopping_the_program_mid_grasp_opens_the_hand(firmware):
    """Ctrl-C, a kill and a closed terminal window, each while the decoder holds the hand closed."""
    runs = []
    try:
        for i, how in enumerate((signal.SIGINT, signal.SIGTERM, signal.SIGHUP)):
            board, port = Board(firmware), 8931 + 2 * i
            p = command("replay", "--glove", "--usb", "--port", board.port, "--no-browser", "--http-port", str(port))
            runs.append((how, board, p))
            assert wait_for(lambda: reachable(port + 1), timeout=20)
            threading.Thread(target=watch, args=(port,), daemon=True).start()          # a replay waits for a viewer
        for how, board, p in runs:
            assert wait_for(lambda: board.closed, timeout=45), "the decoder never closed the hand"
            p.send_signal(how)
            out, _ = p.communicate(timeout=10)
            assert "hand open" in out
            assert wait_for(lambda: board.open, timeout=1)        # well before the firmware's own 5 s failsafe
    finally:
        for _, board, p in runs:
            p.kill()
            board.stop()


@pytest.mark.parametrize("seconds", ["0", "20"])
def test_hold_stays_below_the_firmware_cutoff(seconds):
    out, _ = command("run", "--hold", seconds).communicate(timeout=30)
    assert "must be between 1 and 15 seconds" in out


def test_base_model_carries_its_operating_point():
    meta = json.loads((WEIGHTS / "base" / "eegnet.json").read_text())
    assert 0 < meta["deploy_prior"] < 1
    assert meta["operating_point"]["rests_kept"] >= 0.85
