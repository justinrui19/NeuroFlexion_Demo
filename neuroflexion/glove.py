"""
Link to the glove: one letter per command to the ESP32, over Bluetooth or USB serial.

    laptop → ESP32    F close all five fingers    0 open    H heartbeat
                      T I M R P close one finger (valve test)
    ESP32 → laptop    ACK:FIST  ACK:RELEASED  ACK:HEARTBEAT  ACK:THUMB …

One background thread owns the serial port. It finds the glove, confirms the
firmware answers, keeps the heartbeat going and reconnects after a dropout.

What opens the hand
    the decoder returns to rest, or the EEG signal is lost
    `hold_s` seconds have passed since it closed
    Esc in the console, or the console exits
    the ESP32's own timers, if the laptop or the link fails (see firmware/)
"""

from __future__ import annotations

import glob
import queue
import threading
import time
from typing import Callable

import serial

BAUD = 115200
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_COMMANDS = {"T": "thumb", "I": "index", "M": "middle", "R": "ring", "P": "pinky"}
ACKS = {"F": "ACK:FIST", "0": "ACK:RELEASED", "H": "ACK:HEARTBEAT",
        **{c: f"ACK:{f.upper()}" for c, f in FINGER_COMMANDS.items()}}
HEARTBEAT_S = 2.0
RESEND_S = 0.6            # repeat a command once if it is not acknowledged
LOST_S = 6.0              # no reply for this long: reconnect
RETRY_S = 3.0


def find_port(usb: bool = False) -> str | None:
    """The paired glove appears as /dev/cu.NeuroFlexion on macOS."""
    patterns = ("/dev/cu.usbserial*", "/dev/cu.usbmodem*", "/dev/cu.SLAB*", "/dev/cu.wchusb*", "/dev/ttyUSB*", "/dev/ttyACM*") \
        if usb else ("/dev/cu.NeuroFlexion*", "/dev/rfcomm*")
    ports = sorted(p for pattern in patterns for p in glob.glob(pattern))
    return ports[0] if ports else None


class Glove:
    def __init__(self, port: str | None = None, usb: bool = False, hold_s: float = 5.0,
                 on_change: Callable[[str, float | None], None] = lambda text, rtt: None):
        self.port_arg, self.usb, self.hold_s, self.on_change = port, usb, hold_s, on_change
        self.state = "searching"                      # searching → connecting → connected
        self.port: str | None = None
        self.valves = dict.fromkeys(FINGERS, False)   # last state the ESP32 confirmed
        self.rtt_ms: float | None = None
        self._commands: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="glove", daemon=True)

    # ------------------------------------------------------- called from outside
    def start(self) -> "Glove":
        self._thread.start()
        return self

    def stop(self):
        """Open the hand, then let go of the port."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=4)

    def close_hand(self):
        self.send("F")

    def open_hand(self):
        self.send("0")

    def send(self, command: str):
        # Never queue a grasp for a glove that is not there: it would fire on reconnect.
        if self.state == "connected":
            self._commands.put(command)

    # ------------------------------------------------------------ glove thread
    def _set(self, state: str):
        if state != self.state:
            self.state = state
            self.on_change(state, None)

    def _run(self):
        while not self._stop.is_set():
            port = self.port_arg or find_port(self.usb)
            if port is None:
                self._set("searching")
                self._stop.wait(RETRY_S)
                continue
            self._set("connecting")
            try:
                with serial.Serial(port, BAUD, timeout=0.02, write_timeout=1.0) as link:
                    self._stop.wait(2.0)              # an ESP32 on USB restarts when the port opens
                    if self._handshake(link):
                        self.port = port
                        self._serve(link)
            except (serial.SerialException, OSError) as e:
                self.on_change(f"{port}: {e}", None)
            self.valves = dict.fromkeys(FINGERS, False)
            self._set("searching")
            self._stop.wait(RETRY_S)

    def _handshake(self, link) -> bool:
        link.reset_input_buffer()
        self._rx = b""
        deadline = time.monotonic() + 10              # macOS brings Bluetooth up after the port opens
        next_probe = 0.0
        while time.monotonic() < deadline and not self._stop.is_set():
            if time.monotonic() >= next_probe:
                link.write(b"H\r\n")
                next_probe = time.monotonic() + 1.0
            if "ACK:HEARTBEAT" in self._lines(link):
                return True
        return False

    def _lines(self, link) -> list[str]:
        self._rx += link.read(link.in_waiting or 1)
        *lines, self._rx = self._rx.split(b"\n")
        return [t for t in (line.decode("ascii", "replace").strip() for line in lines) if t]

    def _serve(self, link):
        while not self._commands.empty():
            self._commands.get_nowait()
        waiting: dict[str, list] = {}                 # ack → [command, sent at, resends left]
        closed_at: float | None = None

        def write(command: str, resends: int = 1):
            link.write(f"{command}\r\n".encode())
            waiting[ACKS[command]] = [command, time.monotonic(), resends]

        write("0")
        self._set("connected")
        last_reply = last_beat = time.monotonic()
        while True:
            if self._stop.is_set():
                link.write(b"0\r\n")
                link.flush()
                time.sleep(0.15)
                return
            while not self._commands.empty():
                command = self._commands.get_nowait()
                if command == "0":
                    waiting = {a: w for a, w in waiting.items() if w[0] in "0H"}   # a grasp must not be resent now
                    closed_at = None
                else:
                    closed_at = closed_at or time.monotonic()
                write(command)
            now = time.monotonic()
            if closed_at and now - closed_at > self.hold_s:
                closed_at = None
                waiting = {a: w for a, w in waiting.items() if w[0] in "0H"}
                write("0")
            if now - last_beat > HEARTBEAT_S:
                last_beat = now
                write("H", 0)
            for text in self._lines(link):
                last_reply = time.monotonic()
                sent = waiting.pop(text, None)
                if sent:
                    self.rtt_ms = (last_reply - sent[1]) * 1e3
                if text == "ACK:FIST":
                    self.valves = dict.fromkeys(FINGERS, True)
                elif text == "ACK:RELEASED":
                    self.valves = dict.fromkeys(FINGERS, False)
                    if "ACK:FIST" not in waiting:     # the ESP32 may also open the hand on its own
                        closed_at = None
                elif text.startswith("ACK:") and text[4:].lower() in FINGERS:
                    self.valves = {**self.valves, text[4:].lower(): True}
                self.on_change(text, self.rtt_ms if sent else None)
            for ack, (command, at, resends) in list(waiting.items()):
                if time.monotonic() - at > RESEND_S:
                    del waiting[ack]
                    if resends:
                        write(command, resends - 1)
            if time.monotonic() - last_reply > LOST_S:
                self.on_change("no reply from the glove", None)
                return


class NoGlove:
    """Used with --no-glove: the on-screen hand follows the decoder, nothing is sent."""

    state, port, rtt_ms = "off", None, None

    def __init__(self, hold_s: float = 5.0, on_change=lambda text, rtt: None):
        self.valves = dict.fromkeys(FINGERS, False)
        self.hold_s, self.on_change, self._timer = hold_s, on_change, None

    def start(self):
        return self

    def stop(self):
        if self._timer:
            self._timer.cancel()

    def close_hand(self):
        self.send("F")

    def open_hand(self):
        self.send("0")

    def send(self, command: str):
        self.stop()
        self.valves = dict.fromkeys(FINGERS, command == "F")
        if command == "F":
            self._timer = threading.Timer(self.hold_s, self.open_hand)
            self._timer.daemon = True
            self._timer.start()
        self.on_change("hand", None)
