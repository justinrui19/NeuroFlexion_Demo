"""The laptop's glove link talking to the real firmware code over a serial port."""

import os
import time

from conftest import wait_for

from neuroflexion.glove import Glove


def linked(board, **kw):
    g = Glove(port=board.port, **kw).start()
    assert wait_for(lambda: g.state == "connected"), g.state
    return g


def test_close_and_open(board):
    g = linked(board)
    g.close_hand()
    assert wait_for(lambda: board.closed and all(g.valves.values()), 1)
    assert g.rtt_ms is not None
    g.open_hand()
    assert wait_for(lambda: board.open and not any(g.valves.values()), 1)
    g.stop()


def test_each_finger_has_its_own_valve(board):
    g = linked(board)
    for command, finger in (("T", "thumb"), ("I", "index"), ("M", "middle"), ("R", "ring"), ("P", "pinky")):
        g.send(command)
        assert wait_for(lambda: [f for f, on in board.pins.items() if on] == [finger], 1), finger
        g.open_hand()
        assert wait_for(lambda: board.open, 1)
    g.stop()


def test_hold_limit_opens_the_hand(board):
    g = linked(board, hold_s=0.5)
    g.close_hand()
    assert wait_for(lambda: board.closed, 1)
    assert wait_for(lambda: board.open, 1.5)
    g.stop()


def test_stopping_the_program_opens_the_hand(board):
    g = linked(board, hold_s=30)
    g.close_hand()
    assert wait_for(lambda: board.closed, 1)
    g.stop()
    assert wait_for(lambda: board.open, 1)


def test_no_grasp_is_sent_without_a_glove():
    g = Glove(port="/dev/does-not-exist")
    g.close_hand()
    assert g._commands.empty()


def test_firmware_opens_when_the_laptop_goes_silent(fast_board):
    os.write(fast_board._slave, b"F\r\n")
    assert wait_for(lambda: fast_board.closed, 1)
    assert wait_for(lambda: fast_board.open, 1)          # 5 s on the board's clock


def test_firmware_limits_hold_time_even_with_heartbeats(fast_board):
    os.write(fast_board._slave, b"F\r\n")
    assert wait_for(lambda: fast_board.closed, 1)
    start = time.monotonic()
    while fast_board.closed and time.monotonic() - start < 3:
        os.write(fast_board._slave, b"H\r\nF\r\n")       # cannot extend it
        time.sleep(0.05)
    assert fast_board.open and 0.8 < time.monotonic() - start < 1.6   # 20 s on the board's clock
    os.write(fast_board._slave, b"F\r\n")
    time.sleep(0.2)
    assert fast_board.open                                # blocked until an explicit open
    os.write(fast_board._slave, b"0\r\nF\r\n")
    assert wait_for(lambda: fast_board.closed, 1)
