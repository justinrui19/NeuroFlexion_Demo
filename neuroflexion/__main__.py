"""
NeuroFlexion: imagine closing your hand, and the glove closes it.

    python -m neuroflexion run          live: headset → decoder → glove
    python -m neuroflexion check        60 s signal check with the headset on
    python -m neuroflexion record       record training trials (4 × 60)
    python -m neuroflexion calibrate    fit the decoder to your recordings
    python -m neuroflexion test         64 scored live trials
    python -m neuroflexion valves       open each finger in turn, no headset needed
    python -m neuroflexion replay FILE  play a recording through the full system
"""

from __future__ import annotations

import argparse
import sys
import time

from . import DATA


def hold_seconds(text: str) -> float:
    """The ESP32 cuts every valve after 20 s on its own, so the laptop has to let go well before that."""
    s = float(text)
    if not 1 <= s <= 15:
        raise argparse.ArgumentTypeError("must be between 1 and 15 seconds")
    return s


def main():
    ap = argparse.ArgumentParser(prog="neuroflexion", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    console = argparse.ArgumentParser(add_help=False)
    console.add_argument("--no-browser", action="store_true", help="do not open the console automatically")
    console.add_argument("--http-port", type=int, default=8765)
    glove = argparse.ArgumentParser(add_help=False)
    glove.add_argument("--port", help="glove serial port (default: the paired NeuroFlexion device)")
    glove.add_argument("--usb", action="store_true", help="glove on a USB cable instead of Bluetooth")
    glove.add_argument("--no-glove", action="store_true", help="run without the glove; the on-screen hand still moves")
    glove.add_argument("--hold", type=hold_seconds, default=5.0, metavar="S", help="open the hand after this many seconds (1 to 15, default 5)")
    decoder = argparse.ArgumentParser(add_help=False)
    decoder.add_argument("--model", choices=["personal", "base"], help="default: personal once calibrated, otherwise base")
    decoder.add_argument("--tau", type=float, default=0.65, help="grasp score needed (default 0.65)")
    decoder.add_argument("--votes", type=int, default=2, help="consecutive scores needed (default 2)")

    sub.add_parser("run", parents=[console, glove, decoder])
    sub.add_parser("check", parents=[console])
    p = sub.add_parser("record", parents=[console])
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--trials", type=int, default=60, help="trials per block")
    p = sub.add_parser("test", parents=[console, glove, decoder])
    p.add_argument("--trials", type=int, default=64)
    p = sub.add_parser("replay", parents=[console, glove, decoder])
    p.add_argument("--glove", action="store_true", help="let the recording drive the real glove as well")
    p.add_argument("file", nargs="?", default=str(DATA / "replay" / "imagined_fist.npz"))
    sub.add_parser("valves", parents=[glove])
    p = sub.add_parser("calibrate")
    p.add_argument("sessions", nargs="*", help="recordings to use (default: every *_record.npz in data/sessions)")
    a = ap.parse_args()

    if a.command == "calibrate":
        from training.calibrate import calibrate
        return calibrate(a.sessions)
    if a.command == "valves":
        return valves(a)

    from .decoder import Classifier
    from .glove import Glove, NoGlove
    from .server import Console
    from .sources import Headset, Replay
    from . import WEIGHTS

    source = Replay(a.file) if a.command == "replay" else Headset()
    folder = WEIGHTS / a.model if getattr(a, "model", None) else None
    use_glove = not a.no_glove if a.command in ("run", "test") else getattr(a, "glove", False)

    def glove_factory(on_change):
        if use_glove:
            return Glove(a.port, a.usb, a.hold, on_change)
        return NoGlove(getattr(a, "hold", 5.0), on_change)

    Console(source, Classifier(folder), glove_factory, mode="run" if a.command == "replay" else a.command,
            tau=getattr(a, "tau", 0.65), votes=getattr(a, "votes", 2), trials=getattr(a, "trials", 0),
            blocks=getattr(a, "blocks", 1)).main(port=a.http_port, browser=not a.no_browser)


def valves(a):
    """Open one finger at a time, then the whole hand, and report what the ESP32 confirmed."""
    from .glove import FINGER_COMMANDS, Glove

    g = Glove(a.port, a.usb, hold_s=3.0, on_change=lambda text, rtt: None).start()
    try:
        print("Looking for the glove…", flush=True)
        for _ in range(300):
            if g.state == "connected":
                break
            time.sleep(0.1)
        else:
            sys.exit("No glove found. See docs/SETUP.md, step 2.")
        print(f"Connected on {g.port}")
        for command, finger in [*FINGER_COMMANDS.items(), ("F", "whole hand")]:
            g.send(command)
            time.sleep(1.5)
            opened = [f for f, on in g.valves.items() if on]
            print(f"  {finger:10s}  {'ok' if opened else 'NO REPLY'}   valves on: {', '.join(opened) or 'none'}")
            g.open_hand()
            time.sleep(0.8)
    finally:
        g.stop()


if __name__ == "__main__":
    main()
