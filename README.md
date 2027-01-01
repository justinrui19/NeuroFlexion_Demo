# NeuroFlexion

**Imagine closing your hand, and the glove closes it.**

NeuroFlexion is a working brain-computer interface prototype. An EEG headset reads the brain, a small neural network on a laptop recognises an imagined grasp, and an ESP32 opens five air valves that curl the soft 3D-printed fingers of a glove. Nobody presses a button: only the decoder can close the hand.

![The glove, the air and electronics pouch, and the EPOC X headset](docs/images/kit.jpg)

## How it works

Imagining a hand movement weakens the 8–30 Hz rhythms over the motor cortex, much as making the movement does. NeuroFlexion looks for that drop twice a second.

![Signal path and air path](docs/images/system.png)

1. **Read.** An EMOTIV EPOC X streams 14 channels at 256 Hz over Lab Streaming Layer.
2. **Clean.** A 1–40 Hz band-pass, a 60 Hz notch and an average reference remove drift, mains hum and shared noise.
3. **Check.** A quality gate rejects blinks, jaw clenches and dry sensors. A rejected window can never close the hand.
4. **Decode.** EEGNet, a 2,610-parameter convolutional network, scores the last 3 seconds from 0 to 1.
5. **Decide.** Two scores in a row of at least 0.65 close the hand. One stray score does nothing.
6. **Move.** One letter goes to the ESP32 over Bluetooth, and the valves send air to the fingers.

[docs/APPROACH.md](docs/APPROACH.md) explains each choice.

## Try it

No hardware is needed. On a Mac with Python 3.11 or newer:

```bash
./start.command replay
```

This plays a real EEG recording through the full decoder and opens the console in a browser.

![The console during a replay](docs/images/console.png)

*The included recording in the console. The blue line marks the instruction to imagine closing the hand. The decoder detected the grasp 2.20 s later.*

With the headset and glove connected:

| Command | What it does |
|---|---|
| `./start.command check` | Confirms in 60 s that the headset is picking up a real brain rhythm |
| `./start.command valves` | Curls each finger in turn, then the whole hand |
| `python -m neuroflexion record` | Records 240 guided trials from the wearer |
| `python -m neuroflexion calibrate` | Fine-tunes the decoder on those recordings |
| `python -m neuroflexion test` | Runs 64 scored live trials and saves the result |
| `./start.command` | Runs headset → decoder → glove |

Wiring, air safety and calibration are in [docs/SETUP.md](docs/SETUP.md).


### Headset signal check

Closing the eyes should raise the 8–12 Hz rhythm at the back of the head. In the first EPOC X recording it did not (0.85×), and the signal was weak: poor contact, rejected. In the second it rose 7.33×: accepted.

![Two EPOC X signal checks](docs/images/signal-check.png)

## Safety

Open is the safe state. The hand opens when the decoder returns to rest, the signal is lost, 5 seconds pass, someone presses Esc or the program stops. The ESP32 also opens it by itself if Bluetooth drops, the laptop goes quiet for 5 seconds or any valve has been on for 20 seconds. The valves vent when power fails.

## Limits

- False grasps at rest are still frequent: two to four a minute.
- The EPOC X has no sensor directly over the hand area, which limits any decoder that uses it.
- People differ widely. Before calibration, accuracy ran from 56 % to 84 %.
- This is a prototype, not a medical device.

## Repository

| Folder | Contents |
|---|---|
| `neuroflexion/` | The live system: headset input, filters, decoder, glove link, browser console |
| `training/` | Download, training, calibration and evaluation |
| `firmware/` | The ESP32 valve controller |
| `tests/` | Automated tests, including the compiled firmware |
| `results/` | The measured numbers behind the tables |
| `docs/` | Approach, setup and full results |

## Credits
- **Network:** Lawhern et al., "EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces," *Journal of Neural Engineering*, 2018.
