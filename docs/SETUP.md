# Setup

About an hour the first time, five minutes after that. Do the steps in order: each one ends with a check.

![Parts](images/parts.png)

1 power bank · 2 ESP32 · 3 valve leads · 4 solenoid valves · 5 printed fingers · 6 regulator and gauge · 7 five-way split · 8 shut-off valve · 9 air reservoir

![Signal path and air path](images/system.png)

## 1. Wire and plumb the glove

| Finger | ESP32 pin | Letter |
|---|---|---|
| Thumb | GPIO 26 | `T` |
| Index | GPIO 27 | `I` |
| Middle | GPIO 25 | `M` |
| Ring | GPIO 33 | `R` |
| Pinky | GPIO 32 | `P` |

Each pin goes to the input of that valve's driver, never to the coil itself. A pin supplies a few milliamps and a coil needs far more.

- Read the coil voltage printed on the valve and power the drivers from a supply of that voltage.
- Join the grounds of the ESP32, the drivers and the valve supply.
- Each coil needs a flyback diode, unless the driver board already has one.

Air runs reservoir → shut-off valve → regulator → five-way split → valves → fingers. With a valve off, its finger vents through the valve and opens.

**Air safety.** Wear eye protection. Fill the reservoir with the shut-off valve closed and stay below the rating of the weakest part. Open it slowly with the regulator at zero, then raise the pressure until a finger curls fully, about 5 to 10 psi. Close the shut-off valve and bleed the line before touching the tubing.

## 2. Flash the ESP32

Use an original ESP32 (WROOM or WROVER). The S2, S3 and C3 have no Bluetooth Classic.

1. Open `firmware/NeuroFlexion/NeuroFlexion.ino` in the Arduino IDE, with the "esp32 by Espressif" boards installed (built with core 3.3.1).
2. **Tools → Board → ESP32 Dev Module**.
3. **Tools → Partition Scheme → Huge APP**. It does not fit the default layout.
4. Upload.
5. Within two minutes of power-up, open **System Settings → Bluetooth** on the Mac and connect to **NeuroFlexion**.

**Check:** with the air on, run

```bash
./start.command valves           # add --usb to use the cable instead of Bluetooth
```

Each finger should curl in turn, then the whole hand. If the wrong finger moves, swap its wire.

## 3. Connect the headset

1. In the EMOTIV Launcher, set the EPOC X to **256 Hz**.
2. Wet the felts, fit the headset and adjust it until contact quality is green, FC5 and FC6 first. They sit closest to the hand area.
3. In EmotivPRO, open the **Lab Streaming Layer** outlet settings, select **EEG** and **Contact Quality**, and start the stream. Raw EEG depends on your EmotivPRO licence. ([EMOTIV's guide](https://emotiv.gitbook.io/emotivpro-v3/lab-streaming-layer-lsl/lsl-outlet))

**Check:**

```bash
./start.command check
```

Press Space and follow the instructions for a minute. Closing your eyes should raise the 8–12 Hz rhythm at the back of the head by at least 1.2×. If it does not, the headset is not reading your brain yet: re-wet the felts and try again.

## 4. Calibrate

```bash
source .venv/bin/activate
pip install -r requirements-train.txt       # once
python -m neuroflexion record
python -m neuroflexion calibrate
```

`record` shows four blocks of 60 trials with breaks. At **Close**, imagine closing your hand without moving it. At **Rest**, do nothing. Blink and swallow during **Relax**. The glove stays open.

`calibrate` takes a minute or two and prints accuracy on blocks it did not train on. If calibration did not help, it keeps the model you had. Below 60 % the glove will be unreliable: fix contact and record again. More sessions help, and it uses every one in `data/sessions/`.

## 5. Test, then use it

```bash
python -m neuroflexion test      # 64 trials, about 8 minutes, saved to results/
python -m neuroflexion run
```

![The live test](images/live-test.png)

*The screen during a test. The EEG shown is a headset recording played over Lab Streaming Layer.*

The glove opens when you rest, after 5 seconds (`--hold`, up to 15), or when you press Esc.

## The display

Any browser on the laptop, at <http://localhost:8765>. It opens by itself. For an audience, drag the window to the second screen and make it full screen.

| Panel | Shows |
|---|---|
| Large panel | The 14 channels at each cleaning stage |
| Sensorimotor map | 8–30 Hz power against rest. Blue is the drop that imagining a movement causes |
| FC5 spectrum | Power by frequency now (solid) and at rest (dashed) |
| Deviation from rest | How far the signal is from the resting pattern. For display only: it never moves the glove |
| Decoder | The grasp score, twice a second. Numbered dots are votes, orange crosses are windows rejected as noise |
| Bottom right | The decision, and the valves the ESP32 has confirmed |

| Key | |
|---|---|
| `Esc` | Open the hand |
| `Space` | Start a guided session |
| `1`–`4` | Raw, band-pass, notch, average reference |
| `+` `-` | Trace height |
| `P` · `L` · `T` | Freeze · event log · light or dark |

## If something is wrong

| Symptom | Fix |
|---|---|
| EPOC X stays on "Searching…" | Start the LSL stream in EmotivPRO. Allow Python through the macOS firewall |
| "Set the EPOC X to 256 Hz" | Change the rate in the EMOTIV Launcher and restart the stream |
| Glove stays on "Searching…" | Reconnect it in Bluetooth settings. Close the Arduino serial monitor. Or use `--usb` |
| Glove never appears in Bluetooth | Restart the ESP32, which is discoverable for two minutes. Send `B` over USB to forget old pairings |
| Valves click but fingers stay flat | Shut-off valve closed, regulator at zero, or reservoir empty |
| Hand opens every few seconds | Normal after the hold limit. Rest, then imagine again |
| Many orange crosses | Blinks, jaw tension or dry felts |
| Closes when you are resting | Calibrate. Then try `--votes 3`, which is stricter but misses more grasps |
| Power bank switches off | The sketch raises its current every 10 s to prevent this. Some banks also need a small dummy load (see `KEEPALIVE_LOAD_PIN`) |
