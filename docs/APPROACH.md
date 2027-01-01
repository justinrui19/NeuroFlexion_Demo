# Approach

Imagining a hand movement weakens the 8–30 Hz rhythms over the motor cortex, much as making the movement does. NeuroFlexion looks for that drop, and closes the glove only when it sees it twice in a row.

![Signal path and air path](images/system.png)

## From scalp to decision

| Step | What happens | Why | Code |
|---|---|---|---|
| 1. Read | 14 channels at 256 Hz, from EmotivPRO over Lab Streaming Layer. Channels are matched by name | | `sources.py` |
| 2. Band-pass | 1–40 Hz, 4th-order Butterworth, zero-phase | Removes the electrode offset, drift and most muscle noise, and keeps 8–30 Hz intact | `filters.py` |
| 3. Notch | 60 Hz, Q 30 | Mains hum | `filters.py` |
| 4. Average reference | Subtracts the mean of all channels | Removes what every sensor shares | `filters.py` |
| 5. Window | The last 3 s of a 5 s buffer, every 0.5 s: 14 × 768 samples | The first 2 s absorb the filters' edge effects | `decoder.py` |
| 6. Quality gate | Rejects blinks, jaw clenches and dry sensors | A rejected window can never close the hand | `quality.py` |
| 7. EEGNet | One grasp score from 0 to 1 | | `model.py` |
| 8. Two votes | Two scores in a row of at least 0.65 close the hand | One stray score does nothing | `decision.py` |
| 9. Command | `F` closes, `0` opens | | `glove.py` |

The windows are divided by the session's typical amplitude over the last minute, never by their own. Scaling each window by itself would erase the power drop the model looks for.

## The model

EEGNet-8,2 has 2,610 parameters, which suits small EEG datasets.

- **Temporal layer:** eight filters, each half a second long, learn which rhythms matter.
- **Spatial layer:** two filters per rhythm learn which sensors matter.
- **Separable and dense layers:** summarise how each rhythm changes over the window.

It is trained in PyTorch and runs live as an ONNX file, in about 1 to 2 ms on a laptop.

People are split before training: 74 to learn from, 14 to choose settings, 16 for the results. No person appears in two groups.

## The decision

Scores of 0.35 or below vote to open. Anything between 0.35 and 0.65 clears the count.

| Score | 0.71 | 0.59 | 0.69 | 0.74 | 0.91 | 0.28 | 0.21 |
|---|---|---|---|---|---|---|---|
| Votes | 1 close | cleared | 1 close | **2 close** | 2 close | 1 open | **2 open** |
| Hand | open | open | open | **closed** | closed | closed | **open** |

Before voting, each score is shifted by a prior adjustment, which sets how readily the hand closes. It is chosen on trials the model did not learn from: the setting with the best balance of detected grasps and quiet rests, among those that keep the hand open in at least 85 % of rest trials. `calibrate` chooses it again for each wearer.

The design value was 0.25, the expected share of grasps in everyday use. On held-out people it made the glove almost never close: about 1 % of imagined grasps were detected. The fitted value for the base model is **0.58**, which detects about 43 % and keeps the hand open in about 90 % of rest trials. The 0.65 threshold and the two votes are unchanged.

The "deviation from rest" trace measures how far the signal is from the resting pattern (CSP features, Mahalanobis distance). It is for the display only.

## Calibration

`record` collects 240 trials with the headset on. `calibrate` fine-tunes the base model on them. It is scored by block, never by window, because neighbouring windows share most of their samples and would leak answers into the test.

## What opens the hand

Opening is the safe state, so many things cause it and each works alone.

| If | The hand opens | Who does it |
|---|---|---|
| Two scores vote to open | at once | laptop |
| No usable signal | after 2 s | laptop |
| The headset drops out | after 1 s of silence at most | laptop |
| It has been closed a while | after 5 s (`--hold`) | laptop |
| Someone presses Esc, or the program stops | at once | laptop |
| Bluetooth disconnects | at once | ESP32 |
| The laptop goes quiet | after 5 s | ESP32 |
| Any valve has been on for 20 s, whatever the laptop says | then, and it stays locked until told to open | ESP32 |
| Power fails | at once: the valves vent when off | valves |

This is a prototype. It is not a medical device.
