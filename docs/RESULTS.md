# Results

The integrated system works from headset stream to valve outputs (see [The system](#the-system)). The accuracy figures come from recorded EEG. The commands to regenerate them are at the end.

## Decoding people the model has never seen

16 people from the PhysioNet dataset, none of them used for training or for choosing settings. Brackets are 95 % intervals across people.

**Single 3 s windows** (6,723 windows, 50 % is chance)

| | Balanced accuracy | AUC |
|---|---|---|
| EEGNet | **72 %** (69–76) | 0.80 |
| CSP + LDA baseline | 58 % (53–63) | 0.64 |

**The live rule**, with the quality gate and two votes

| | Before calibration | After calibration |
|---|---|---|
| Grasps detected | 42 % (33–52) | **54 %** (46–63) |
| Rests kept open | 89 % (82–95) | 87 % (82–92) |
| False grasps per minute, sitting idle | 2.6 | 3.1 |

Both trial rows use each person's last two runs. Calibration used their first four, about 8 minutes of EEG. Window accuracy rose from 71 % to 74 %, and improved in 12 of the 16 people.

People differ widely. Before calibration, window accuracy ran from 56 % to 84 %.

**Stricter voting** (14 validation people, before calibration)

| `--votes` | Grasps detected | Rests kept open | False grasps per minute, idle |
|---|---|---|---|
| 2 (default) | 44 % | 86 % | 3.5 |
| 3 | 26 % | 94 % | 2.2 |
| 4 | 11 % | 98 % | 1.2 |

## The signal check on the EPOC X

![Two signal checks](images/signal-check.png)

Two recordings from the headset, scored by the same code as `check`. In the first, closing the eyes changed nothing (0.85×) and the signal was weak at 1.7 µV: poor contact, rejected. In the second, the 8–12 Hz rhythm rose 7.33× at 10 µV: accepted.

## The system

| Checked | How |
|---|---|
| Headset input to valve pins, in one run | EEG sent over Lab Streaming Layer in EmotivPRO's format, through the decoder and serial link, to the ESP32 sketch compiled for the laptop |
| Every finger command, the hold limit, both ESP32 timers | The same compiled sketch |
| Ctrl-C, kill and a closed terminal, mid-grasp | The hand opens each time |
| Signal loss | The hand opens, and a guided session repeats the trial |
| ESP32 build | Compiles for the board at 51 % of flash (Huge APP) |

## Limits

- **These are not live headset results.** The accuracy above comes from a laboratory EEG cap reduced to the EPOC X's 14 positions. Live accuracy with the headset and glove on is what `python -m neuroflexion test` measures: 64 trials, saved to `results/`.
- **False grasps are frequent at rest.** Two to four a minute is too many for everyday use. Calibration does not reduce them.
- **Some of the signal may be eye movement.** The sensors the model relies on most, AF4 and AF3, sit on the forehead. In the public recordings the target appears on one side of the screen, so people may glance at it. FC5 and FC6, nearest the hand area, matter less.
- **The EPOC X has no sensor directly over the hand area** (C3 and C4), which limits any decoder using it.

The included recording, `data/replay/imagined_fist.npz`, is person 20, run 12: one of the 16 unseen people, chosen because it is the clearest of their 48 left/right-fist runs. Expect less from a typical person.

## Regenerate

```bash
pip install -r requirements-train.txt
python -m training.download      # 1.8 GB over the network, 0.5 GB kept
python -m training.prepare       # about 1 GB
python -m training.train_base
python -m training.evaluate      # results/evaluation.json
python -m training.strictness    # results/strictness.json
python -m pytest
```
