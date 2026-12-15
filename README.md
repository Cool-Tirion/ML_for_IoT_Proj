# Federated wrist gesture recognition with Arduino

Recognize left-click and right-click gestures from a wrist-mounted Arduino Nano 33 BLE. The board samples a six-axis IMU at 50 Hz and sends three class probabilities over USB every 100 ms. The desktop monitor displays the predictions without generating mouse clicks.

This repository includes [on-device CNN training and BLE aggregation](hardware/README.md) and a separate NumPy simulation. The two Arduino clients train and evaluate locally. The host averages the full parameter vectors and returns the global model over BLE. The same Arduino hardware can run the real-time inference sketch after training.

## Arduino experiment

Mean window-level macro F1 across the three test participants, with no classification post-processing.

| Training method | Participant 1 | Participant 2 | Participant 3 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Local 1 | 93.15% | 82.36% | 79.28% | 84.93% |
| Local 2 | 67.32% | 93.57% | 93.06% | 84.65% |
| **FedAvg** | **94.86%** | **95.71%** | **95.09%** | **95.22%** |

See the [on-device results](hardware/experiment/test.csv), [BLE training instructions](hardware/README.md) and [board-trained FedAvg checkpoint](hardware/experiment/FedAvg.npz). Run `python -m hardware.audit hardware/experiment` to verify the recorded aggregation and regenerate the board-trained inference sketch under `hardware/experiment/gesture/`. The simulation instructions below use the separate simulation weights in `models/`.

## Computer simulation results

Window-level macro F1 on each participant's test recording, using the class with the highest output probability. Each participant contributes equally to the mean.

| Training method | Participant 1 | Participant 2 | Participant 3 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Local 1 | 93.16% | 82.63% | 79.13% | 84.97% |
| Local 2 | 67.13% | 93.68% | 93.00% | 84.60% |
| **FedAvg** | **94.73%** | **95.82%** | **95.54%** | **95.36%** |

FedAvg improved mean macro F1 by **10.39 percentage points** over Local 1 and **10.76 points** over Local 2. Participant 3 contributed no training or validation examples. On this participant, the gains were 16.41 and 2.54 points, respectively.

These are exploratory results from a single fixed seed and three participants. Earlier experiments informed seed selection and model design using these test recordings. Labels were manually reviewed, including a correction on the third participant's test recording. The results describe these recordings and should be confirmed on newly collected participants before making broader claims.

## Reproduce the experiment

No board is required. Run the following in the repository root with Python 3.12. The reference environment used Python 3.12.7 on 64-bit Windows. The desktop apps also require Tkinter.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py
python export.py --check
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` after creating the environment.

1. `train.py` checks the seven input files against [their SHA-256 digests](data/hashes.json), initializes all models from scratch, and trains the three methods with [the selected configuration](config.json).
2. It writes new checkpoints and CSV files under `output/`. The saved [models](models/) and [results](results/) remain untouched. It checks all parameter arrays with absolute and relative tolerances of 1e-5, and checks metrics to an absolute tolerance of 1e-6.
3. `export.py --check` verifies that the bundled Arduino header matches [the FedAvg checkpoint](models/FedAvg.npz). To deploy a freshly trained model, run `python export.py output/FedAvg.npz` and recompile the gesture sketch. Run `python export.py` to regenerate the reference header.

### Verify the validation search

Run `python train.py --sweep` to evaluate 54 configurations at four checkpoints each. The command checks all 216 rows, verifies the selected configuration, then runs the three training methods. Ranking uses the two validation recordings. See `search()` in [train.py](train.py) for the weighted objective, which rewards macro F1 and event F1 and penalizes interruptions and false positives.

The Windows [Conda environment](environment.yml) pins the original NumPy/MKL builds. To use it, run `conda env create -f environment.yml` and `conda activate gesture-cnn` instead of creating a virtual environment. A clean pip installation used OpenBLAS. The two builds differed in 17 validation rows, with a maximum macro F1 difference of 0.323 percentage points. Both selected the same configuration and passed the final model and test comparisons. The script accepts either complete validation table and prints the matching backend. Other platforms may accumulate different floating-point errors. Use `--no-check` only for exploration. Input checksums remain enforced.

## Try live recognition

Use an Arduino Nano 33 BLE **with the LSM9DS1 sensor**, a USB data cable, and the Arduino IDE or CLI. The tested board package is Arduino Mbed OS Nano Boards 4.6.0 with Arduino_LSM9DS1 1.1.1. Boards with a different IMU require a compatible sensor driver.

1. Open [gesture.ino](firmware/gesture/gesture.ino) in the Arduino IDE. Keep [weights.h](firmware/gesture/weights.h) in the same directory. Select the Nano 33 BLE and its serial port, then upload.
2. Close the IDE serial monitor and any recorder using that port. Run `python apps/monitor.py` or double-click `Monitor.cmd` on Windows.
3. Choose the board and click **Connect**. The first prediction requires 40 samples. The display shows the current class, probabilities, and the last 60 predictions.

| Gesture | Label | Recording key |
| --- | --- | --- |
| Flex the wrist downward and return | LEFT | Hold A |
| Rotate the forearm to the right and return | RIGHT | Hold D |
| Rest, hold a pose, or perform a distractor | NONE | Release both keys |

Use a consistent mounting orientation. The recordings generally show positive X angular velocity at the beginning of LEFT and positive Y at the beginning of RIGHT. Reversing the board changes these signs. Check the sensor axes when adapting the model to a new mounting.

### Arduino CLI alternative

Replace `COM3` with the port reported by `arduino-cli board list`. Uploading a sketch replaces the one currently on the board.

```powershell
arduino-cli core update-index
arduino-cli core install arduino:mbed_nano@4.6.0
arduino-cli lib install "Arduino_LSM9DS1@1.1.1"
arduino-cli board list
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble firmware/gesture
arduino-cli upload -p COM3 --fqbn arduino:mbed_nano:nano33ble firmware/gesture
```

For recording, use `firmware/recorder` in both the compile and upload commands.

## Record another session

1. Upload [recorder.ino](firmware/recorder/recorder.ino). Start `python apps/recorder.py` or `Record.cmd`.
2. Select a port, a participant ID, and a split. Use **Add participant** for another ID. Click **Connect** and wait for **Paused**.
3. Press **Space** to start, pause or resume. Hold the gesture key from movement onset through the return motion. Release it once the gesture finishes. Include pauses, wrist lifts and opposite rotations with both keys released. Switching windows pauses recording.
4. Press **Esc** to save and stop. Files are created under `recordings/<participant>/<split>/`, which Git ignores. Upload the gesture sketch again to resume live recognition.

The recorder preserves board timestamps and starts a new segment after pauses or sampling gaps. The reference experiment uses a single uninterrupted session per file. New sessions are kept separate from the benchmark. For a different dataset, adapt the file mapping, segment handling, event-count checks and checksum manifest in a separate experiment. Keep windows inside one segment and assign whole sessions to splits before extracting windows.

## Data and model

| Participant | Train rows | Validation rows | Test rows |
| --- | ---: | ---: | ---: |
| 1 | 4,486 | 4,429 | 3,388 |
| 2 | 5,025 | 4,346 | 4,649 |
| 3 | — | — | 3,488 |

[Input CSV files](data/) contain `segment`, board time `t_ms`, three accelerometer channels in g, three gyroscope channels in degrees per second, and `label`. The experiment uses recorded samples without synthetic augmentation. The final sample supplies the window label.

- **Features.** Each 800 ms window contains 40 samples. Divide angular rates by 180 and separate their positive and negative magnitudes. Subtract the window mean from each acceleration axis to remove the constant gravity component. Pool adjacent pairs of samples to obtain 20 frames with nine channels each.
- **Network.** A shared pointwise convolution maps nine channels to eight. Flatten the 20 frames, then use dense layers of sizes 160 → 16 → 3. Hidden layers use LeakyReLU with slope 0.1. Softmax outputs LEFT, RIGHT and NONE in that order. The model contains 2,707 float32 parameters.
- **Training.** The seed is 20261233. Each client uses 2,048 evenly spaced real window endpoints, batches of 32 and Adam with a learning rate of 0.003. Each of 16 rounds runs one local epoch per client. FedAvg averages the two parameter sets equally and keeps the Adam moments local. The independent models use the same initialization and training schedule.
- **Loss.** Weighted cross entropy emphasizes right rotation and moving NONE windows. LEFT has weight 1.5 and RIGHT has weight 4. NONE weights range from 1 to 6 depending on motion, negative X travel and distance from a labeled gesture. See `trainset()` for the precise rules.
- **Configuration.** In `config.json`, `kind=1.0xp` selects unit-scale centered acceleration and split angular rates. `length` is the sample count, `k` the pooling width, `hard` the moving-negative weight, `cw` the RIGHT weight, and `smooth` the training regularization coefficient. The selected model uses zero temporal weight regularization.

## Reading the results

- [Test results](results/test.csv) contain one row per model and participant. Window metrics cover every valid endpoint at 20 ms spacing. The confusion matrix uses true labels as rows and predicted labels as columns in LEFT, RIGHT, NONE order. `fp` counts NONE windows classified as gestures, `miss` counts the reverse, and `wrong` counts LEFT/RIGHT swaps. `broken` counts RIGHT gestures with an internal gap and `holes` counts the affected windows.
- [Timing diagnostics](results/phases.csv) replay inference at 100 ms intervals for all five offsets within one hop. The offsets reuse the same recordings. They are not independent trials. `breaks` counts interrupted RIGHT events and `miss` counts entirely missed RIGHT events.
- `edge` is a separate event F1 diagnostic. It counts entries into a gesture class, with at most one hit per labeled gesture per offset. Repeated entries contribute false positives. The live display and the reported window metrics use raw argmax without a confidence threshold, cooldown, or output smoothing.
- `far` indicates a window endpoint more than 200 ms from a labeled gesture. Upward and reverse-motion diagnostics use angular travel as a proxy because distractors have no separate manual labels. Static windows have angular speed below 25 degrees per second throughout and end in NONE.
- The [MKL](results/validation.csv) and [OpenBLAS](results/validation_openblas.csv) tables contain validation summaries. Counts are summed across participants and scores are averaged.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Port unavailable | Close the other app and all serial monitors. Refresh ports after reconnecting USB. |
| No data after connecting | Match the app to its sketch. Both use 115200 baud. Check the USB cable and board selection. |
| IMU error | Verify the physical sensor and Arduino library. |
| Checksum mismatch | Restore the original CSV bytes. Git attributes preserve their line endings. |

Before sharing participant recordings publicly, confirm that you have permission to publish the data. Use anonymous IDs for new recordings.
