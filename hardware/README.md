# Training the wrist CNN on two Arduino boards

The two Nano 33 BLE clients store different participant recordings in flash. Each client computes features, the CNN forward pass, all gradients and Adam updates. The host prepares static data and coordinates the experiment over Bluetooth Low Energy (BLE). The USB connections power the boards and allow programming. No model parameters travel over the serial monitor.

## Prerequisites

Use the Python environment described in the parent README. Install the extra coordinator dependency with `python -m pip install -r hardware/requirements.txt`. The tested setup uses Windows, Python 3.12, an Arduino Mbed OS Nano Boards core (4.6.0), ArduinoBLE (2.1.1) and Arduino_LSM9DS1 (1.1.1). The IMU driver is only needed for live inference. Run all commands from the repository root.

## Generate and flash the training sketches

```powershell
python -m hardware.prepare
arduino-cli board list
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble output/hardware/Client1
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble output/hardware/Client2
arduino-cli upload --fqbn arduino:mbed_nano:nano33ble -p COM3 output/hardware/Client1
arduino-cli upload --fqbn arduino:mbed_nano:nano33ble -p COM5 output/hardware/Client2
```

Check the actual port names before flashing. Close the serial monitor first. These commands replace each board's application. Participant 1 belongs on Client1 and participant 2 on Client2. The sketches embed real recordings, so treat generated builds as participant data.

The generator verifies the reference CSV digests. It packs six raw channels per sample, training endpoints, endpoint labels, loss weights, shared shuffle indices and random initialization into flash. It reads no trained model. Training uses 2,048 windows per client per epoch, 64 minibatches of 32 observations and 16 rounds. The firmware keeps the Adam moments local when accepting a global model. The learning rate is 0.003. The training parameters match the selected configuration in the parent directory.

## Run the experiment

```powershell
python -m hardware.coordinator
```

Both boards advertise automatically as WristFL1 and WristFL2. The host verifies participant IDs, sample counts and the initial CRC. A BLE write characteristic accepts commands and a notification characteristic returns data. Requests carry an operation, a round index and a byte offset. The client sends the full updated parameter vector after each local epoch. This is equivalent to sending a delta from the shared starting point for arithmetic averaging. Each vector contains 2,707 little-endian float32 parameters (10,828 bytes). The host checks CRC-32, averages the two vectors equally and sends the result to both boards. The client stages and checks the incoming vector before committing it.

Each independent run resets weights, counters and optimizer moments to the same initial conditions. The coordinator checks that each client's first epoch exactly reproduces its own first federated update. In independent mode the client retains its own model. The host reads only the first and final independent vectors. Both boards compute local validation confusion matrices after every round. The checkpoint is fixed at round 16.

For each of the three checkpoints, both boards receive the same evaluation weights and score their respective test sessions. Both also score the same participant 3 recording and the host requires identical confusion matrices. The participant 3 data are reserved for evaluation. Each board returns nine unsigned counts for each confusion matrix in LEFT, RIGHT, NONE order. The host calculates macro F1 and accuracy from the counts. It does not send labels, raw signals or gradients during the training session. The underlying recordings were originally collected on the host. This setup demonstrates device-side learning and wireless model exchange, without a privacy guarantee.

## Audit and deploy

Use the run directory printed by the coordinator in place of RUN below.

```powershell
python -m hardware.audit output/hardware/RUN
arduino-cli compile --fqbn arduino:mbed_nano:nano33ble output/hardware/RUN/gesture
arduino-cli upload --fqbn arduino:mbed_nano:nano33ble -p COM3 output/hardware/RUN/gesture
python apps/monitor.py
```

The audit checks client CRCs, all federated averages, the independent final checkpoints and the first local update against a NumPy calculation. It also recomputes classifications on the computer to check for numerical differences. The audit produces a separate inference sketch using the board-trained FedAvg checkpoint. The bundled simulation weights are preserved.

- `validation.jsonl` contains per-round device timings, client model checksums, validation confusion matrices and host wall times. Device times include BLE polling during local training. Wall times include communication and validation.
- `test.csv` contains device test classifications summarized by model and participant. Rows of each matrix are ground truth and columns are predictions.
- `host_replay.csv` and `host_phases.csv` are supplemental computer diagnostics on the board-trained weights. The confusion-count distance is half the sum of absolute cell differences. A zero value indicates the same confusion counts, without proving identical predictions at every timestamp.
- `Client*_`, `Global_` checkpoint prefixes identify intermediate federated vectors. `FedAvg.npz`, `Local1.npz` and `Local2.npz` contain the three final models.
- CRC-32 detects transmission errors. It does not authenticate peers. Operate the demonstration in a controlled environment and keep the boards powered throughout. Restart the run after any device reset.

## Recorded device experiment

The [archived run](experiment/) includes the two client updates and averaged parameters for every federated round, all three final checkpoints, training logs and on-device confusion matrices. Run `python -m hardware.audit hardware/experiment` to verify it. Use the generated `hardware/experiment/gesture/` sketch to deploy the board-trained checkpoint.

One independent validation response had an invalid sample total during the first attempt. The host discarded the incomplete independent run, retained the completed 16-round federated run, and restarted both independent controls from the original random initialization. The coordinator checks row totals against the expected per-class counts and retries inconsistent reports. The first log contains the partial attempt. The combined validation file contains only the completed runs. The test matrices match a separate host replay with the same weights.

The model is fixed at round 16. The reported numbers are single-seed measurements. The original seed and architecture were developed with prior knowledge of the recordings. Participant 3 provided no optimizer updates.
