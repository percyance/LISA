# LISA bench board

This folder holds the hardware used to check that LISA can be computed by an analog circuit (Methods, "Analog
implementation and bench validation"; Fig. 5; Supplementary Tables 3 and 4):

| Path | Content |
|---|---|
| `pcb/` | KiCad 10 project of the single-channel board: project, schematic and layout |
| `components.csv` | component values of the circuit as used in the paper (Supplementary Table 3) |
| `make_corner_table.py` | E96 resistors of the high-pass filter for the corner of every recording (Supplementary Table 4) |
| `firmware/` | user code and project settings for the NUCLEO-H753ZI that reads the board |
| `bench/` | bench PC scripts: playback files, generator control, serial capture, comparison with software LISA, whole-session replay |

No recordings, playback files or bench measurements are distributed; the scripts recreate the playback files from
the public recordings.


## The board

The board computes LISA of one channel in continuous time. The common average reference needs every channel, so it is
applied in software before playback; the board then performs the high-pass filter, the full-wave rectifier and the RC
integrator, and the converter of a NUCLEO-H753ZI reads the integrator output.

| Stage | Parts (KiCad designators) | Function |
|---|---|---|
| Playback attenuator (test only) | J1, R1 10.0 kΩ, R2 10.0 Ω, C1 10 nF across R2 | divides the generator's open-circuit voltage by 1006 (with the generator's 50 Ω output), so a signal replayed at 1006 times its recorded amplitude arrives at its original microvolt level |
| Instrumentation amplifier | U1 AD8429, R3 60.4 Ω | gain 1 + 6 kΩ / R3 = 100.3; monitor jack J2 |
| High-pass filter | U2A OPA1612, C6 = C7 = 10 nF, R4 (non-inverting input to ground), R5 (capacitor junction to output) | unity-gain Sallen-Key, 2nd-order: corner 1 / (2π C √(R4 R5)), Q = √(R4 / R5) / 2, Butterworth (Q = 0.707) for R4 = 2 R5; monitor J3 |
| Gain | U2B OPA1612, R6, R7 with Cf1 across it, C8 | inverting gain R7 / R6; C8 couples the stage to the rectifier; monitor J4 |
| Full-wave rectifier | U3 OPA1612, R8-R13 10.0 kΩ matched 0.1 %, D1, D2 1N4148W | output \|x\|; monitor J5 |
| RC integrator | R14 100 kΩ, C_PPS1 1 µF polypropylene, U4 OPA388 | τ = R14 C_PPS1 = 100 ms; U4, a follower supplied with 3.3 V, buffers it and keeps the converter input within 0-3.3 V |
| Converter input | R15 1.00 kΩ, C2 100 nF, J6 | to pin A0 of the NUCLEO-H753ZI |

The monitor jacks J2-J5 are fed through 100 Ω resistors (R16-R19). All jacks are edge-mount SMA. Power enters on the
5-way terminal J7: pin 1 +12 V, pin 2 ground of the bench supply, pin 3 −12 V, pin 4 ground of the NUCLEO, pin 5
+3.3 V from the NUCLEO (it supplies U4 only). Every op-amp has 100 nF and 10 µF decoupling.

### Parts

The schematic carries the value, footprint and manufacturer part number of every part (R7 and Cf1 without a part
number; a bill of materials can be exported from KiCad): 2 OPA1612 and 1 OPA388 op-amps, the AD8429, 2 diodes, 19 resistors (0805; 0.1 % thin film except
the four monitor resistors), 7 + 7 decoupling capacitors, the signal capacitors (C0G, PET and polypropylene film), 6 SMA
jacks and the terminal block J7. The board is 120 × 60 mm, two layers.

The KiCad files show the board as used for the paper:

- the gain stage has R7 = 200.9 kΩ and Cf1 = 6.8 pF (gain −200), as listed in `components.csv`. The board was first
  assembled with R7 = 100 kΩ and Cf1 = 15 pF (gain −100) on the same layout, hence the silkscreen label "x100";
- the high-pass pair in the files is R4 = 45.3 kΩ and R5 = 22.6 kΩ (circuit corner 497 Hz). The corner resistors are
  not fixed parts: they are chosen for each recording from the table below.

## Setting the high-pass corner

LISA's high-pass corner is set for each recording by the spike-tracking SNR (Methods). On the board the corner is set
by R4 and R5 alone, with C6 = C7 = 10 nF:

- R5 = 1 / (2√2 π f_c C) and R4 = 2 R5 give a Butterworth response (Q = 0.707) at f_c;
- with 1 % standard resistors, `lisa.circuit.e96_pair(f_c)` takes, among the pairs of E96 values whose Q lies within
  1 % of 0.707, the pair whose circuit corner 1 / (2π C √(R4 R5)) is closest to f_c.

The table is generated from `config/corners.yaml` by `python hardware/make_corner_table.py --update-readme`:

<!-- corner-table:begin -->
The table is written here by `python hardware/make_corner_table.py --update-readme` from `config/corners.yaml`.
<!-- corner-table:end -->

For a corner that is not in the table: `python -c "from lisa.circuit import e96_pair; print(e96_pair(600))"`.

## Firmware

`firmware/README.md` describes the STM32CubeMX settings of the NUCLEO-H753ZI project (TIM2 trigger at the reading
rate, ADC1 on PA3 at 16 bit with 16-fold oversampling, USART3 on the ST-LINK virtual COM port) and where the blocks of
`firmware/user_code.c` go. The settings given there read at 50 Hz, LISA's read-out rate. The analysis scripts also
accept captures read at 100 Hz (TIM2 period halved; `--reading-hz 100`), which they reduce to 50 Hz.

## Bench setup

- **Generator.** Keysight 33521B (33500B series) with the standard 1 MSa memory: one file holds up to 1,000,000
  points, about 20 s at the playback rate of a 24.4 kHz recording. The output goes to J1. The scripts set the Output
  Load to High Z, so the levels in the files are open-circuit voltages; the board's input divider and the generator's
  50 Ω output then divide them by 1006. A playback file is the recording at 1006 times its amplitude, so the board
  receives the original microvolt signal.
- **Supplies.** A bench supply gives ±12 V on J7 pins 1-3. The NUCLEO's 3V3 and GND go to J7 pins 5 and 4.
- **Converter.** J6 to A0 (PA3) and GND of the NUCLEO; the NUCLEO's USB (ST-LINK) to the PC. Optionally, the
  generator's Sync output to the `SYNC_IN` pin (see `firmware/README.md`).
- **Order.** Switch on the NUCLEO (USB) first, then ±12 V, then the generator output; switch off in reverse.
- **Levels.** The gain from the electrode to the rectifier is about 2 × 10⁴, so the gain stage saturates near its
  supply rails for electrode peaks of about 0.5 mV (about 1 Vpp at the generator), and J6 cannot exceed 3.3 V
  (about 164 µV of LISA at the electrode, the converter's full scale).

## Bench scripts

Requirements on the bench PC: Python 3.10 or later with numpy, scipy, pyserial and pyvisa, plus a VISA library: the
Keysight IO Libraries Suite (USB or LAN) or `pyvisa-py` (LAN, no driver). The scripts import `lisa.circuit`, so
install this repository without its heavy dependencies:

```
pip install numpy scipy pandas pyserial pyvisa pyvisa-py
pip install --no-deps -e .
```

`make_stimulus.py`, `replay_pack.py` and `replay_stitch.py` read the recordings or the feature files: run them where
the full package is installed and `config/paths.yaml` points to the data (see the top-level README). Every script has
`--help`.

### A replayed stretch (Fig. 5c, e, f)

```
# playback file: 12 s of electrode 71 of Monkey I session indy_20160622_01 (machine with the data)
python hardware/bench/make_stimulus.py --dataset monkey_i --session indy_20160622_01 --channel 71 \
    --start-index 55551516 --seconds 12 --out stimuli

# on the bench PC: list the instruments, check the waveform on an oscilloscope, then three recorded plays
python hardware/bench/play.py --list
python hardware/bench/play.py --resource "TCPIP0::<ip>::inst0::INSTR" --arb stimuli/<name>.arb --continuous
python hardware/bench/play.py --resource "TCPIP0::<ip>::inst0::INSTR" --arb stimuli/<name>.arb \
    --port COM5 --out runs/<name>_run1.csv          # likewise run2, run3

# noise at rest: board on, generator connected with its output at 0 V
python hardware/bench/capture.py --port COM5 --seconds 120 --out runs/idle.csv
python hardware/bench/idle_noise.py --captures runs/idle.csv --out bench_results/idle.json

# board against software LISA of the same samples (5 s from 4 s into the data, at 50 Hz)
python hardware/bench/compare.py --stimulus stimuli/<name> --captures runs/<name>_run1.csv runs/<name>_run2.csv \
    runs/<name>_run3.csv --from 4 --seconds 5 --out bench_results/compare_<name>.json
```

`compare.py` aligns each capture to software LISA of the playback file at the board's corner times the board's
nominal gain (no gain or offset fitted), at 1 ms resolution, and reports r, slope, intercept and the residual in the
window, r over the steady part of the data, and the level and noise before the file starts. Give it the fitted R4,
R5 and R7 (`--r4`, `--r5`, `--r7`; defaults 45.3 kΩ, 22.6 kΩ and 200.9 kΩ).

### Whole-session replay (Fig. 5d, g, h)

```
# 1. the session's channels after the common average reference, and the cut into generator files (machine with the data)
python hardware/bench/replay_pack.py --dataset monkey_i --session indy_20160927_06 --out pack/indy_20160927_06

# 2. every channel and file on the board (bench PC; resumes where it stopped)
python hardware/bench/replay_run.py --pack pack/indy_20160927_06 --out runs/indy_20160927_06 \
    --resource "TCPIP0::<ip>::inst0::INSTR" --port COM5 --channels 0-95

# 3. stitch, compare per electrode and write the two feature files (needs the session's lisa_hp511 feature file
#    from scripts/compute_features.py for the window grid)
python hardware/bench/replay_stitch.py --pack pack/indy_20160927_06 --runs runs/indy_20160927_06 \
    --dataset monkey_i --like lisa_hp511 --report bench_results/stitch_report.json

# 4. decode board and software arms with the LSTM and the transformer, five initializations
python scripts/decode.py --dataset monkey_i --session indy_20160927_06 \
    --feature bench_soft_hp497 bench_board_hp497 --decoder lstm transformer          # then --init-seed 1 ... 4
```

The paper's session (441 s, 96 electrodes) needs 28 files per electrode with the standard memory, 2688 plays in all.
