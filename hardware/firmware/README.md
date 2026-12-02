# Firmware of the converter: NUCLEO-H753ZI

`user_code.c` is the user code of an STM32CubeIDE project (STM32 HAL) for the NUCLEO-H753ZI board. It reads the
output of the LISA bench board (jack J6, the buffered RC integrator) at a fixed rate and sends every reading to the PC.

How it works:

- Timer TIM2 runs at the reading rate (50 Hz) and its update event triggers ADC1 through TRGO.
- ADC1 converts PA3 (input INP15, pin A0 of the Arduino-style connector) at 16 bit. Hardware oversampling averages 16
  conversions per reading and shifts the sum back to 16 bit.
- The end-of-conversion interrupt stores the code, a running reading index and a sync flag in a ring buffer of 64
  readings.
- The main loop empties the ring buffer over USART3, which the NUCLEO routes to the ST-LINK virtual COM port
  (115200 baud, 8N1). Each reading is one text line `index,code,sync`. The voltage at J6 is
  `code * VDDA / 65535`, with VDDA = 3.3 V on the NUCLEO. `sync` is 1 when the optional `SYNC_IN` pin saw a rising
  edge (for example the generator's Sync output) during that reading period.
- Lines that start with `#` are comments: a header at start-up and `# overrun` if the PC falls more than 64 readings
  behind.

`hardware/bench/capture.py` and `hardware/bench/play.py` record this stream.

## Creating the project

The project is generated with STM32CubeMX (inside STM32CubeIDE); only `user_code.c` is distributed.

1. **New project.** File > New > STM32 Project, Board Selector: NUCLEO-H753ZI. Accept the default initialization of
   all peripherals; this configures USART3 on the ST-LINK virtual COM port (handle `huart3`). Peripherals the code does
   not use (Ethernet, USB OTG) can be left disabled.
2. **TIM2.** Clock Source: Internal Clock. Trigger Output (TRGO) Parameters, Trigger Event Selection: Update Event.
   Prescaler (PSC) and Counter Period (ARR) set the rate, f = f_TIM2 / ((PSC + 1) (ARR + 1)), where f_TIM2 is the
   "APB1 Timer clocks" value of the Clock Configuration tab. For 50 Hz: PSC 6399 and ARR 199 at 64 MHz,
   PSC 19999 and ARR 199 at 200 MHz, PSC 23999 and ARR 199 at 240 MHz. For 100 Hz, use ARR 99.
3. **ADC1.** Channel IN15, single-ended (pin PA3). Parameter settings:
   - Resolution 16 bit; Scan Conversion Mode, Continuous Conversion Mode and Discontinuous Conversion Mode disabled;
     End Of Conversion Selection: end of single conversion.
   - Overrun behavior: data overwritten. Conversion Data Management Mode: regular conversion data stored in DR register
     only.
   - Oversampling: enabled, ratio 16, right bit shift 4, Triggered Regular Oversampling: a single trigger for all
     oversampled conversions.
   - External Trigger Conversion Source: Timer 2 Trigger Out event; External Trigger Conversion Edge: rising edge.
   - Rank 1: channel 15, Sampling Time 387.5 cycles (the source is the 1 kOhm and 100 nF network at J6).
   - NVIC Settings: enable the ADC1 and ADC2 global interrupt.
   - Keep the ADC kernel clock within the range CubeMX accepts (an invalid value is shown in red).
4. **SYNC_IN (optional).** Any free GPIO, mode GPIO_EXTI with a rising-edge trigger and a pull-down, User Label
   `SYNC_IN`; enable its EXTI line in the NVIC. Without it the code compiles unchanged (the callback is only built when
   `SYNC_IN_Pin` is defined).
5. **Code.** Generate the code, then paste each block of `user_code.c` into the `USER CODE` section of
   `Core/Src/main.c` named in the block's header (Includes, PV, 0, 2, and 3 inside `while (1)`). Build and flash.

## Wiring

| Bench board | NUCLEO-H753ZI |
|---|---|
| J6 center (ADC) | A0 (PA3) |
| J6 shield | GND |
| J7 pin 4 (GND of the converter side) | GND |
| J7 pin 5 (+3.3 V, supplies only U4) | 3V3 |
| optional: generator Sync output, through 1 kOhm | the `SYNC_IN` pin |

Check the pin names against the NUCLEO-H753ZI user manual (UM2407) or the board's silkscreen before wiring. Look at the
generator's Sync output on an oscilloscope first: its high level must not exceed 3.3 V at the microcontroller pin
(use a divider otherwise, or leave the wire out; the marker bursts of the playback files align the captures without
it). Switch the NUCLEO on (USB) before the ±12 V supply of the board, and off after it.

## Checks

- Open the ST-LINK COM port at 115200 baud: one line per reading, 3000 lines per minute at 50 Hz, indices without
  gaps (`capture.py` reports gaps).
- Input J1 shorted: the code stays at a few millivolts.
- A replayed file moves the readings with the RC integrator; `bench/compare.py` checks them against software LISA.
