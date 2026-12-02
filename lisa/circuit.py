"""Component arithmetic of the analog LISA circuit (Methods, "Analog implementation and bench validation";
Supplementary Tables 3 and 4).

The single-channel circuit has five parts: a resistive attenuator used only for playback (R1, R2 and the generator's
output resistance), an instrumentation amplifier (AD8429, gain set by R3), a second-order Butterworth high-pass filter
in the unity-gain Sallen-Key topology (two equal capacitors C6 = C7, R4 from the non-inverting input to ground, R5 from
the junction of the two capacitors to the output) followed by an inverting amplifier (R6, R7), a precision full-wave
rectifier, and a passive RC integrator (R14, C_PPS1) read by the converter every 20 ms.

This module gives the corner and quality factor of the high-pass stage for a resistor pair, picks the pair of 1 %
standard resistors (E96 series) for a target corner, and returns the gains, the attenuation, the integrator's time
constant and the converter's full scale and step referred to the electrode. Resistances are in ohms, capacitances in
farads and times in seconds unless a name says otherwise (``_kohm``, ``_uv``).
"""
from __future__ import annotations

import math
from typing import NamedTuple

# Component values of the circuit used in the paper (Supplementary Table 3). R4 and R5 depend on the recording.
HIGHPASS_C = 10e-9            # C6 = C7
ATTENUATOR_R1 = 10.0e3        # series resistor of the playback attenuator
ATTENUATOR_R2 = 10.0          # shunt resistor across the amplifier inputs
GENERATOR_R = 50.0            # output resistance of the waveform generator
AD8429_RG = 60.4              # R3
GAIN_R_IN = 1.00e3            # R6
GAIN_R_FEEDBACK = 200.9e3     # R7 (inverting gain 200.9, nominally 200)
NOMINAL_INVERTING_GAIN = 200.0
RC_R = 100e3                  # R14
RC_C = 1e-6                   # C_PPS1, polypropylene film
ADC_RANGE_V = 3.3             # input range of the converter (VDDA of the NUCLEO-H753ZI)

# Converter of LISA (Methods, Eq. lisa_adc): 12 bits over a fixed full scale referred to the electrode, the converter's
# range divided by the nominal gain of the chain, 3.3 V / (100.34 x 200) = 164.44 uV, used as 164.4 uV.
LISA_BITS = 12
LISA_FULL_SCALE_UV = 164.4

BUTTERWORTH_Q = 1.0 / math.sqrt(2.0)

# IEC 60063 E96 series (1 % tolerance): the 96 mantissas of one decade.
E96 = (100, 102, 105, 107, 110, 113, 115, 118, 121, 124, 127, 130, 133, 137, 140, 143, 147, 150, 154, 158, 162, 165,
       169, 174, 178, 182, 187, 191, 196, 200, 205, 210, 215, 221, 226, 232, 237, 243, 249, 255, 261, 267, 274, 280,
       287, 294, 301, 309, 316, 324, 332, 340, 348, 357, 365, 374, 383, 392, 402, 412, 422, 432, 442, 453, 464, 475,
       487, 499, 511, 523, 536, 549, 562, 576, 590, 604, 619, 634, 649, 665, 681, 698, 715, 732, 750, 768, 787, 806,
       825, 845, 866, 887, 909, 931, 953, 976)


class E96Pair(NamedTuple):
    """High-pass resistor pair: R5 and R4 in kilohms and the corner they give with the two capacitors (Hz)."""

    r5_kohm: float
    r4_kohm: float
    corner_hz: float

    @property
    def q(self) -> float:
        """Quality factor of the stage with two equal capacitors, sqrt(R4 / R5) / 2."""
        return math.sqrt(self.r4_kohm / self.r5_kohm) / 2.0


def e96_kohm() -> tuple:
    """E96 values from 1.00 to 976 kilohms (three decades), ascending."""
    return tuple(sorted(v / 100 * d for d in (1, 10, 100) for v in E96))


def e96_pair(fc: float, C: float = HIGHPASS_C, q_tolerance: float = 0.01) -> E96Pair:
    """E96 resistors R5 and R4 of the unity-gain Sallen-Key high-pass for a corner ``fc`` (Hz) with C6 = C7 = ``C``.

    Every pair of E96 values (1.00 to 976 kilohms) whose quality factor sqrt(R4 / R5) / 2 lies within ``q_tolerance``
    (relative) of the Butterworth value 1/sqrt(2), that is R4 close to 2 R5, is considered, and the pair whose circuit
    corner 1 / (2 pi C sqrt(R4 R5)) is closest to ``fc`` is returned (the first in ascending R5, then R4, on a tie).
    These are the pairs of Supplementary Table 4.
    """
    kohm = e96_kohm()
    best = None
    for a in kohm:                                    # R5
        for b in kohm:                                # R4
            if abs(math.sqrt(b / a) / 2 / BUTTERWORTH_Q - 1) > q_tolerance:
                continue
            f = 1 / (2 * math.pi * C * math.sqrt(a * b) * 1e3)   # resistances in kilohms, hence x 1e3
            if best is None or abs(f - fc) < abs(best[2] - fc):
                best = (a, b, f)
    if best is None:
        raise ValueError(f"no E96 pair within {q_tolerance:g} of the Butterworth quality factor")
    return E96Pair(*best)


def sallen_key_highpass(r4: float, r5: float, c: float = HIGHPASS_C) -> tuple:
    """Corner (Hz) and quality factor of the unity-gain Sallen-Key high-pass with two equal capacitors ``c``.

    H(s) = s^2 / (s^2 + s 2 / (c R4) + 1 / (c^2 R4 R5)), so f0 = 1 / (2 pi c sqrt(R4 R5)) and Q = sqrt(R4 / R5) / 2;
    R4 = 2 R5 gives the Butterworth response (Q = 0.707).
    """
    return 1 / (2 * math.pi * c * math.sqrt(r4 * r5)), math.sqrt(r4 / r5) / 2


def butterworth_resistors(fc: float, c: float = HIGHPASS_C) -> tuple:
    """Exact R5 and R4 (ohms) of the Butterworth stage for a corner ``fc``: R5 = 1 / (2 sqrt(2) pi fc c), R4 = 2 R5."""
    r5 = 1 / (2 * math.sqrt(2) * math.pi * fc * c)
    return r5, 2 * r5


def ad8429_gain(rg: float = AD8429_RG) -> float:
    """Gain of the AD8429 instrumentation amplifier, 1 + 6 kilohm / RG (100.34 with RG = 60.4 ohm)."""
    return 1 + 6.0e3 / rg


def inverting_gain(r_in: float = GAIN_R_IN, r_feedback: float = GAIN_R_FEEDBACK) -> float:
    """Magnitude of the inverting stage's gain, R7 / R6 (the sign is removed by the rectifier)."""
    return r_feedback / r_in


def chain_gain(rg: float = AD8429_RG, r_in: float = GAIN_R_IN, r_feedback: float = GAIN_R_FEEDBACK) -> float:
    """Gain from the electrode to the rectifier input: the amplifier's times the inverting stage's (pass band)."""
    return ad8429_gain(rg) * inverting_gain(r_in, r_feedback)


def attenuation(r1: float = ATTENUATOR_R1, r2: float = ATTENUATOR_R2, r_source: float = GENERATOR_R) -> float:
    """Ratio of the generator's open-circuit voltage to the voltage across R2: (r_source + R1 + R2) / R2 (1006)."""
    return (r_source + r1 + r2) / r2


def rc_time_constant(r: float = RC_R, c: float = RC_C) -> float:
    """Time constant of the RC integrator, tau = R C (0.1 s with 100 kilohm and 1 uF)."""
    return r * c


def rc_corner_hz(tau: float) -> float:
    """-3 dB frequency of the RC integrator, 1 / (2 pi tau) (1.6 Hz at tau = 100 ms)."""
    return 1 / (2 * math.pi * tau)


def full_scale_uv(gain: float, v_range: float = ADC_RANGE_V) -> float:
    """Full scale of the converter referred to the electrode (uV): the converter's input range divided by ``gain``."""
    return v_range / gain * 1e6


def converter_step_uv(full_scale: float = LISA_FULL_SCALE_UV, bits: int = LISA_BITS) -> float:
    """Converter step q = F / (2^B - 1) in uV (Methods, Eq. lisa_adc)."""
    return full_scale / (2 ** bits - 1)
