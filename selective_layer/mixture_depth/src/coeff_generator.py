#!/usr/bin/env python3
# ============================================================================
# Filter Coefficient Generator for SystemVerilog Fixed-Point Implementation
# File: coeff_generator.py
# Description: SciPyを用いてIIRフィルタ係数を計算し、
#              Q2.14固定小数点フォーマットのSystemVerilog parameterとして出力
# ============================================================================

import numpy as np
from scipy import signal
import sys

# Q2.14 フォーマット定数
FRAC_BITS = 14
SCALE = 2 ** FRAC_BITS
COEFF_MIN = -(2 ** 15)       # -32768
COEFF_MAX = (2 ** 15) - 1    # +32767


def float_to_q214(x: float) -> int:
    """浮動小数点係数をQ2.14固定小数点に変換 (飽和クリップ付き)"""
    scaled = int(round(x * SCALE))
    if scaled < COEFF_MIN:
        print(f"  WARNING: Coefficient {x:.6f} underflow, clipped to {COEFF_MIN}")
        return COEFF_MIN
    if scaled > COEFF_MAX:
        print(f"  WARNING: Coefficient {x:.6f} overflow, clipped to {COEFF_MAX}")
        return COEFF_MAX
    return scaled


def coeffs_to_sv_params(b, a, name="FILTER"):
    """係数配列をSystemVerilog parameter形式で出力"""
    # a[0] は常に1.0 (標準化済み)
    # Direct Form II Transposed 用に a[1], a[2] を出力
    print(f"  // {name} coefficients (Q2.14 fixed-point)")
    print(f"  // Numerator:   b = [{', '.join(f'{x:.6f}' for x in b)}]")
    print(f"  // Denominator: a = [{', '.join(f'{x:.6f}' for x in a)}]")
    print()
    print(f"  // b coefficients")
    for i, bi in enumerate(b):
        qval = float_to_q214(bi)
        print(f"  localparam logic signed [15:0] {name}_B{i} = 16'sd{qval};  // {bi:.6f}")
    print()
    print(f"  // a coefficients (a0=1.0 implicit)")
    for i in range(1, len(a)):
        qval = float_to_q214(a[i])
        print(f"  localparam logic signed [15:0] {name}_A{i} = 16'sd{qval};  // {a[i]:.6f}")
    print()


def design_butterworth_lpf2(fc_norm):
    """2次バターワースLPF係数を設計 (fc_norm = fc/fs)"""
    b, a = signal.butter(2, fc_norm, btype='low', analog=False, output='ba')
    return b, a


def design_notch(f0_norm, Q):
    """2次ノッチフィルタ係数を設計 (f0_norm = f0/fs)"""
    b, a = signal.iirnotch(f0_norm, Q)
    return b, a


def design_bandpass(f_low_norm, f_high_norm):
    """2次バンドパスフィルタ係数を設計"""
    b, a = signal.butter(1, [f_low_norm, f_high_norm], btype='band', analog=False, output='ba')
    return b, a


def main():
    print("=" * 70)
    print("  Filter Coefficient Generator for SystemVerilog (Q2.14)")
    print("=" * 70)
    print()

    # ---- 1. Butterworth LPF2: fc = 0.1 * fs ----
    print("[1] Butterworth LPF2 (fc = 0.1 * fs)")
    b, a = design_butterworth_lpf2(0.1)
    coeffs_to_sv_params(b, a, "BW_LPF2_01")

    # ---- 2. Butterworth LPF2: fc = 0.05 * fs ----
    print("[2] Butterworth LPF2 (fc = 0.05 * fs)")
    b, a = design_butterworth_lpf2(0.05)
    coeffs_to_sv_params(b, a, "BW_LPF2_005")

    # ---- 3. Notch: f0 = 0.25 * fs, Q = 10 ----
    print("[3] Notch Filter (f0 = 0.25 * fs, Q = 10)")
    b, a = design_notch(0.25, 10)
    coeffs_to_sv_params(b, a, "NOTCH_025_Q10")

    # ---- 4. Notch: f0 = 0.1 * fs, Q = 5 ----
    print("[4] Notch Filter (f0 = 0.1 * fs, Q = 5)")
    b, a = design_notch(0.1, 5)
    coeffs_to_sv_params(b, a, "NOTCH_01_Q5")

    # ---- 5. Bandpass: 0.05〜0.15 * fs ----
    print("[5] Bandpass Filter (0.05 ~ 0.15 * fs)")
    b, a = design_bandpass(0.05, 0.15)
    coeffs_to_sv_params(b, a, "BP_005_015")

    # ---- 6. EMA alpha values ----
    print("[6] EMA Alpha Values (Q2.14)")
    alphas = [0.01, 0.05, 0.1, 0.2, 0.5, 0.9, 0.98]
    for alpha in alphas:
        qval = float_to_q214(alpha)
        print(f"  localparam logic signed [15:0] EMA_ALPHA_{int(alpha*100):02d} = 16'sd{qval};  // alpha={alpha}")
    print()

    # ---- 7. Complementary filter alpha ----
    print("[7] Complementary Filter Alpha (Q2.14)")
    for alpha in [0.90, 0.95, 0.98, 0.995]:
        qval = float_to_q214(alpha)
        print(f"  localparam logic signed [15:0] COMP_ALPHA_{int(alpha*1000):04d} = 16'sd{qval};  // alpha={alpha}")
    print()

    print("=" * 70)
    print("  Copy the above parameters into your SystemVerilog design.")
    print("=" * 70)


if __name__ == "__main__":
    main()
