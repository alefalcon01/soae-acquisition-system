#!/usr/bin/env python3
# start_clock.py — habilitamos Si5351 CLK0 para PCM1808 system clock (SCKI)
# Default: 11.2896 MHz for fs=44.1 kHz, 256fs
# Requires: adafruit-circuitpython-si5351, adafruit-blinka

import time
import board
import busio
import adafruit_si5351

FREQ_HZ = 11_289_600  # 11.2896 MHz (256 * 44.1 kHz)


def main():
    i2c = busio.I2C(board.SCL, board.SDA)
    si5351 = adafruit_si5351.SI5351(i2c)

    # Multiply 25 MHz crystal to 800 MHz on PLL A (integer mode for low jitter)
    si5351.pll_a.configure_integer(32)

    # Compute divider N for MultiSynth to hit FREQ_HZ exactly
    div = 800_000_000 / FREQ_HZ
    integer = int(div)
    frac = div - integer
    # Use a modest denominator to avoid huge I2C transactions
    den = 10_000
    num = round(frac * den)

    si5351.clock_0.configure_fractional(si5351.pll_a, integer, num, den)

    # (Optional) maximize drive strength if you need a stronger SCKI swing
    # 0:2mA, 1:4mA, 2:6mA, 3:8mA
    try:
        # Register 0x16 controls CLK0 drive strength in the Adafruit lib backend
        CLK0_CONTROL = 0x16
        DRIVE_8MA = 0x03
        buf = bytearray(1)
        si5351.i2c_device.write_then_readinto(bytes([CLK0_CONTROL]), buf)
        reg_val = (buf[0] & 0xFC) | DRIVE_8MA
        si5351.i2c_device.write(bytes([CLK0_CONTROL, reg_val]))
    except Exception:
        pass  # Not critical; continue with default drive strength

    si5351.clock_0.enabled = True
    si5351.outputs_enabled = True

    print("Si5351: CLK0 running at ~{:.6f} MHz. Press Ctrl+C to stop.".format(FREQ_HZ/1e6))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        si5351.clock_0.enabled = False
        si5351.outputs_enabled = False
        print("Si5351: clock stopped.")


if __name__ == "__main__":
    main()
