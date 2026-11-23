"""
Test script for sweeping IVs over individual devices at increasing gate voltages. 
"""

from daffodillib.Board import controller
import daffodillib.IVcurve as IVcurve
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import time

plot = True  # whether or not to plot results directly

# which devices should be sweeped?
kernels = [6]
cols = [0]
rows = [2]

times = []

# Physical parameters

# NOTE:
# In Daffodil 2, the entire chip is floated between 1.7 V and 5 V.
# We can program Vref from 1.7 V to 5 V to go from 0 V to 3.3 V across the chip,
# while still allowing Vadc to go from 1.7 V to 0 V to sync current.

epsilon = 0.1
vref = 1.7
vstart = 1.7
vend = 3.3 + vref - epsilon
step_mult = 120
vread = 0.3

vgates = [1.7, 2.5, 3.0, 3.5, 4.0, 5.0]

dpot_r = (
    0.2 * 10**3
)  # or each dpot can be individually tuned based on inverting desired resistance


board = controller.Daffodil_Phys()

board.set_dac_gain_mode(4093)
board.set_dac_offset(0)
dac_code_zero = board.dac_invertvout(0)

board.config_muxes()

Ds = board.invert_dpot_rout(dpot_r)
board.set_dpot_D(Ds)

board.setrefopamp(board.dac_invertvout(vref))

for kernel in kernels:
    data_dir = f"./data_k_{kernel}/"
    plot_dir = "./plots/"
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    for x in cols:  # columns
        for y in rows:  # rows
            start = time.time()
            print("\n")
            print("=" * 80)
            print(f"Kernel {kernel}, Column {x}, Row {y}")
            print("=" * 80)
            # sweep IV over selected vgate one-by-one
            if plot:
                plt.figure()
            for i in range(len(vgates)):
                vgate = vgates[i]
                print(f"Running sweep {i}, Vgate={vgate} V")
                voltagelist, currentlist = IVcurve.IVsweep(
                    board, kernel, x, y, vstart, vend, step_mult, vgate, vref
                )
                arr = np.column_stack((voltagelist, currentlist))
                np.savetxt(
                    f"{data_dir}/testIVarray_k_{kernel}_col_{x}_row_{y}_vref_{vref}_vread_{vread}_vgate{vgate}.txt",
                    arr,
                )
                if plot:
                    plt.plot(voltagelist, currentlist, label=f"Vgate={vgate} V")
            if plot:
                plt.legend()
                plt.title(
                    "Daffodil 2/7z045/D2 Transistor Array\n"
                    f"x={x}, y={y}, k={kernel},\n"
                    f"vref={vref}V, vread={vread}V"
                )
                plt.xlabel("Voltage (V)")
                plt.ylabel("Current (uA)")
                plt.savefig(
                    f"{plot_dir}/testIVarray_k_{kernel}_col_{x}_row_{y}_vref_{vref}_vread_{vread}.png"
                )
                plt.close()
            end = time.time()
            times.append(end - start)
            print("Time spent on device:", end - start)

print("Average time spent per device:", np.average(times))
np.savetxt(f"{data_dir}/time.txt", times)
