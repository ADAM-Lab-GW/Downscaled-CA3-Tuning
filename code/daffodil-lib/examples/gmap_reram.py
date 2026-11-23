"""
August 2023
Osama Yousuf
Test script to perform parallel MAC operations
Devices on a given kernel are tuned to one of two G states
Kernel measurements are saved for later processing 
(figuring out optimal layer to kernel mapping as an example)
"""

from daffodillib.Board import controller
import daffodillib.hardware_read_write as hrw
from pathlib import Path
import numpy as np
import time
import daffodillib.parameters as prm

kernels = [0]
NUM_KERNELS = 32
NUM_ROWS = 25
NUM_COLS = 25

vread = 0.3
vgnd = prm.vground
vcol = prm.reset_vcol
vrow = prm.set_vrow
vgate = prm.reset_vgate
vref = prm.vref

board = controller.Daffodil_Phys()
board.set_dac_gain_mode(prm.dac_gain)
board.set_dac_offset(0)
dpot_r = prm.dpot_r
Ds = board.invert_dpot_rout(dpot_r)
board.set_dpot_D(Ds)
board.config_muxes()
board.setrefopamp(board.dac_invertvout(vref))

col_read_code = board.dac_invertvout(abs(vref + vread))
row_code = board.dac_invertvout(abs(vref))
gate_code = board.dac_invertvout(abs(vref + 3.3))
ref_code = board.dac_invertvout(abs(vref))
ground_code = board.dac_invertvout(abs(board.vground))
pulse_len = 50000000

on_states = [False, True]  # True = on, False = off

oncurrent = 70  # 150 #uA
offcurrent = 40  # 40 #uA

data_dir = "data/gmaps_reram"
Path(data_dir).mkdir(parents=True, exist_ok=True)

start = time.time()

for kernel in kernels:
    if kernel in (4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31):
        swfix_en = True

    else:
        swfix_en = False

    reset_G_serial = np.zeros((25, 25))
    set_G_serial = np.zeros((25, 25))

    for on_state in on_states:
        print("=" * 80)
        if on_state:
            state_string = "ON"
            tc = oncurrent
        else:
            state_string = "OFF"
            tc = offcurrent
        print("=" * 80)
        for x in range(NUM_COLS):  # columns
            for y in range(NUM_ROWS):  # rows
                print("\n")
                print("=" * 80)
                print(f"Kernel {kernel}, Column {x}, Row {y}")
                print("=" * 80)
                # Turn ON/OFF device
                voltagelist_sweep, setcurrent, status = hrw.set_target(
                    board,
                    prm,
                    kernel,
                    x,
                    y,
                    vcol,
                    vrow,
                    vgate,
                    tc,
                    form=True,
                    set_current=True,
                    swfix_en=False,
                )
                # Read back device, discarding first read iteration
                current = hrw.read_device(
                    board,
                    kernel,
                    col_read_code,
                    gate_code,
                    x,
                    y,
                    pulse_len,
                    ground_code,
                    ref_code,
                    configure=True,
                )
                conductance = current / vread
                print(
                    f"After {state_string}, current & conductance = ",
                    current,
                    conductance,
                )

                if on_state is False:  # reset
                    reset_G_serial[x, y] = conductance
                else:
                    set_G_serial[x, y] = conductance
                # Sweep or set target current
                time.sleep(1)

        # Skipping parallel from the following, though might need
        #   revisiting if write disturbs happen
        # serial done. now, extract parallel map as well,
        #   this will record write disturbs if any occurred
        if on_state is False:
            np.savetxt(f"{data_dir}/goff_tc{offcurrent}_{kernel}.txt", reset_G_serial)
        else:
            np.savetxt(f"{data_dir}/gon_tc{oncurrent}_{kernel}.txt", set_G_serial)

end = time.time()

print("Full Script Time (s)", end - start)
