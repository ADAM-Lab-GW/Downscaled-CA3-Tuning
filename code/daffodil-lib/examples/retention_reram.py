"""
November 2023
Osama Yousuf
Test script to extract ReRAM device retention properties

Run the script from the main directoy (it needs access to
daffodil-lib/misc/dpots/1304917.txt) so use the following
```
source /usr/local/share/pynq-venv/bin/activate
sudo -E python3 ./examples/retention_reram.py
```

"""

from daffodillib.Board import controller
import daffodillib.hardware_read_write as hrw
import daffodillib.parameters as prm
import numpy as np
import time
from pathlib import Path

kernel, x, y = 9, 0, 0
vread = 0.3
vgnd = prm.vground
vstart = prm.vstart
vcol = prm.reset_vcol
vrow = prm.set_vrow
vgate = prm.reset_vgate
vref = prm.vref

board = controller.Daffodil_Phys()
board.set_dac_gain_mode(prm.dac_gain)
board.set_dac_offset(0)

dpot_r = (
    prm.dpot_r
)  # or each dpot can be individually tuned based on inverting desired resistance
Ds = board.invert_dpot_rout(dpot_r)
board.set_dpot_D(Ds)
board.config_muxes()
board.setrefopamp(board.dac_invertvout(vref))

swfix_en = False

# read average current + conductance
col_read_code = board.dac_invertvout(abs(vstart + vread))
row_code_start = board.dac_invertvout(abs(vstart))
gate_code_end = board.dac_invertvout(abs(vstart + 3.3))
ref_code = board.dac_invertvout(abs(vref))
ground_code = board.dac_invertvout(abs(board.vground))
pulse_len = prm.read_pulse_len

board.set_kernel(kernel, swfix_en=swfix_en)
board.set_compliance_control(1)
board.config_forward_pass()
hrw.init_dacs(ground_code, board, ref_code)

for i in range(board.xdim):
    board.COL_EN_tobe[i] = 0  # the columns are disabled
for i in range(board.ydim):
    board.ROW_EN_tobe[i] = 0  # the rows are disabled

# this is probably wrong, no rows asserted
if (x == 13 or x == 14) and swfix_en:
    board.COL_EN_tobe[14] = 1
    board.COL_EN_tobe[13] = 1
else:
    board.COL_EN_tobe[x] = 1
    board.ROW_EN_tobe[y] = 1

# do continued reads
# read_iterations = 60 * 60 * 2  # 2 hours in seconds
read_iterations = 5
# tcs = [50, 60, 70, 80, 90, 100, 110, 120, 130, 140]
tcs = [60]
write = True
data_dir = "retention_reram"
Path(data_dir).mkdir(parents=True, exist_ok=True)

for tc in tcs:
    start = time.time()
    print("\n")
    print("=" * 80)
    print(f"Kernel {kernel}, Column {x}, Row {y}")
    print("=" * 80)
    print("On/off cycle -", i, "start at time", time.time())
    if write:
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
    print("On/off cycle -", i, "end at time", time.time())
    time.sleep(1)

    data = np.zeros((read_iterations, 2))

    for i in range(read_iterations):
        print("\n")
        print("=" * 80)
        print(f"Kernel {kernel}, Column {x}, Row {y}, Iteration {i}")
        print("=" * 80)

        current = hrw.read_device(
            board,
            kernel,
            col_read_code,
            gate_code_end,
            x,
            y,
            pulse_len,
            ground_code,
            ref_code,
            configure=i == 0,
        )
        print("current:", current, "G:", current / vread)

        data[i] = [i, current]
        time.sleep(1)

    np.savetxt(f"{data_dir}/retention_{kernel}_{x}_{y}_{tc}.txt", data)
