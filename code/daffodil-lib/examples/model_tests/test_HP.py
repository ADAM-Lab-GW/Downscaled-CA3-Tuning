import argparse
import daffodillib.outerproduct as outerproduct
import daffodillib.read_array as read_array
from daffodillib.Board import controller

import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_pulses", default=5, type=int, help="Total Num Pulses")
    parser.add_argument("--dpot_r", default=12400, type=float, help="DPOT Resistance")
    args = parser.parse_args()

    # setup board
    vgate = 5
    vread = 0.1
    # vref = 1.7 + vread # ReRAM
    vref = 1.7 + vread  # HP
    # vset = 1.0
    # vreset = 1.0
    vset = 2.0
    vreset = 2.0
    dpot_r = args.dpot_r
    resetG = 30
    setG = 200
    D = 1
    mu = 1
    pulseT = 10.0

    board = controller.Daffodil_Sim(
        "HP", resetG=resetG, setG=setG, D=D, mu=mu, pulseT=pulseT
    )
    board.sim_device.dpot_r = dpot_r
    board.set_dac_gain_mode(4093)
    board.set_dac_offset(0)
    Ds = board.invert_dpot_rout(dpot_r)
    board.set_dpot_D(Ds)
    board.set_compliance_control(1)
    board.setrefopamp(board.dac_invertvout(abs(vref)))

    # use this addressing convention - cleaner
    # at kernel, we want to read the block starting at
    #  (col, row) = (xoffset, yoffset) ending at
    #  (col, row) = (xoffset + weight_shape[0], yoffset + weight_shape[1])

    kernel = 0
    xoffset = 0
    yoffset = 0
    weight_shape = [2, 2]

    board.set_kernel(kernel)

    gAcrossPulses = np.zeros((args.num_pulses + 1, 2, board.xdim, board.ydim))
    read = read_array.read_kernel(
        board,
        kernel,
        vread,
        vgate,
        vref,
        xoffset=xoffset,
        yoffset=yoffset,
        weight_shape=weight_shape,
    )  # passing offsets and weight shapes ensures we only read relevant devices

    gAcrossPulses[:, :] = read  # initial read; before any outer product operations

    # SET the device
    for i in range(args.num_pulses):
        col_pulse = [
            1 if x in range(xoffset, xoffset + weight_shape[0]) else 0
            for x in range(25)
        ]
        row_pulse = [
            1 if y in range(yoffset, yoffset + weight_shape[1]) else 0
            for y in range(25)
        ]

        print(f"PULSE {i}")
        outerproduct.outer_product(board, vset, vreset, vgate, col_pulse, row_pulse)
        read = read_array.read_kernel(
            board,
            kernel,
            vread,
            vgate,
            vref,
            xoffset=xoffset,
            yoffset=yoffset,
            weight_shape=weight_shape,
        )

        gAcrossPulses[i + 1, 0, :, :] = read

    # RESET the device
    gAcrossPulses[0, 1] = read  # set the init reset g to the final set g
    for i in range(args.num_pulses):
        col_pulse = [
            1 if x in range(xoffset, xoffset + weight_shape[0]) else 0
            for x in range(25)
        ]
        row_pulse = [
            -1 if y in range(yoffset, yoffset + weight_shape[1]) else 0
            for y in range(25)
        ]

        print(f"PULSE {i}")
        outerproduct.outer_product(board, vset, vreset, vgate, col_pulse, row_pulse)
        read = read_array.read_kernel(
            board,
            kernel,
            vread,
            vgate,
            vref,
            xoffset=xoffset,
            yoffset=yoffset,
            weight_shape=weight_shape,
        )

        gAcrossPulses[i + 1, 1, :, :] = read

    # for x in range(xoffset, xoffset + weight_shape[0]):
    #    for y in range(yoffset, yoffset + weight_shape[1]):
    x = 0
    y = 0
    plt.figure()
    plt.plot(
        range(args.num_pulses + 1), gAcrossPulses[:, 0, x, y], label="SET"
    )  # plot G trajectory of device (kernel, x, y) across pulses
    plt.plot(
        range(args.num_pulses + 1), gAcrossPulses[:, 1, x, y], label="RESET"
    )  # plot G trajectory of device (kernel, x, y) across pulses
    plt.title("HP Pulse Test")
    plt.xlabel("# Pulses")
    plt.ylabel("G")
    plt.legend()
    plt.tight_layout()
    plt.savefig("HP.png")
