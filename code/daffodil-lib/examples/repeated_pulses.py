import argparse
import daffodillib.outerproduct as outerproduct
import daffodillib.read_array as read_array
from daffodillib.Board import controller

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_pulses", default=5, type=int, help="Total Num Pulses")
    parser.add_argument("--dpot_r", default=12400, type=float, help="DPOT Resistance")
    args = parser.parse_args()

    # setup board
    vgate = 5
    vread = 0.1
    vref = 1.7 + vread
    vset = 1.0
    vreset = 1.0
    dpot_r = args.dpot_r

    board = controller.Daffodil_Sim("ReRAM", numStates=10)
    board.sim_device.dpot_r = dpot_r
    board.set_dac_gain_mode(4093)
    board.set_dac_offset(0)
    Ds = board.invert_dpot_rout(dpot_r)
    board.set_dpot_D(Ds)
    board.set_compliance_control(1)
    board.setrefopamp(board.dac_invertvout(abs(vref)))
    kernel = 0
    board.set_kernel(kernel)

    # pulses
    row_pulse = [0 for i in range(25)]
    row_pulse[0] = -1
    row_pulse[1] = 1

    col_pulse = [0 for i in range(25)]
    col_pulse[0] = -1
    col_pulse[1] = 1

    gAcrossPulses = [[[], []], [[], []]]
    read = read_array.read_kernel(board, kernel, vread, vgate, vref)
    for x in range(2):
        for y in range(2):
            gAcrossPulses[x][y].append(read[x][y])

    for i in range(args.num_pulses):
        print(f"PULSE {i}")
        outerproduct.outer_product(board, vset, vreset, vgate, col_pulse, row_pulse)
        read = read_array.read_kernel(board, kernel, vread, vgate, vref)
        for x in range(2):
            for y in range(2):
                gAcrossPulses[x][y].append(read[x][y])

    print("\ni, g, delta")
    print("SET")
    print(f"0, {gAcrossPulses[1][0][0]}, ")
    for i in range(1, len(gAcrossPulses[1][0])):
        print(
            f"{i}, {gAcrossPulses[1][0][i]}, {gAcrossPulses[1][0][i]-gAcrossPulses[1][0][i-1]}"  # noqa
        )
    print("RESET")
    print(f"0, {gAcrossPulses[0][0][0]}, ")
    for i in range(1, len(gAcrossPulses[0][0])):
        print(
            f"{i}, {gAcrossPulses[0][0][i]}, {gAcrossPulses[0][0][i]-gAcrossPulses[0][0][i-1]}"  # noqa
        )

    print(f"x=-1, y=-1: {gAcrossPulses[0][0]}")
    print(f"x=1, y=1: {gAcrossPulses[1][1]}")
