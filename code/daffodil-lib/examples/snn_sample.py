import argparse
from daffodillib.Board import controller
from daffodillib.SNN import SNN
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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

    snn = SNN(board, vread, vset, vreset, vref, vgate)

    k = 0.7996081098116854
    a = 0.005872238026714838
    b = 24.13225274013547
    d = 13.0
    Cm = 41.0
    vr = -55.361334402524086
    vt = -20.08942170607665
    vmin = -39.35731996644961
    vpeak = 15.093351395499646

    g1 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, True, 5)
    g2 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, True, 5)

    w = np.array(
        [
            [10, 8, 4, 2, 0],
            [0, 2, 2, 2, 10],
            [0, 2, 2, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    currentCutoff = 180  # this will make the 10 pulse weights 'stuck'

    c12 = snn.addConn(
        g1, g2, w, tau=15, kern=1, xoffset=3, yoffset=3, currentCutoff=currentCutoff
    )
    c21 = snn.addConn(
        g2, g1, w, tau=15, kern=2, xoffset=3, yoffset=3, currentCutoff=currentCutoff
    )

    print("BASE CURRENTS")
    print(c12.baseCurrentLevel)
    print(c12.stuckDevices)

    for i in range(100):
        if i % 10 == 0:
            c21.injectCurrent([400, 0, 0, 0, 0])
        print(f"{g1.V[0]}\t{g2.V[1]}")
        snn.updateSNN()

    groupNum = 0
    for g in snn.groups:
        g.generateVoltagePlot(filename=f"group_{groupNum}")
        groupNum += 1

    connNum = 0
    for c in snn.conns:
        c.generatePostSynapticCurrentPlot(filename=f"conn_{connNum}")
        c.generateVMMPlot(filename=f"conn_{connNum}_vmm")
        connNum += 1
