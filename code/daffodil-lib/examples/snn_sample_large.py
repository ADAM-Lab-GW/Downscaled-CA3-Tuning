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

    k=2.5
    a= 0.019
    b= 23.05
    d= 61
    Cm= 87
    vr= -60.52
    vt= -40.38
    vpeak= 37.06
    vmin= -53.63


    #k = 0.7996081098116854
    #a = 0.005872238026714838
    #b = 24.13225274013547
    #d = 13.0
    #Cm = 41.0
    #vr = -55.361334402524086
    #vt = -20.08942170607665
    #vmin = -39.35731996644961
    #vpeak = 15.093351395499646

    g1 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, True, 20)
    g2 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, False, 5)

    currentCutoff = 7e-6  # this will make the 10 pulse weights 'stuck'

    np.random.seed(seed=42)
    g1_g1_w = np.random.randint(low=1, high=8, size=(20,20), dtype=int)
    g2_g2_w = np.random.randint(low=1, high=5, size=(5,5), dtype=int)
    g1_g2_w = np.random.randint(low=1, high=7, size=(20,5), dtype=int)
    g2_g1_w = np.random.randint(low=1, high=5, size=(5,20), dtype=int)
 
    
    indices = np.random.choice(g1_g1_w.size, size=10, replace=False)
    row_indices, col_indices = np.unravel_index(indices, g1_g1_w.shape)
    g1_g1_w[row_indices, col_indices] = 0

    scalingFactor=50

    c11 = snn.addConn(
        g1, g1, g1_g1_w, tau=15, kern=1, xoffset=0, yoffset=0, currentCutoff=currentCutoff, scalingFactor=scalingFactor
    )

    c22 = snn.addConn(
        g2, g2, g2_g2_w, tau=15, kern=1, xoffset=20, yoffset=20, currentCutoff=currentCutoff, scalingFactor=scalingFactor
    )
    c12 = snn.addConn(
        g1, g2, g1_g2_w, tau=15, kern=2, xoffset=0, yoffset=20, currentCutoff=currentCutoff, scalingFactor=scalingFactor
    )
    c21 = snn.addConn(
        g2, g1, g2_g1_w, tau=15, kern=1, xoffset=20, yoffset=0, currentCutoff=currentCutoff, scalingFactor=scalingFactor
    )

    print("BASE CURRENTS")
    print(c12.baseCurrentLevel)
    print(c12.stuckDevices)



    for i in range(5000):
        if i % 5 == 0:
            inputCurrent = np.random.randint(low=150, high=250, size=20, dtype=int)
            indices = np.random.choice(np.arange(inputCurrent.size), replace=False,
                                               size=int(inputCurrent.size * 0.6))
            inputCurrent[indices] = 0

            inhInputCurrent = np.random.randint(low=150, high=250, size=5, dtype=int)
            c21.injectCurrent(inputCurrent)
            c12.injectCurrent(inhInputCurrent)
        print(f"{i}: {g1.V[0]}\t{g2.V[1]}")
        snn.updateSNN()

    groupNum = 0
    for g in snn.groups:
        g.generateVoltagePlot(filename=f"group_{groupNum}", figsize=(10,10))
        groupNum += 1

    connNum = 0
    for c in snn.conns:
        c.generatePostSynapticCurrentPlot(filename=f"conn_{connNum}")
        c.generateVMMPlot(filename=f"conn_{connNum}_vmm")
        connNum += 1
