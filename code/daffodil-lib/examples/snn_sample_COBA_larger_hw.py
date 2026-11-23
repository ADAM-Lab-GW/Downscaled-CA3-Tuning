import argparse
from daffodillib.Board import controller
from daffodillib.SNN import SNN
import numpy as np
import daffodillib.parameters as prm
import sys
import pickle


def manual_break():
    txt = input("DO YOU WANT TO CONTINUE (Y/N)?")
    if txt == "N" or txt == "n":
        sys.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpot_r", default=12400, type=float, help="DPOT Resistance")
    parser.add_argument("--datadir", default="./data", help="Directory for output data")
    parser.add_argument(
        "--skip_break",
        default=False,
        action="store_true",
        help="Skip manual breakpoints/user confirmations",
    )
    parser.add_argument(
        "--skip_init",
        default=False,
        action="store_true",
        help="Skip hardware conductance set/reset",
    )
    args = parser.parse_args()

    if not args.skip_break:
        manual_break()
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

    vset = 0  # these are only used in sim device
    vreset = 0  #  There should be some additional handler
    #  so we don't have to pass these when a
    #  phys device is being used

    snn = SNN(board, vread, vset, vreset, vref, vgate, isCOBA=True)

    # CA3 Pyramidal
    kPyr=2.5
    aPyr= 0.019
    bPyr= 23.05
    dPyr= 61
    CmPyr= 87
    vrPyr= -60.52
    vtPyr= -40.38
    vpeakPyr= 37.06
    vminPyr= -53.63
    g1_1 = snn.addGroup(aPyr, bPyr, dPyr, kPyr, CmPyr, vtPyr, vrPyr, vpeakPyr, vminPyr, True, 25)
    g1_2 = snn.addGroup(aPyr, bPyr, dPyr, kPyr, CmPyr, vtPyr, vrPyr, vpeakPyr, vminPyr, True, 25)

    # CA3 Basket
    k=0.9951729
    a=0.0038461864
    b=9.2642765
    d=-6.0
    Cm=45.0
    vr=-57.506126
    vt=-23.378766
    vmin=-47.555661
    vpeak=18.454934
    g2 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, False, 10)

    # e->e
    g1_1_g1_1_w = np.random.randint(low=40, high=100, size=(25,25), dtype=int)
    g1_1_g1_2_w = np.random.randint(low=40, high=100, size=(25,25), dtype=int)
    g1_2_g1_1_w = np.random.randint(low=40, high=100, size=(25,25), dtype=int)
    g1_2_g1_2_w = np.random.randint(low=40, high=100, size=(25,25), dtype=int)

    # e->i
    g1_1_g2_w = np.random.randint(low=40, high=100, size=(25,10), dtype=int)
    g1_2_g2_w = np.random.randint(low=40, high=100, size=(25,10), dtype=int)

    # i->e
    g2_g1_1_w = np.random.randint(low=40, high=100, size=(10,25), dtype=int)
    g2_g1_2_w = np.random.randint(low=40, high=100, size=(10,25), dtype=int)

    # i->i
    g2_g2_w = np.random.randint(low=40, high=100, size=(10,10), dtype=int)
 
    # indices = np.random.choice(g1_g1_w.size, size=10, replace=False)
    # row_indices, col_indices = np.unravel_index(indices, g1_g1_w.shape)
    # g1_g1_w[row_indices, col_indices] = 140


    basicW = 100 # weights will be 100uA
    g = 0.5371940030718592
    # check the `processConnectionMatrixHardware` for the
    #  conversion of hardware current to the impulse
    #  note that later in `updateConn` this value from
    #  the processConnection is the increase in conductance
    #  we want the g increase = g, so 
    #  scalingFactor * (current-30) = g
    #  scalingFactor = g / (current-30)
    scalingFactor = g / (basicW - 30)

    currentCutoff = 130

    # e->e, c0-c3
    c11_11 = snn.addConn(
        g1_1, g1_1, g1_1_g1_1_w, tau=15, kern=0, xoffset=0, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )
    c11_12 = snn.addConn(
        g1_1, g1_2, g1_1_g1_2_w, tau=15, kern=1, xoffset=0, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )
    c12_11 = snn.addConn(
        g1_2, g1_1, g1_2_g1_1_w, tau=15, kern=2, xoffset=0, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )
    c12_12 = snn.addConn(
        g1_2, g1_2, g1_2_g1_2_w, tau=15, kern=3, xoffset=0, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )

    # e->i, c4-c5
    c11_2 = snn.addConn(
        g1_1, g2, g1_1_g2_w, tau=15, kern=4, xoffset=0, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )
    c12_2 = snn.addConn(
        g1_2, g2, g1_2_g2_w, tau=15, kern=4, xoffset=0, yoffset=12, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )

    # i->e, c6-c7
    c2_11 = snn.addConn(
        g2, g1_1, g2_g1_1_w, tau=15, kern=5, xoffset=0, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )
    c2_12 = snn.addConn(
        g2, g1_2, g2_g1_2_w, tau=15, kern=5, xoffset=12, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )

    # i->i, c8
    c2_2 = snn.addConn(
        g2, g2, g2_g2_w, tau=15, kern=6, xoffset=0, yoffset=0, 
        currentCutoff=currentCutoff,skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )

    c_count = 0
    for c in snn.conns:
        np.savetxt(f'{args.datadir}/conn_measurement_{c_count}.csv', c.baseCurrentLevel, delimiter=',')
        c_count+=1

    with open(f'{args.datadir}/networkParams.pkl', 'wb') as f:
        pickle.dump(snn.getParams(), f)

    print("READY TO START SIMULATION")
    if not args.skip_break:
        manual_break()
    for i in range(1000):
        # because COBA mode rewrites the current at every
        #  time step, we need to set the input current at every timestep
        if i % 1 == 0:
            eMaxi = 700 if i<15 else 500
            iMaxi = 550 if i<15 else 400
            inputCurrent = np.random.randint(low=300, high=eMaxi, size=25, dtype=int)
            indices = np.random.choice(np.arange(inputCurrent.size), replace=False,
                                               size=int(inputCurrent.size * 0.3))
            inputCurrent[indices] = 0

            inhInputCurrent = np.random.randint(low=250, high=iMaxi, size=10, dtype=int)
            c11_11.injectCurrent(inputCurrent)
            c12_12.injectCurrent(inputCurrent)
            c11_2.injectCurrent(inhInputCurrent)

        snn.updateSNN()
        print(f"{g1_1.V[0]}\t{g2.V[1]}")

        if i % 20 == 0:
            groupNum = 0
            for g in snn.groups:
                g.generateVoltagePlot(filename=f"{args.datadir}/group_{groupNum}", figsize=(10,10))
                groupNum += 1

            connNum = 0
            for c in snn.conns:
                c.generatePostSynapticCurrentPlot(
                    filename=f"{args.datadir}/conn_{connNum}"
                )
                c.generateVMMPlot(filename=f"{args.datadir}/conn_VMM_{connNum}")
                connNum += 1
            if not args.skip_break:
                manual_break()
