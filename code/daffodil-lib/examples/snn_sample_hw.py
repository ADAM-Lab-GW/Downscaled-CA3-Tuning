import argparse
from daffodillib.Board import controller
from daffodillib.SNN import SNN
import numpy as np
import daffodillib.parameters as prm
import sys


def manual_break():
    txt = input("DO YOU WANT TO CONTINUE (Y/N)?")
    if txt == "N" or txt == "n":
        sys.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpot_r", default=12400, type=float, help="DPOT Resistance")
    parser.add_argument(
        "--conn12",
        default=[0, 0, 0],
        type=int,
        nargs=3,
        help="Connection location <kernel> <xoffset> <yoffset>",
    )
    parser.add_argument(
        "--conn21",
        default=[1, 0, 0],
        type=int,
        nargs=3,
        help="Connection location <kernel> <xoffset> <yoffset>",
    )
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

    g1 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, True, 3)
    g2 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, False, 3)
    w = np.array([[40, 90, 140], [140, 90, 40], [140, 90, 40]])

    currentCutoff = 200
    c12 = snn.addConn(
        g1,
        g2,
        w,
        tau=15,
        kern=args.conn12[0],
        xoffset=args.conn12[1],
        yoffset=args.conn12[2],
        currentCutoff=currentCutoff,
        skipInit=args.skip_init,
    )
    c21 = snn.addConn(
        g2,
        g1,
        w,
        tau=15,
        kern=args.conn21[0],
        xoffset=args.conn21[1],
        yoffset=args.conn21[2],
        currentCutoff=currentCutoff,
        skipInit=args.skip_init,
    )

    print("READY TO START SIMULATION")
    if not args.skip_break:
        manual_break()
    for i in range(100):
        if i % 10 == 0:
            c21.injectCurrent([400, 350, 0])

        snn.updateSNN()
        print(f"{g1.V[0]}\t{g2.V[1]}")

        if i % 10 == 0 or snn.spikeCount > 30:
            groupNum = 0
            for g in snn.groups:
                g.generateVoltagePlot(filename=f"{args.datadir}/group_{groupNum}")
                groupNum += 1

            connNum = 0
            for c in snn.conns:
                c.generatePostSynapticCurrentPlot(
                    filename=f"{args.datadir}/conn_{connNum}"
                )
                c.generateVMMPlot(filename=f"{args.datadir}/conn_VMM_{connNum}")
                connNum += 1
                c.saveBaseCurrent(filename=f"{args.datadir}/base_cur_{connNum}")

            if not args.skip_break:
                manual_break()

        if snn.spikeCount > 30:
            # catch an overactive network
            #  especially because this new is only exc
            break
