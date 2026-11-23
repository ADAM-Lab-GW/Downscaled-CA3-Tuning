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
        "--conn31",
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

    snn = SNN(board, vread, vset, vreset, vref, vgate, isCOBA=True)

    Cm = 366.0
    k = 0.792
    vr = -63.204
    vt = -33.604
    a = 0.00838350334098279
    b = -42.552
    vpeak = 35.861
    vmin = -38.868
    d = 588.0

    g1 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, True, 3, delayMax=10, delayType='Random')
    g2 = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, False, 3, delayMax=10, delayType='Random')
    w = np.array([[40, 90, 140], [140, 90, 40], [140, 90, 40]])

    # example spike times from CARLsim example see link for additional details
    # https://colab.research.google.com/drive/1KL5mEYwTpx78YwfSw6lRt7VLnLDIoGpP?usp=sharing
    # spikeTimes = [  23,   41,   57,   65,   79,   84,   99,  113,  121, 123,  160,  281,
    #         309,  342,  352,  384,  510,  562, 570,  622,  626,  630,  653,
    #         680,  727,  782,  802, 806,  813,  816,  833,  845,  876,  905,
    #         929,  968, 982, 1055, 1075, 1166, 1169, 1255, 1288, 1323,
    #         1326,1358, 1421, 1493, 1523, 1537, 1538, 1541, 1595, 1651,1659,
    #         1695, 1712, 1751, 1761, 1813, 1936, 1945, 1961,1962, 1965, 1968,
    #         1996, 2080, 2104, 2152, 2161, 2163,2183, 2222, 2233, 2267, 2276,
    #         2292, 2316, 2370, 2375,2423, 2443, 2446, 2511, 2526, 2536, 2573,
    #         2579, 2605,2713, 2774, 2790, 2793, 2818, 2832, 2904, 2914,
    #         3015,3023, 3043, 3073, 3076, 3078, 3185, 3215, 3252, 3363,3375,
    #         3405, 3409, 3551, 3701, 3702, 3721, 3729, 3738,3808, 3859, 3871,
    #         3880, 3902, 3918, 3988, 3992, 3998,4008, 4051, 4055, 4127, 4205,
    #         4223, 4252, 4271, 4282,4302, 4308, 4324, 4344, 4413, 4447, 4498,
    #         4501, 4529,4544, 4577, 4601, 4616, 4617, 4659, 4666, 4749,
    #         4762,4783, 4810, 4847, 4941, 5052, 5064, 5082, 5146, 5158,5181,
    #         5217, 5288, 5339, 5342, 5345, 5385, 5394, 5451,5479, 5503, 5511,
    #         5512, 5536, 5542, 5554, 5625, 5664,5691, 5706, 5728, 5792, 5797,
    #         5845, 5878, 5906, 5966,5985, 6076, 6087, 6095, 6132, 6148, 6190,
    #         6206, 6218,6238, 6279, 6282, 6323, 6348, 6350, 6351, 6363,
    #         6368,6403, 6407, 6434, 6464, 6465, 6487, 6613, 6631, 6653,6701,
    #         6721, 6723, 6763, 6770, 6827, 6867, 6935, 6938,6951, 6971, 7000,
    #         7005, 7026, 7040, 7111, 7161, 7215,7232, 7260, 7267, 7304, 7318,
    #         7321, 7361, 7362, 7373,7409, 7423, 7454, 7529, 7556, 7607, 7608,
    #         7614, 7644,7698, 7714, 7756, 7759, 7792, 7809, 7818, 7837,
    #         7842,7867, 7874, 7907, 7929, 7942, 8006, 8031, 8094, 8115,8139,
    #         8144, 8182, 8233, 8246, 8250, 8266, 8343, 8347,8350, 8376, 8386,
    #         8407, 8450, 8484, 8485, 8491, 8501,8539, 8555, 8570, 8637, 8644,
    #         8682, 8684, 8718, 8757,8776, 8897, 8900, 8904, 8937, 8963, 8967,
    #         8988, 8993,9056, 9073, 9081, 9086, 9190, 9226, 9254, 9263,
    #         9346,9353, 9355, 9363, 9364, 9375, 9402, 9412, 9413, 9525,9559,
    #         9563, 9591, 9703, 9750, 9899, 9966, 9979, 9994]
    spikeTimes = [i for i in range(11,100)]
    spikeTimeNeurons = [(t,0) for t in spikeTimes]
    g3 = snn.addSpikeGenGroup(spikeTimeNeurons, True, 1)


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
        scalingFactor=scalingFactor
    )

    w3 = [[100,100,100]]
    c31 = snn.addConn(
        g3,
        g1,
        w3,
        tau=5,
        kern=args.conn31[0],
        xoffset=args.conn31[1],
        yoffset=args.conn31[2],
        currentCutoff=currentCutoff,
        skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )

    actualW = c31.baseCurrentLevel[0,0]
    # note here we can adjust the scaling factor to
    #  optimize this weight for this simulation
    scalingFactor = g / (actualW - 30) * 4
    c31.scalingFactor = scalingFactor

    print("READY TO START SIMULATION")
    if not args.skip_break:
        manual_break()
    for i in range(100):
        snn.updateSNN()
        print(f"{i} {g1.V[0]}\t{g2.V[0]}")

        if i % 10 == 0:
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

        # if snn.spikeCount > 30:
        #     # catch an overactive network
        #     #  especially because this new is only exc
        #     break
