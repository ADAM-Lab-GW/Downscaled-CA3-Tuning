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

    groupsPyr = []
    hasSmallGroup = False
    NPyr = 160
    groupSize = 25
    numFullGroups = 6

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

    tmp = NPyr
    while tmp>0:
        if tmp>groupSize:
            gTmp = snn.addGroup(aPyr, bPyr, dPyr, kPyr, CmPyr, vtPyr, vrPyr, vpeakPyr, vminPyr, True, groupSize)
        else:
            # the last group is smaller than the normal group size, so we just append it here
            gTmp = snn.addGroup(aPyr, bPyr, dPyr, kPyr, CmPyr, vtPyr, vrPyr, vpeakPyr, vminPyr, True, tmp)
            hasSmallGroup = True
        tmp -= groupSize
        groupsPyr.append(gTmp)

    # CA3 Basket
    NBas = 7
    k=0.9951729
    a=0.0038461864
    b=9.2642765
    d=-6.0
    Cm=45.0
    vr=-57.506126
    vt=-23.378766
    vmin=-47.555661
    vpeak=18.454934
    gBas = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, False, NBas)

    # CA3 MFA ORDEN
    NMFA = 6
    k=1.3798071345720573
    a=0.007838059793641043
    b=12.933285539772207
    d=0.0
    CM=209.0
    vr=-57.07642357137907
    vt=-39.10204278417623
    vmin=-40.68066488526959
    vpeak=16.31326818877055
    gMFA = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, False, NMFA)

    pPyrPyr = 0.5372    # done k0-21
    pPyrBas = 0.4787    # done k22
    pPyrMFA = 0.4969    # done k23
    pBasPyr = 1.0000    # done
    pBasBas = 0.1320
    pBasMFA = 0.1309
    pMFAPyr = 0.9928    # done
    pMFABas = 0.1827
    pMFAMFA = 0.0513

    tau = 5
    gPyrPyr = 0.5173995675732866
    gPyrBas = 1.062522232421558
    gPyrMFA = 0.8302002338897877
    gBasPyr = 1.2781453591520504
    gBasBas = 1.203832853863781
    gBasMFA = 1.3067772207261443
    gMFAPyr = 0.24086506475688454
    gMFABas = 1.0040242871730214
    gMFAMFA = 0.720870544840695

    ############################################################
    # ----------------------------------------------------------
    # | START OF CONNECTION DEFINITIONS
    # ----------------------------------------------------------
    ############################################################

    # Pyr->Pyr connections
    # first we start with the full group connections that 
    # random connections between groups
    # see code for generating -> https://colab.research.google.com/drive/1bCKm3dLUgZU722mM2HISJcRwwu6RORUO?usp=sharing
    #  with seed of 60
    pyrConnsRandom = [(0, 0), (0, 2), (0, 4), (0, 5), (1, 4), (1, 5), (2, 0), (2, 2), (2, 4), (2, 5), (3, 2), (4, 0), (4, 1), (4, 2), (4, 4), (4, 5), (5, 0), (5, 2), (5, 5), (1, 6), (3, 6), (4, 6), (6, 0), (6, 1), (6, 4)]
    pyrConnDict = {(0, 0):(0,0,0), 
        (0, 2):(1,0,0), 
        (0, 4):(2,0,0), 
        (0, 5):(3,0,0), 
        (1, 4):(4,0,0), 
        (1, 5):(5,0,0), 
        (2, 0):(6,0,0), 
        (2, 2):(7,0,0), 
        (2, 4):(8,0,0), 
        (2, 5):(9,0,0), 
        (3, 2):(10,0,0), 
        (4, 0):(11,0,0), 
        (4, 1):(12,0,0), 
        (4, 2):(13,0,0), 
        (4, 4):(14,0,0), 
        (4, 5):(15,0,0), 
        (5, 0):(16,0,0), 
        (5, 2):(17,0,0), 
        (5, 5):(18,0,0), 

        # 6 is the 10 neuron group, so we can have
        #  more than one conn per kernel
        (1, 6):(19,0,0), 
        (3, 6):(19,0,12), 
        (4, 6):(20,0,0), 
        (6, 0):(21,0,0), 
        (6, 1):(21,12,0), 
        (6, 4):(22,0,0)}


    basicW = 100 # weights will be 100uA
    # check the `processConnectionMatrixHardware` for the
    #  conversion of hardware current to the impulse
    #  note that later in `updateConn` this value from
    #  the processConnection is the increase in conductance
    #  we want the g increase = g, so 
    #  scalingFactor * (current-30) = g
    #  scalingFactor = g / (current-30)
    scalingFactor = gPyrPyr / (basicW - 30)
    currentCutoff = 130

    pyrWeightMatrices = {}
    pyrConns = []
    for (pre,post) in pyrConnDict.keys():
        preN = 25 if pre != 6 else 10
        postN = 25 if post != 6 else 10
        tmpw = np.ones((preN,postN),dtype=int)*basicW
        pyrWeightMatrices[(pre,post)] = tmpw
        kern, xoffset, yoffset = pyrConnDict[(pre,post)]
        
        pyrConns.append(snn.addConn(
            groupsPyr[pre], groupsPyr[post], tmpw, tau=tau, kern=kern, xoffset=xoffset, yoffset=yoffset, 
            currentCutoff=currentCutoff,skipInit=args.skip_init,
            scalingFactor=scalingFactor
        ))


    # pyr -> bas connection (pyr subgroups 0,1,5)
    # this is 3 blocks of connections 25x7, which can all fit in a single kernel
    #  so we will put them on kernel 23
    scalingFactor = gPyrBas / (basicW - 30)
    pyrBasConns = []
    tmpw = np.ones((25,NBas),dtype=int)*basicW

    pyrBasConns.append(snn.addConn(
        groupsPyr[0], gBas, tmpw, tau=tau, kern=23, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    pyrBasConns.append(snn.addConn(
        groupsPyr[1], gBas, tmpw, tau=tau, kern=23, xoffset=0, yoffset=8,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    pyrBasConns.append(snn.addConn(
        groupsPyr[5], gBas, tmpw, tau=tau, kern=23, xoffset=0, yoffset=16,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))

    # pyr -> MFA connection (pyr subgroups 2,3,5)
    # this is 3x6 connections, so we will fit this on a 
    scalingFactor = gPyrMFA / (basicW - 30)
    pyrMFAConns = []
    tmpw = np.ones((25,NBas),dtype=int)*basicW
    pyrMFAConns.append(snn.addConn(
        groupsPyr[2], gMFA, tmpw, tau=tau, kern=24, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    pyrMFAConns.append(snn.addConn(
        groupsPyr[3], gMFA, tmpw, tau=tau, kern=24, xoffset=0, yoffset=8,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    pyrMFAConns.append(snn.addConn(
        groupsPyr[5], gMFA, tmpw, tau=tau, kern=24, xoffset=0, yoffset=16,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))

    # bas -> pyr connection (all pyr subgroups)
    # this is 6 blocks of connections 7x25, which can all fit in a two kernels
    #  and then a 7th block of 7x10 (for the last subgroup of pyr)
    #  so we will put them on kernel 25,26,27
    scalingFactor = gBasPyr / (basicW - 30)
    basPyrConns = []
    tmpw = np.ones((NBas,25),dtype=int)*basicW
    basPyrConns.append(snn.addConn(
        gBas, groupsPyr[0], tmpw, tau=tau, kern=25, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    basPyrConns.append(snn.addConn(
        gBas, groupsPyr[1], tmpw, tau=tau, kern=25, xoffset=8, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    basPyrConns.append(snn.addConn(
        gBas, groupsPyr[2], tmpw, tau=tau, kern=25, xoffset=16, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    basPyrConns.append(snn.addConn(
        gBas, groupsPyr[3], tmpw, tau=tau, kern=26, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    basPyrConns.append(snn.addConn(
        gBas, groupsPyr[4], tmpw, tau=tau, kern=26, xoffset=8, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    basPyrConns.append(snn.addConn(
        gBas, groupsPyr[5], tmpw, tau=tau, kern=26, xoffset=16, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))

    tmpw = np.ones((NBas,10),dtype=int)*basicW
    basPyrConns.append(snn.addConn(
        gBas, groupsPyr[0], tmpw, tau=tau, kern=27, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))

    # MFA -> pyr connection (all pyr subgroups)
    # this is 6 blocks of connections 6x25, which can all fit in a two kernels
    #  and then a 7th block of 6x10 (for the last subgroup of pyr)
    #  so we will put them on kernel 28,29
    scalingFactor = gMFAPyr / (basicW - 30)
    MFAPyrConns = []
    tmpw = np.ones((NMFA, 25),dtype=int)*basicW
    MFAPyrConns.append(snn.addConn(
        gMFA, groupsPyr[0], tmpw, tau=tau, kern=28, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    MFAPyrConns.append(snn.addConn(
        gMFA, groupsPyr[1], tmpw, tau=tau, kern=28, xoffset=6, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    MFAPyrConns.append(snn.addConn(
        gMFA, groupsPyr[2], tmpw, tau=tau, kern=28, xoffset=12, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    MFAPyrConns.append(snn.addConn(
        gMFA, groupsPyr[3], tmpw, tau=tau, kern=28, xoffset=18, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    MFAPyrConns.append(snn.addConn(
        gMFA, groupsPyr[4], tmpw, tau=tau, kern=29, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))
    MFAPyrConns.append(snn.addConn(
        gMFA, groupsPyr[5], tmpw, tau=tau, kern=29, xoffset=6, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))

    tmpw = np.ones((NMFA, 10),dtype=int)*basicW
    MFAPyrConns.append(snn.addConn(
        gMFA, groupsPyr[6], tmpw, tau=tau, kern=29, xoffset=12, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    ))

    # Interneuron connections
    #  we only have 13 interneurons, so they will easily fit on a single 
    #  kernel, and we don't have to worry about whether we have space for
    #  open connections since they entire connection matrix for interneurons
    #  is so small. SO we will use hardcoded connection matrices with 
    #  random open connections

    basBasw = np.array([[0, 0, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0]])*70+30
    scalingFactor = gBasBas / (basicW - 30)
    basBasConn = snn.addConn(
        gBas, gBas, basBasw, tau=tau, kern=31, xoffset=0, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )


    # Bas to MFA Connections:
    basMFAw = np.array([[0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1]])*70+30
    scalingFactor = gBasMFA / (basicW - 30)
    basMFAConn = snn.addConn(
        gBas, gMFA, basMFAw, tau=tau, kern=31, xoffset=10, yoffset=0,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )


    # MFA to Bas Connections:
    MFABasw = np.array([[0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0]])*70+30
    scalingFactor = gMFABas / (basicW - 30)
    MFABasConn = snn.addConn(
        gMFA, gBas, MFABasw, tau=tau, kern=31, xoffset=0, yoffset=10,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )

    # MFA to MFA Connections:
    MFAMFAw = np.array([[0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0]])*70+30
    scalingFactor = gMFAMFA / (basicW - 30)
    MFAMFAConn = snn.addConn(
        gMFA, gMFA, MFAMFAw, tau=tau, kern=31, xoffset=10, yoffset=10,
        currentCutoff=currentCutoff, skipInit=args.skip_init,
        scalingFactor=scalingFactor
    )

    ############################################################
    # ----------------------------------------------------------
    # | END OF CONNECTION DEFINITIONS
    # ----------------------------------------------------------
    ############################################################

    with open(f'{args.datadir}/networkParams.pkl', 'wb') as f:
        pickle.dump(snn.getParams(), f)

    print("READY TO START SIMULATION")
    if not args.skip_break:
        manual_break()
    for i in range(100):
        # because COBA mode rewrites the current at every
        #  time step, we need to set the input current at every timestep
        
        # pyr 'i': 33299.88806363194, 'backI': 72.17118910403664
        # bas 'backI': 80.35856391003264
        # mfa 'backI': 99.34266765943777

        if i < 10:
            # for j in range(6):
            #     groupsPyr[j].addCurrent(np.ones(25)*33299.88806363194)
            groupsPyr[6].addCurrent(np.ones(10)*33299.88806363194)
        else:
            for j in range(6):
                groupsPyr[j].addCurrent(np.ones(25)*72.17118910403664)
            groupsPyr[6].addCurrent(np.ones(10)*72.17118910403664)

        gBas.addCurrent(np.ones(NBas)*80.35856391003264)
        gMFA.addCurrent(np.ones(NMFA)*99.34266765943777)

        snn.updateSNN()
        print(f"{i} {groupsPyr[0].V[0]:0.2f}\t{gBas.V[0]:0.2f}\t{gMFA.V[0]:0.2f}")

        if i % 50 == 0:
            print(f'SAVING PLOTS G{len(snn.groups)} C{len(snn.conns)}')
            groupNum = 0
            for g in snn.groups:
                print(f'generating plot group_{groupNum}')
                g.generateVoltagePlot(filename=f"{args.datadir}/group_{groupNum}", figsize=(10,10))
                groupNum += 1

            connNum = 0
            for c in snn.conns:
                print(f'generating plot conn_{connNum}')
                c.generatePostSynapticCurrentPlot(
                    filename=f"{args.datadir}/conn_{connNum}"
                )
                c.generateVMMPlot(filename=f"{args.datadir}/conn_VMM_{connNum}")
                connNum += 1

            if not args.skip_break:
                manual_break()
