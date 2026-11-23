import argparse
from daffodillib.Board import controller
from daffodillib.SNN import SNN
import numpy as np
import daffodillib.parameters as prm
import pickle
import sys

def manual_break():
    txt = input("DO YOU WANT TO CONTINUE (Y/N)?")
    if txt == "N" or txt == "n":
        sys.exit()

def connection_from_file(snn, preSynGroup, postSynGroup, scalingFactor, w, filePath, tau=5, currentCutoff=400, skipInit=False):
    """Create connections from file

    Args:
        snn (SNN): SNN object to add connections to
        preSynGroup (Group): pre synaptic group
        postSynGroup (Group): post synaptic group
        scalingFactor (float): scaling factor for all connections
        w (float): weight (device target conductance) for each device
        filePath (str): location of data file
        currentCutoff (float): max current for a device (same for all conns)
        skipInit (bool): skip device initialization
    """
    with open(filePath) as f:
        lines = [
            line.strip() for line in f
            if line.strip() and not line.startswith("#")
        ]

    conns = []
    for i in range(0, len(lines), 3):
        kern, xoffset, yoffset = map(int, lines[i].split(","))
        preSynIds  = list(map(int, lines[i+1].split(",")))
        postSynIds = list(map(int, lines[i+2].split(",")))

        preSynMap = [(preSynGroup,i) for i in preSynIds]
        postSynMap = [(postSynGroup,i) for i in postSynIds]

        weights=np.ones((len(preSynMap),len(postSynMap)))*w

        tmpConn = snn.addMultiGroupConn(preSynMap,postSynMap,weights,tau=tau,xoffset=xoffset,yoffset=yoffset,
            kern=kern,currentCutoff=currentCutoff,skipInit=skipInit,scalingFactor=scalingFactor)
        conns.append(tmpConn)
    
    return conns

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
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
    parser.add_argument(
        "--runtime",
        default=5000,
        type=int,
        help="Simulated runtime length (ms)"
    )
    parser.add_argument(
        "--inputdir",
        default='./data/connection',
        type=str,
        help='Input data for connection allocations'
    )
    args = parser.parse_args()

    if not args.skip_break:
        manual_break()

    # setup board
    vgate = 5
    vread = 0.1
    vref = 1.7 + vread
    vset = 1.0
    vreset = 1.0
    dpot_r = prm.dpot_r

    board = controller.Daffodil_Sim("ReRAM", numStates=10)
    board.sim_device.dpot_r = dpot_r
    board.set_dac_gain_mode(4093)
    board.set_dac_offset(0)
    Ds = board.invert_dpot_rout(dpot_r)
    board.set_dpot_D(Ds)
    board.set_compliance_control(1)
    board.setrefopamp(board.dac_invertvout(abs(vref)))

    swfix_en = False

    # vset = 0  # these are only used in sim device
    # vreset = 0  #  There should be some additional handler
    #  so we don't have to pass these when a
    #  phys device is being used

    snn = SNN(board, vread, vset, vreset, vref, vgate, isCOBA=True)

    # Now we define the network
    # CA3 Pyramidal
    kPyr = 0.792
    aPyr = 0.00838350334098279
    bPyr = -42.552
    dPyr = 588.0
    CmPyr = 366.0
    vrPyr = -63.204
    vtPyr = -33.604
    vminPyr = -38.868
    vpeakPyr = 35.861
    NPyr=160
    # kPyr=2.5
    # aPyr= 0.019
    # bPyr= 23.05
    # dPyr= 61
    # CmPyr= 87
    # vrPyr= -60.52
    # vtPyr= -40.38
    # vpeakPyr= 37.06
    # vminPyr= -53.63
    gPyr= snn.addGroup(aPyr, bPyr, dPyr, kPyr, CmPyr, vtPyr, vrPyr, vpeakPyr, vminPyr, True, NPyr, delayMax=1)

    # CA3 Basket
    NBas = 6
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
    NMFA = 12
    k=1.3798071345720573
    a=0.007838059793641043
    b=12.933285539772207
    d=0.0
    Cm=209.0
    vr=-57.07642357137907
    vt=-39.10204278417623
    vmin=-40.68066488526959
    vpeak=16.31326818877055
    gMFA = snn.addGroup(a, b, d, k, Cm, vt, vr, vpeak, vmin, False, NMFA)

    # DEFINE CONNECTIONS
    # ------------------
    allConns = []
    tau = 5
    currentCutoff = 130
    basicW = 10 # weights will be 100uA
    measureError = 1.0  # note that from some large measurement
                        #  across devices, these scripts tend to read
                        #  currents at ~70% of what they were set to
                        #  this may have to do with the dpot resistance
                        #  but I'm not totally sure. While trying to deterimine
                        #  the underlying problem, we can just add a
                        #  measure error factor to compensate  


    # using the ReRAM device with a weight of 10 generates current reads of 4.54215116e-06
    #  various equations (see `processConnectionMatrix`) convert this current to a scaled value of 0.183795948
    # thus the scaling factor will use this as our baseline for the weight of 10, and then we can scale up to 
    #  get the desired conductance increase for each connection type
    # so to get the 100uA we want for the basic weight, we need to scale up by 100uA / 4.54215116e-06 = 22027.5
    # simWeightCurrent = 0.00000454215116
    lowCurrent = 4.54215116e-06
    weightCurrent = 7.57025194e-06
    simWeightCurrent = weightCurrent - lowCurrent

    gPyrPyr = 0.764597147951837 * 1.25
    gPyrBas = 0.924021648044634 * 1.45
    gPyrMFA = 1.652786817198991 * 1.25
    gBasPyr = 2.924044510064065 * 1.45
    gBasBas = 6.065236635247167 * 0.55
    gBasMFA = 2.8580509749320204 * 0.75
    gMFAPyr = 1.5745445949122252 * 1.45
    gMFABas = 3.332425129334942 * 0.55
    gMFAMFA = 2.594492229612837 * 0.75

    # debug testing to reduce number of variables when trying to determine source of error in scaling
    # gPyrPyr = 1.0
    # gPyrBas = 1.0
    # gPyrMFA = 1.0
    # gBasPyr = 1.0
    # gBasBas = 1.0
    # gBasMFA = 1.0
    # gMFAPyr = 1.0
    # gMFABas = 1.0
    # gMFAMFA = 1.0

    # check the `processConnectionMatrixHardware` for the
    #  conversion of hardware current to the impulse
    #  note that later in `updateConn` this value from
    #  the processConnection is the increase in conductance
    #  we want the g increase = g, so 
    #  scalingFactor * (current-30) = g
    #  scalingFactor = g / (current-30)
    filePath = f"{args.inputdir}/Pyramidal_Pyramidal_mapping.csv"
    pyrPyrBonus = 1.0
    scalingFactor = gPyrPyr / (simWeightCurrent) / measureError * pyrPyrBonus
    tmpConns = connection_from_file(snn, gPyr, gPyr, scalingFactor=scalingFactor, w=basicW, filePath=filePath, tau=5, currentCutoff=400, skipInit=args.skip_init)
    allConns.extend(tmpConns)

    filePath = f"{args.inputdir}/Pyramidal_Basket_mapping.csv"
    pyrBasBonus = 1.0
    scalingFactor = gPyrBas / (simWeightCurrent) / measureError * pyrBasBonus
    tmpConns = connection_from_file(snn, gPyr, gBas, scalingFactor=scalingFactor, w=basicW, filePath=filePath, tau=5, currentCutoff=400, skipInit=args.skip_init)
    allConns.extend(tmpConns)
    
    filePath = f"{args.inputdir}/Pyramidal_MFA_ORDEN_mapping.csv"
    pyrMFABonus = 1.0
    scalingFactor = gPyrMFA / (simWeightCurrent) / measureError * pyrMFABonus
    tmpConns = connection_from_file(snn, gPyr, gMFA, scalingFactor=scalingFactor, w=basicW, filePath=filePath, tau=5, currentCutoff=400, skipInit=args.skip_init)
    allConns.extend(tmpConns)
    
    filePath = f"{args.inputdir}/Basket_Pyramidal_mapping.csv"
    basPyrBonus = 1.0
    scalingFactor = gBasPyr / (simWeightCurrent) / measureError * basPyrBonus
    tmpConns = connection_from_file(snn, gBas, gPyr, scalingFactor=scalingFactor, w=basicW, filePath=filePath, tau=6, currentCutoff=400, skipInit=args.skip_init)
    allConns.extend(tmpConns)
    
    filePath = f"{args.inputdir}/MFA_ORDEN_Pyramidal_mapping.csv"
    mfaPyrBonus = 1.0
    scalingFactor = gMFAPyr / (simWeightCurrent) / measureError * mfaPyrBonus
    tmpConns = connection_from_file(snn, gMFA, gPyr, scalingFactor=scalingFactor, w=basicW, filePath=filePath, tau=6, currentCutoff=400, skipInit=args.skip_init)
    allConns.extend(tmpConns)

    # inhibitory connections are all handled by a single connection matrix (for efficiency)
    basBasW = np.load(f'{args.inputdir}/Basket_Basket_matrix.npy') * basicW
    basBasBonus = 1.0
    scalingFactor = gBasBas / (simWeightCurrent) / measureError * basBasBonus
    tmpConn = snn.addConn(gBas,gBas,basBasW,tau=6,xoffset=0,yoffset=0,kern=31,currentCutoff=currentCutoff,skipInit=args.skip_init,scalingFactor=scalingFactor)
    allConns.append(tmpConn)

    basMFAW = np.load(f'{args.inputdir}/Basket_MFA_ORDEN_matrix.npy') * basicW
    basMFABonus = 1.0
    scalingFactor = gBasMFA / (simWeightCurrent) / measureError * basMFABonus
    tmpConn = snn.addConn(gBas,gMFA,basMFAW,tau=6,xoffset=0,yoffset=NMFA,kern=31,currentCutoff=currentCutoff,skipInit=args.skip_init,scalingFactor=scalingFactor)
    allConns.append(tmpConn)

    MFABasW = np.load(f'{args.inputdir}/MFA_ORDEN_Basket_matrix.npy') * basicW
    MFABasBonus = 1.0
    scalingFactor = gMFABas / (simWeightCurrent) / measureError * MFABasBonus
    tmpConn = snn.addConn(gMFA,gBas,MFABasW,tau=6,xoffset=NBas,yoffset=0,kern=31,currentCutoff=currentCutoff,skipInit=args.skip_init,scalingFactor=scalingFactor)
    allConns.append(tmpConn)

    MFAMFAW = np.load(f'{args.inputdir}/MFA_ORDEN_MFA_ORDEN_matrix.npy') * basicW
    MFAMFABonus = 1.0
    scalingFactor = gMFAMFA / (simWeightCurrent) / measureError * MFAMFABonus
    tmpConn = snn.addConn(gMFA,gMFA,MFAMFAW,tau=6,xoffset=NBas,yoffset=NMFA,kern=31,currentCutoff=currentCutoff,skipInit=args.skip_init,scalingFactor=scalingFactor)
    allConns.append(tmpConn)


    # START SIMULATION
    with open(f'{args.datadir}/networkParams.pkl', 'wb') as f:
        pickle.dump(snn.getParams(), f)

    print("READY TO START SIMULATION")
    if not args.skip_break:
        manual_break()

    check_steps = args.runtime
    for i in range(args.runtime):
        # because COBA mode rewrites the current at every
        #  time step, we need to set the input current at every timestep
        
        # pyr 'i': 33299.88806363194, 'backI': 72.17118910403664
        # bas 'backI': 80.35856391003264
        # mfa 'backI': 99.34266765943777
        if i < 10:
            # the first 10 steps need to be at rest, letting the simulation determine
            #  resting VMM values
            snn.updateSNN()
            print(f"time {i} {gPyr.V[0]:0.2f}\t{gBas.V[0]:0.2f}\t{gMFA.V[0]:0.2f}")
            continue

        elif i < 20:
            # set input current to get network started
            inp = np.zeros(NPyr)
            inp[0:16] = 1.0
            gPyr.addCurrent(inp*42190.388292322714)
        else:
            # gPyr.addCurrent(np.random.normal(loc=1.0, scale=0.5, size=NPyr)*72.17118910403664)
            gPyr.addCurrent(np.ones(NPyr)*78.28354376409679)

        # gBas.addCurrent(np.random.normal(loc=0.9, scale=0.1, size=NBas)*80.35856391003264)
        # gMFA.addCurrent(np.random.normal(loc=0.9, scale=0.1, size=NMFA)*99.34266765943777)
        gBas.addCurrent(np.ones(NBas)*13.488465542337336)
        gMFA.addCurrent(np.ones(NMFA)*36.84725669520953)

        snn.updateSNN()
        print(f"time {i} {gPyr.V[0]:0.2f}\t{gBas.V[0]:0.2f}\t{gMFA.V[0]:0.2f}")

        if i % check_steps == check_steps - 1:
            # gPyr.generateVoltagePlot(filename=f"{args.datadir}/group_pyr", figsize=(10,10))
            gBas.generateVoltagePlot(filename=f"{args.datadir}/group_bas", figsize=(10,10))
            gMFA.generateVoltagePlot(filename=f"{args.datadir}/group_MFA", figsize=(10,10))

        if i % check_steps == check_steps - 1:
            print(f'SAVING PLOTS G{len(snn.groups)} C{len(snn.conns)}')
            groupNum = 0
            for g in snn.groups:
                print(f'saving data group_{groupNum}')
                g.saveData(filename=f"{args.datadir}/group_{groupNum}")
                # g.generateVoltagePlot(filename=f"{args.datadir}/group_{groupNum}", figsize=(10,10))
                groupNum += 1

            connNum = 0
            for c in snn.conns:
                print(f'saving data conn_{connNum}')
                c.saveData(filename=f"{args.datadir}/conn_{connNum}")
                # c.generatePostSynapticCurrentPlot(
                #     filename=f"{args.datadir}/conn_{connNum}"
                # )
                # c.generateVMMPlot(filename=f"{args.datadir}/conn_VMM_{connNum}")
                connNum += 1

            if not args.skip_break:
                manual_break()
