import pandas as pd
from typing import Dict, Tuple, Any
import random

def getDGFromCSV(csv_path: str):
    """
    Load DG model config from a CSV and return (groupInfo, connInfo, firingRates)
    matching the structure of your existing getDGFullScale() function.

    Returns
    -------
    groupInfo : Dict[int, Dict[str, Any]]
        {groupNo: {
            'nType','ei','pop','stimSize','stimTime','i','backI',
            'k','a','b','d','C','Vr','Vt','Vmin','Vpeak'
        }}
    connInfo : Dict[Tuple[int,int], Dict[str, Any]]
        {(pre, post): {
            'g','cond','delay','prob','range_low','range_med','range_high'
        }}
    firingRates : Dict[int, float]
        Hard-coded firing rates.
    """
    df = pd.read_csv(csv_path)

    # Find the marker signaling the end of neuron parameter rows.
    split_idx = df.index[df.iloc[:,0].astype(str).str.contains("#### End of neurons", na=False)]
    if len(split_idx) == 0:
        raise ValueError("Could not find '#### End of neurons' marker in the CSV.")
    split = int(split_idx[0])

    # ---------------------------
    # Neuron groups (above split)
    # ---------------------------
    neurons = df.loc[:split-1].copy()
    neurons = neurons[neurons['Neuron groupNo'].notna()].copy()

    groupInfo: Dict[int, Dict[str, Any]] = {}
    for _, row in neurons.iterrows():
        gid = int(row['Neuron groupNo'])
        groupInfo[gid] = {
            'nType': str(row['Neuron Type']).strip(),
            'ei': str(row['E/I']).strip(),
            'pop': int(row['Population Size']),
            'stimSize': int(row['stim group size']),
            'stimTime': float(row['stim time']),
            'i': float(row['//input current']),
            'backI': float(row['background current']),
            'k': float(row['Izh k']),
            'a': float(row['Izh a']),
            'b': float(row['Izh b']),
            'd': float(row['Izh d']),
            'C': float(row['Izh C']),
            'Vr': float(row['Izh Vr']),
            'Vt': float(row['Izh Vt']),
            'Vmin': float(row['Izh Vmin']),
            'Vpeak': float(row['Izh Vpeak']),
        }

    # ---------------------------
    # Connections (below split)
    # ---------------------------
    # The row right after the marker contains the connection "header" labels.
    header_row = df.loc[split+1]
    renamed_cols = []
    for col in df.columns:
        if pd.isna(header_row[col]):
            renamed_cols.append(col)
        else:
            renamed_cols.append(str(header_row[col]).strip())

    # The actual connection rows start after that header row
    raw_conn = df.loc[split+2:].copy()
    raw_conn.columns = renamed_cols

    # Keep only rows with both pre and post defined
    required_cols = [
        '//Presynaptic Neuron Type',
        'Postsynaptic Neuron Type',
        'g',
        'delay',
        'Connection Probability'
    ]
    for c in required_cols:
        if c not in raw_conn.columns:
            raise ValueError(f"Expected connection column '{c}' not found in CSV.")

    conn_df = raw_conn[required_cols].dropna(
        subset=['//Presynaptic Neuron Type','Postsynaptic Neuron Type']
    )

    connInfo: Dict[Tuple[int,int], Dict[str, Any]] = {}
    for _, row in conn_df.iterrows():
        try:
            pre = int(row['//Presynaptic Neuron Type'])
            post = int(row['Postsynaptic Neuron Type'])
        except Exception:
            continue
        connInfo[(pre, post)] = {
            'g': float(row['g']),
            'cond': round(float(row['g']),2),             # CSV doesn't include 'cond' → default
            'delay': int(row['delay']),
            'prob': float(row['Connection Probability']),
            'range_low': 0.0,        # defaults to match your existing function
            'range_med': 1.0,
            'range_high': 2.0,
        }

    # ---------------------------
    # Hard-coded firing rates
    # ---------------------------
    firingRates = {
        0: 0.4,    # granule
        1: 24.5,   # basket
        2: 24.1,   # axo-axonic
        3: 4.4,    # hicap
        4: 20.2,   # hipp
        5: 1.6,    # mopp
        6: 0.84,   # mossy
        7: 0.5,    # semilunar granule
        8: 7.15,   # TML
    }

    return groupInfo, connInfo, firingRates


def getDGFullScale():
    """Get the parameters needed for creating a config file for the
    full scale DG model based on Hippocampome. 
    """
    groupInfo = {}

    """
    groupInfo is 2 layer dictionary of all neuron parameters and should have all of the
        following keys within each group

        nType - name of neuron
        ei - whether the neuron is excitatory (e) or inhibitory (i)
        pop - the population size of that group
        stimSize - number of neurons in group that receive input current
        stimTime - the duration of that input current
        i - the input current amplitude
        k,a,b,C,d,Vr,Vt,Vmin,Vpeak - 9 param IZ model
    """

    groupInfo[0] = {'nType':'Granule',
                    'ei':'e',
                    #'pop':962200,
                    'pop': 394502,
                    'stimSize':0,
                    'stimTime':0,
                    'i':0.0,
                    'backI':561.5714260175466,
                    'k':1.1710147017775439,
                    'a':0.005856051329217439,
                    'b':6.556103776407099,
                    'd':74.0,
                    'C':168.0,
                    'Vr':-75.35527708943673,
                    'Vt':-53.78028240839604,
                    'Vmin':-55.52258655339298,
                    'Vpeak':13.752051838614378}
    
    groupInfo[1] = {'nType':'Basket',
                'ei':'i',
                #'pop':1612,
                'pop': 661,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':-149.5471727820074,
                'k':0.812590386,
                'a':0.097076563,
                'b':1.894192258,
                'd':-553,
                'C':208,
                'Vr':-61.01667831,
                'Vt':-37.8353069,
                'Vmin':-36.23009115,
                'Vpeak':14.0797379}
    
    groupInfo[2] = {'nType':'Axo-axonic',
                'ei':'i',
                #'pop':235,
                'pop': 96,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':121.53990884328479,
                'k':1.523974163,
                'a':0.048883614,
                'b':12.27398392,
                'd':-6,
                'C':77,
                'Vr':-65.25234734,
                'Vt':-54.34856581,
                'Vmin':-64.4724901,
                'Vpeak':5.067137131}
    groupInfo[3] = {'nType':'HICAP',
                'ei':'i',
                # 'pop':833,
                'pop': 342,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':-91.622465651764265,
                'k':0.50323683,
                'a':0.038811374,
                'b':-1.6152531,
                'd':49,
                'C':61,
                'Vr':-61.277145,
                'Vt':-35.355354,
                'Vmin':-60.7653,
                'Vpeak':38.78533}
    groupInfo[4] = {'nType':'HIPP',
                'ei':'i',
                # 'pop':6006,
                'pop': 2462,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':-274,
                'k':1.283310257,
                'a':0.006380991,
                'b':57.94103813,
                'd':-58,
                'C':74,
                'Vr':-59.00604071,
                'Vt':-50.53342176,
                'Vmin':-56.97945473,
                'Vpeak':0.570642811}
    groupInfo[5] = {'nType':'MOPP',
                'ei':'i',
                # 'pop':377,
                'pop': 155,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':559.8941371276252,
                'k':0.666400703,
                'a':0.001735896,
                'b':-32.42387517,
                'd':163,
                'C':250,
                'Vr':-74.67395524,
                'Vt':-6.829340553,
                'Vmin':-42.93010415,
                'Vpeak':17.02761095}
    groupInfo[6] = {'nType':'Mossy',
                'ei':'e',
                # 'pop':25573,
                'pop': 10485,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':265.8133162378316,
                'k':1.49950885,
                'a':0.00375903,
                'b':-20.84441642,
                'd':117,
                'C':258,
                'Vr':-63.67295495,
                'Vt':-37.11298414,
                'Vmin':-47.98090964,
                'Vpeak':28.29136632}
    
    groupInfo[7] = {'nType':'Semilunar Granule',
                'ei':'e',
                # 'pop':163633,
                'pop': 67090,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':289.3415305470396,
                'k':0.943556481,
                'a':0.0004,
                'b':-77.48643496,
                'd':182,
                'C':910,
                'Vr':-78.37613397,
                'Vt':-58.40275867,
                'Vmin':-62.90416345,
                'Vpeak':2.611505375}
    
    groupInfo[8] = {'nType':'Total Molecular Layer',
                'ei':'e',
                # 'pop':7989,
                'pop': 3275,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.06272392056767728,
                'k':0.651391513,
                'a':0.008315125,
                'b':-10.11828377,
                'd':196,
                'C':149,
                'Vr':-54.94449998,
                'Vt':-36.49636549,
                'Vmin':-33.74678619,
                'Vpeak':-30.48553587}
    connInfo = {} # (preGroup,postGroup)->(g,probConn)
    # connInfo[(,)]={'g':,'cond':,'delay':,'prob':,'range_low':,'range_med':,'range_high':}

        # DG Axo-axonic             -> 2
        # DG Basket                 -> 1    
        # DG Granule                -> 0    
        # DG HICAP                  -> 3
        # DG HIPP                   -> 4
        # DG MOPP                   -> 5
        # DG Mossy                  -> 6
        # DG Semilunar Granule      -> 7
        # DG Total Molecular Layer  -> 8

    connInfo[(7,0)]={'g':1.768985735,'cond':1.7,'delay':1,'prob':0.000246348,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,0)]={'g':2.394273388,'cond':2.0,'delay':1,'prob':0.002373905,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(1,0)]={'g':2.450937388235295,'cond':2.0,'delay':1,'prob':0.006432695,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(3,0)]={'g':1.219865412,'cond':1.0,'delay':1,'prob':0.001757862,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(5,0)]={'g':1.618626321,'cond':1.5,'delay':1,'prob':0.003393745,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,0)]={'g':2.002001302,'cond':2.0,'delay':1,'prob':0.005951544,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(7,7)]={'g':1.671338318,'cond':1.6,'delay':1,'prob':0.000279013,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,7)]={'g':1.862395007,'cond':1.8,'delay':1,'prob':0.002165961,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(5,7)]={'g':1.222431299,'cond':1.2,'delay':1,'prob':0.003670788,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(3,7)]={'g':0.913210289,'cond':0.9,'delay':1,'prob':0.001794499,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,7)]={'g':1.641654852,'cond':1.6,'delay':1,'prob':0.006540946,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(0,6)]={'g':1.713023104,'cond':1.7,'delay':1,'prob':0.007770709,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(7,6)]={'g':1.815994999,'cond':1.8,'delay':1,'prob':0.005809991,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,6)]={'g':2.067500893,'cond':2.0,'delay':1,'prob':0.012170244,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(2,6)]={'g':2.800891905,'cond':2.8,'delay':1,'prob':0.006432695,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(2,0)]={'g':3.993398634,'cond':3.8,'delay':1,'prob':0.0064326945260721,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(7,2)]={'g':1.722861696,'cond':1.7,'delay':1,'prob':0.004204148,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,2)]={'g':2.068097096,'cond':2.0,'delay':1,'prob':0.013246152,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(1,2)]={'g':1.868477305,'cond':1.8,'delay':1,'prob':0.004404705,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(5,2)]={'g':1.291456158,'cond':1.2,'delay':1,'prob':0.003911174,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(3,2)]={'g':0.91253804,'cond':0.9,'delay':1,'prob':0.001868399,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,2)]={'g':1.676923503,'cond':1.6,'delay':1,'prob':0.007242794,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(0,2)]={'g':1.58930527,'cond':1.5,'delay':1,'prob':0.003907183,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(0,1)]={'g':1.457495181,'cond':1.4,'delay':1,'prob':0.003459956,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(7,1)]={'g':1.685882062,'cond':1.6,'delay':1,'prob':0.003812232,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,1)]={'g':1.995595549,'cond':1.9,'delay':1,'prob':0.011742121,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(1,1)]={'g':1.981409966,'cond':1.9,'delay':1,'prob':0.004404705,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(5,1)]={'g':1.390568768,'cond':1.3,'delay':1,'prob':0.003103149,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(3,1)]={'g':0.958293012,'cond':0.9,'delay':1,'prob':0.001591159,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,1)]={'g':1.709173331,'cond':1.7,'delay':1,'prob':0.00609262,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(5,5)]={'g':1.651985676,'cond':1.6,'delay':1,'prob':0.00552888,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,5)]={'g':1.284482986,'cond':1.2,'delay':1,'prob':0.002789829,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(0,3)]={'g':1.260558278,'cond':1.3,'delay':1,'prob':0.003335366,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(7,3)]={'g':1.370400147,'cond':1.3,'delay':1,'prob':0.004226802,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,3)]={'g':1.41984146,'cond':1.4,'delay':1,'prob':0.011106606,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(1,3)]={'g':1.399481217,'cond':1.4,'delay':1,'prob':0.004404705,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(5,3)]={'g':0.893689652,'cond':0.9,'delay':1,'prob':0.002854926,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(3,3)]={'g':0.496310914,'cond':0.5,'delay':1,'prob':0.001872593,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,3)]={'g':1.151341925,'cond':1.1,'delay':1,'prob':0.004708125,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(0,4)]={'g':1.304728983,'cond':1.3,'delay':1,'prob':0.005945747,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(7,4)]={'g':1.421042027,'cond':1.4,'delay':1,'prob':0.003701581,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,4)]={'g':1.376196902,'cond':1.3,'delay':1,'prob':0.0099277,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(1,4)]={'g':1.407775522,'cond':1.4,'delay':1,'prob':0.004404705,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(8,0)]={'g':2.216534734,'cond':2.2,'delay':1,'prob':0.004664759,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,7)]={'g':1.669114074,'cond':1.6,'delay':1,'prob':0.004957027,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,5)]={'g':1.678251949,'cond':1.6,'delay':1,'prob':0.00160359,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,6)]={'g':1.780061787,'cond':1.7,'delay':1,'prob':0.005693639,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,3)]={'g':1.128587417,'cond':1.12,'delay':1,'prob':0.006768558,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,4)]={'g':1.285416879,'cond':1.28,'delay':1,'prob':0.011390375,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,2)]={'g':1.583120987,'cond':1.6,'delay':1,'prob':0.007474264,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,1)]={'g':1.588094345,'cond':1.6,'delay':1,'prob':0.006157387,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(8,8)]={'g':1.414372325,'cond':1.4,'delay':1,'prob':0.006405827,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    connInfo[(1,8)]={'g':1.929368128,'cond':1.9,'delay':1,'prob':0.004404705,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(0,8)]={'g':1.539720283,'cond':1.5,'delay':1,'prob':0.00421952,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(3,8)]={'g':0.915382929,'cond':0.9,'delay':1,'prob':0.001352956,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,8)]={'g':1.66550801,'cond':1.67,'delay':1,'prob':0.00322759,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(5,8)]={'g':1.240720155,'cond':1.24,'delay':1,'prob':0.002344696,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,8)]={'g':1.851228744,'cond':1.85,'delay':1,'prob':0.011572751,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(7,8)]={'g':1.644691263,'cond':1.64,'delay':1,'prob':0.002667523,'range_low':0.0,'range_med':1.0,'range_high':2.0}


        # DG Axo-axonic         -> 2
        # DG Basket             -> 1    
        # DG Granule            -> 0    
        # DG HICAP              -> 3
        # DG HIPP               -> 4
        # DG MOPP               -> 5
        # DG Mossy              -> 6
        # DG Semilunar Granule  -> 7
        # DG Total Molecular Layer  -> 8
    
    firingRates = {}
    firingRates[0] = 0.4    # granule
    firingRates[1] = 24.5   # basket
    firingRates[2] = 24.1   # axo-axonic
    firingRates[3] = 4.4    # hicap
    firingRates[4] = 20.2   # hipp
    firingRates[5] = 1.6    # mopp
    firingRates[6] = 0.84   # Mossy
    firingRates[7] = 0.5    # semilunar granule
    firingRates[8] = 7.15   # TML

    return groupInfo, connInfo, firingRates
def getCA3FullScale():
    """Get the parameters needed for creating a config file for the
    full scale CA3 model based on Kopsick et al. 
    """
    groupInfo = {}

    """
    groupInfo is 2 layer dictionary of all neuron parameters and should have all of the
        following keys within each group

        nType - name of neuron
        ei - whether the neuron is excitatory (e) or inhibitory (i)
        pop - the population size of that group
        stimSize - number of neurons in group that receive input current
        stimTime - the duration of that input current
        i - the input current amplitude
        k,a,b,C,d,Vr,Vt,Vmin,Vpeak - 9 param IZ model
    """

    groupInfo[0] = {'nType':'Pyramidal',
                    'ei':'e',
                    'pop':74366,
                    'stimSize':0,
                    'stimTime':0,
                    'i':0.0,
                    'backI':0.0,
                    'k':0.792,
                    'a':0.00838350334098279,
                    'b':-42.552,
                    'd':588.0,
                    'C':366.0,
                    'Vr':-63.204,
                    'Vt':-33.604,
                    'Vmin':-38.868,
                    'Vpeak':35.861}
    #groupInfo[0] = {'nType':'Pyramidal',
    #                'ei':'e',
    #                'pop':74366,
    #                'stimSize':0,
    #                'stimTime':0,
    #                'i':0.0,
    #                'backI':0.0,
    #                'k':0.54,
    #                'a':0.004,
    #                'b':5.21,
    #                'd':48.0,
    #                'C':297.0,
    #                'Vr':-60.53,
    #                'Vt':-21.24,
    #                'Vmin':-36.52,
    #                'Vpeak':38.02}
    groupInfo[1] = {'nType':'Axo-axonic',
                'ei':'i',
                'pop':1909,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.0,
                'k':3.961,
                'a':0.005,
                'b':8.684,
                'd':15.0,
                'C':165.0,
                'Vr':-57.100,
                'Vt':-51.719,
                'Vmin':-73.969,
                'Vpeak':27.799}
    groupInfo[2] = {'nType':'Basket',
                'ei':'i',
                'pop':515,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.0,
                'k':0.995,
                'a':0.004,
                'b':9.264,
                'd':-6.0,
                'C':45.0,
                'Vr':-57.506,
                'Vt':-23.379,
                'Vmin':-47.556,
                'Vpeak':18.455}
    groupInfo[3] = {'nType':'Basket_CCK+',
                'ei':'i',
                'pop':665,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.0,
                'k':0.583,
                'a':0.006,
                'b':-1.245,
                'd':54.0,
                'C':135.0,
                'Vr':-58.997,
                'Vt':-39.398,
                'Vmin':-42.771,
                'Vpeak':18.275}
    groupInfo[4] = {'nType':'Bistratified',
                'ei':'i',
                'pop':4631,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.0,
                'k':3.935,
                'a':0.002,
                'b':16.580,
                'd':19.0,
                'C':107.0,
                'Vr':-64.673,
                'Vt':-58.744,
                'Vmin':-59.703,
                'Vpeak':-9.929}
    groupInfo[5] = {'nType':'Ivy',
                'ei':'i',
                'pop':2334,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.0,
                'k':1.916,
                'a':0.008,
                'b':12.933,
                'd':45.0,
                'C':364.0,
                'Vr':-70.435,
                'Vt':-40.859,
                'Vmin':-53.400,
                'Vpeak':-6.920}
    groupInfo[6] = {'nType':'MFA_ORDEN',
                'ei':'i',
                'pop':1526,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.0,
                'k':1.380,
                'a':0.008,
                'b':12.933,
                'd':0.0,
                'C':209.0,
                'Vr':-57.076,
                'Vt':-39.102,
                'Vmin':-40.681,
                'Vpeak':16.313}
    groupInfo[7] = {'nType':'QuadD-LM',
                'ei':'i',
                'pop':3280,
                'stimSize':0,
                'stimTime':0,
                'i':0.0,
                'backI':0.0,
                'k':1.776,
                'a':0.006,
                'b':-3.449,
                'd':52.0,
                'C':186.0,
                'Vr':-73.482,
                'Vt':-54.937,
                'Vmin':-64.404,
                'Vpeak':7.066}

    connInfo = {} # (preGroup,postGroup)->(g,probConn)
    connInfo[(0,0)]={'g':0.3,'cond':0.553,'delay':2,'prob':0.025,'range_low':0.0,'range_med':1.25,'range_high':2.25}
    connInfo[(0,1)]={'g':0.65,'cond':0.874,'delay':2,'prob':0.015,'range_low':0.0,'range_med':0.7,'range_high':1.7}
    connInfo[(0,2)]={'g':1.7,'cond':1.172,'delay':2,'prob':0.02,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    connInfo[(0,3)]={'g':0.85,'cond':0.848,'delay':2,'prob':0.017,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(0,4)]={'g':0.62,'cond':0.884,'delay':2,'prob':0.016,'range_low':0.0,'range_med':0.7,'range_high':1.7}
    connInfo[(0,5)]={'g':1.77,'cond':1.314,'delay':2,'prob':0.025,'range_low':0.0,'range_med':1.35,'range_high':2.35}
    connInfo[(0,6)]={'g':1.1,'cond':0.88,'delay':2,'prob':0.021,'range_low':0.0,'range_med':1.25,'range_high':2.25}
    connInfo[(0,7)]={'g':1.09,'cond':0.874,'delay':2,'prob':0.013,'range_low':0.0,'range_med':1.25,'range_high':2.25}

    connInfo[(1,0)]={'g':2.71,'cond':1.870,'delay':1,'prob':0.15,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    
    connInfo[(2,0)]={'g':2.28,'cond':1.572,'delay':1,'prob':0.15,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    connInfo[(2,1)]={'g':2.63,'cond':2.025,'delay':1,'prob':0.025,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(2,2)]={'g':1.8,'cond':3.282,'delay':1,'prob':0.005,'range_low':0.0,'range_med':0.55,'range_high':1.55}
    connInfo[(2,3)]={'g':1.69,'cond':1.686,'delay':1,'prob':.005,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(2,4)]={'g':2.30,'cond':1.770,'delay':1,'prob':.025,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(2,6)]={'g':1.36,'cond':1.809,'delay':1,'prob':.005,'range_low':0.0,'range_med':0.75,'range_high':1.75}
    connInfo[(2,7)]={'g':1.31,'cond':1.751,'delay':1,'prob':.005,'range_low':0.0,'range_med':0.75,'range_high':1.75}

    connInfo[(3,0)]={'g':1.89,'cond':1.306,'delay':1,'prob':0.15,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    connInfo[(3,1)]={'g':1.94,'cond':1.494,'delay':1,'prob':0.025,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(3,2)]={'g':0.96,'cond':1.745,'delay':1,'prob':0.005,'range_low':0.0,'range_med':0.55,'range_high':1.55}
    connInfo[(3,3)]={'g':0.97,'cond':0.966,'delay':1,'prob':0.005,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(3,4)]={'g':1.78,'cond':1.371,'delay':1,'prob':0.025,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(3,6)]={'g':1.02,'cond':1.355,'delay':1,'prob':0.005,'range_low':0.0,'range_med':0.75,'range_high':1.75}
    connInfo[(3,7)]={'g':1.00,'cond':1.335,'delay':1,'prob':0.025,'range_low':0.0,'range_med':0.75,'range_high':1.75}

    connInfo[(4,0)]={'g':2.08,'cond':1.431,'delay':1,'prob':0.028,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    connInfo[(4,1)]={'g':2.15,'cond':1.655,'delay':1,'prob':0.007,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(4,2)]={'g':1.1,'cond':1.994,'delay':1,'prob':0.009,'range_low':0.0,'range_med':0.55,'range_high':1.55}
    connInfo[(4,3)]={'g':1.44,'cond':1.443,'delay':1,'prob':0.004,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,4)]={'g':2.01,'cond':1.547,'delay':1,'prob':0.033,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(4,5)]={'g':1.34,'cond':2.061,'delay':1,'prob':0.004,'range_low':0.0,'range_med':0.65,'range_high':1.65}
    connInfo[(4,6)]={'g':1.57,'cond':1.568,'delay':1,'prob':0.009,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(4,7)]={'g':1.12,'cond':1.49,'delay':1,'prob':0.008,'range_low':0.0,'range_med':0.75,'range_high':1.75}

    connInfo[(5,0)]={'g':2.23,'cond':1.541,'delay':1,'prob':0.072,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    connInfo[(5,1)]={'g':2.29,'cond':1.758,'delay':1,'prob':0.004,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(5,2)]={'g':1.16,'cond':2.111,'delay':1,'prob':0.016,'range_low':0.0,'range_med':0.55,'range_high':1.55}
    connInfo[(5,3)]={'g':1.54,'cond':1.54,'delay':1,'prob':0.011,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(5,4)]={'g':2.16,'cond':1.66,'delay':1,'prob':0.017,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(5,5)]={'g':1.34,'cond':2.143,'delay':1,'prob':0.004,'range_low':0.0,'range_med':0.65,'range_high':1.65}
    connInfo[(5,6)]={'g':1.27,'cond':1.687,'delay':1,'prob':0.017,'range_low':0.0,'range_med':0.75,'range_high':1.75}
    connInfo[(5,7)]={'g':1.18,'cond':1.567,'delay':1,'prob':0.002,'range_low':0.0,'range_med':0.75,'range_high':1.75}

    connInfo[(6,0)]={'g':1.97,'cond':1.360,'delay':1,'prob':0.042,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    connInfo[(6,1)]={'g':2.12,'cond':1.629,'delay':1,'prob':0.004,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(6,2)]={'g':1.08,'cond':1.972,'delay':1,'prob':0.007,'range_low':0.0,'range_med':0.55,'range_high':1.55}
    connInfo[(6,3)]={'g':1.42,'cond':1.415,'delay':1,'prob':0.005,'range_low':0.0,'range_med':1.0,'range_high':2.0}
    connInfo[(6,4)]={'g':2.00,'cond':1.536,'delay':1,'prob':0.005,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(6,5)]={'g':1.35,'cond':2.082,'delay':1,'prob':0.003,'range_low':0.0,'range_med':0.65,'range_high':1.65}
    connInfo[(6,6)]={'g':1.16,'cond':1.553,'delay':1,'prob':0.002,'range_low':0.0,'range_med':0.75,'range_high':1.75}
    connInfo[(6,7)]={'g':1.10,'cond':1.472,'delay':1,'prob':0.004,'range_low':0.0,'range_med':0.75,'range_high':1.75}

    connInfo[(7,0)]={'g':1.72,'cond':1.183,'delay':1,'prob':0.119,'range_low':0.0,'range_med':1.45,'range_high':2.45}
    connInfo[(7,1)]={'g':1.91,'cond':1.473,'delay':1,'prob':0.005,'range_low':0.0,'range_med':1.3,'range_high':2.3}
    connInfo[(7,2)]={'g':1.00,'cond':1.815,'delay':1,'prob':0.067,'range_low':0.0,'range_med':0.55,'range_high':1.55}
    connInfo[(7,3)]={'g':1.31,'cond':1.308,'delay':1,'prob':0.05,'range_low':0.0,'range_med':1.0,'range_high':2.0}

    firingRates = {}
    firingRates[0] = 2.31   # pyramidal
    firingRates[1] = 8.03   # axo-axonic
    firingRates[2] = 13.53  # basket
    firingRates[3] = 4.62   # basket cck+
    firingRates[4] = 6.9    # bistratified
    firingRates[5] = 2.36   # ivy
    firingRates[6] = 2.79   # MFA ORDEN
    firingRates[7] = 7.24   # QuadD-LM

    return groupInfo, connInfo, firingRates

def convertToDaffodil(groupInfo, connInfo, firingRates, subGroupSize=5):
    """Daffodil is the hardware prototyping platform used to simulate
    spiking networks with physical memristive devices for synaptic
    transmission. However for efficiency, the main pyramidal
    cells have to be broken into groups of 5 neurons
    exclusively with all to all connectivity since we are limited on space


    """
    groupMappings = {}
    daffodil_groups = {}
    daffodil_connInfo = {}
    daffodil_firingRates = {}

    # break up pyramidal group into groups of 5
    # define the group mappings (including inhibitory)
    nextIndex = 0
    for g in groupInfo.keys():
        if groupInfo[g]['nType'] == 'Pyramidal':
            tmpGroups = []
            pop = groupInfo[g]['pop']
            numStim = groupInfo[g]['stimSize']
            while pop>0:
                subGroupPop = min(subGroupSize,pop)
                subStim = min(subGroupSize,numStim)
                tmpGroups.append(nextIndex)
                daffodil_groups[nextIndex] = groupInfo[g].copy()
                daffodil_groups[nextIndex]['pop'] = subGroupPop
                daffodil_groups[nextIndex]['stimSize'] = subStim
                if subStim == 0:
                    daffodil_groups[nextIndex]['stimTime'] = 0
                    daffodil_groups[nextIndex]['i'] = 0
                daffodil_firingRates[nextIndex] = firingRates[g]
                pop -= subGroupSize
                numStim = 0 if numStim<subGroupSize else numStim-subGroupSize
                nextIndex += 1
            groupMappings[g] = tmpGroups
        else:
            groupMappings[g] = [nextIndex]
            daffodil_groups[nextIndex] = groupInfo[g].copy()
            daffodil_firingRates[nextIndex] = firingRates[g]
            nextIndex += 1

    # now we have made  smaller groups, but we have to
    #  go back, and build our connections
    # the key here is that we are making the connections between
    #  or to the pyramidal cells, all 100% connectivity
    #  this essentially is done by taking the connections
    #  and breaking them down into new connections
    for (pre,post) in connInfo.keys():
        allConns = []
        for subPre in groupMappings[pre]:
            for subPost in groupMappings[post]:
                allConns.append((subPre,subPost))
        if groupInfo[pre]['nType'] == 'Pyramidal' and groupInfo[post]['nType'] == 'Pyramidal':
            # pyramidal tVo pyamidal connection
            # we have to break this up based on all potential connections of
            #  the subgroups
            prob = connInfo[(pre,post)]['prob']
            numConns = 0

            # to try and maintain as close to the optuna probability
            #  we will shuffle and take groups until we reach just above the connection
            #  probability we want
            random.shuffle(allConns)
            numConns = 0
            for (subPre,subPost) in allConns:
                daffodil_connInfo[(subPre,subPost)] = connInfo[(pre,post)].copy()
                daffodil_connInfo[(subPre,subPost)]['prob'] = 1.0
                numConns += 1

                if numConns / (len(groupMappings[pre])**2) >= prob:
                    break

        elif groupInfo[pre]['nType'] == 'Pyramidal' or groupInfo[post]['nType']=='Pyramidal':
            # pre XOR post is  pyramidal (and post synaptic is inhibitory)
            prob = connInfo[(pre,post)]['prob']
            numConns = 0
            random.shuffle(allConns)
            numConns = 0
            for (subPre,subPost) in allConns:
                daffodil_connInfo[(subPre,subPost)] = connInfo[(pre,post)].copy()
                daffodil_connInfo[(subPre,subPost)]['prob'] = 1.0
                numConns += 1

                if numConns / (len(groupMappings[pre])) >= prob:
                    break
            
        else:
            # neither group is excitatory, so we can keep the connection unchanged
            daffodil_connInfo[allConns[0]] = connInfo[(pre,post)].copy()

    daffodil_groupMappings = {}
    for key in groupMappings.keys():
        for g in groupMappings[key]:
            daffodil_groupMappings[g] = key

    return daffodil_groups, daffodil_connInfo, daffodil_groupMappings

def scaleNet(groupInfo, connInfo, scaleFactor):
    """This will use a log domain scaling factor that is biologically 
    plausible based on "Scaling in Nervous System" (Arroya et al 2024)
    and available at this link - https://ecoevorxiv.org/repository/view/7511/

    Log scaling takes the form of $y=y_0*x^a$ where $x$ is the scaling
    factor for parameter $y$ and a parameter specific value $a$

    The values that need to be scaled based on this are:
    Neuron population size - $N = N_0*a^\frac{2}{3}$
    Number of synapses - $S = S_0*a^1$

    From this, we have to calculate the number of synapses based on the 
    connection probability, and then recalculated back to probability after
    scaling. Additionally, we have conductance which will be scaled so that
    the total input current should be the same (i.e. the sum of synapses
    times the conductances)

    Args:
        groupInfo (dict): see getCA3FullScale for details
        connInfo (dict): see getCA3FullScale for details
        scaleFactor (float): non-linear scaling factor (<1 is shrink, >1 is enlarge)

    """

    # calculate number of synapses per connnection
    synapses = {}
    summedConductance = {}
    print(f"Conn (pre,post):\tprob\tpre\tpost")
    for (pre,post) in connInfo.keys():
        print(f"CONN ({pre},{post}):\t{connInfo[(pre,post)]['prob']:0.4f}\t{groupInfo[pre]['pop']}\t{groupInfo[post]['pop']}")

        synapses[(pre,post)] = connInfo[(pre,post)]['prob'] * groupInfo[pre]['pop'] * groupInfo[post]['pop']
        summedConductance[(pre,post)] = synapses[(pre,post)] *connInfo[(pre,post)]['g'] # synapses * conductance
        synapses[(pre,post)] *= scaleFactor # scaling of number of synapses

    # neuron scaling
    for g in groupInfo.keys():
        # pop = pop_full_scale * (scaleFactor^(2/3))
        groupInfo[g]['pop'] *= scaleFactor ** (2/3)
        groupInfo[g]['pop'] = int(groupInfo[g]['pop'])
        if groupInfo[g]['pop']<1:
            groupInfo[g]['pop']=1
        

    # scale the probability of connections
    for (pre,post) in connInfo.keys():
        connProb = synapses[(pre,post)] / (groupInfo[pre]['pop'] * groupInfo[post]['pop'])
        minProb = 1 / (groupInfo[pre]['pop'] * groupInfo[post]['pop'])

        connG = summedConductance[(pre,post)] / synapses[(pre,post)]
        connInfo[(pre,post)]['prob'] = max(minProb,connProb)
        connInfo[(pre,post)]['g'] = connG

    return groupInfo, connInfo
