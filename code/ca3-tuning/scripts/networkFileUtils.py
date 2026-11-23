import csv
import os

def loadAvgVoltage(fileName):
    """Load the average voltage of a group from file and store it in a dict of lists
    The avg voltages are typically stored in a `representative_voltages.csv` file
    and look like

        //i,ms,i*ms,Neuron_groupID,Neuron_group,voltage
        ...
        8,495,4495,2,DG Mossy,-63.3209
        8,496,4496,2,DG Mossy,-63.3215
        8,497,4497,2,DG Mossy,-63.3221
        8,498,4498,2,DG Mossy,-63.3228
        8,499,4499,2,DG Mossy,-63.3234
        8,0,4000,3,DG Total Molecular Layer,-54.587
        8,1,4001,3,DG Total Molecular Layer,-54.5871
        8,2,4002,3,DG Total Molecular Layer,-54.5873
        8,3,4003,3,DG Total Molecular Layer,-54.5875
        ...

    Argements:
        fileName (str): location of the csv file

    Returns:
        dict[int->list]
    """
    data = {}

    with open(fileName, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            group_id = int(row['Neuron_groupID'])
            voltage = float(row['mean_voltage'])
            
            if group_id not in data:
                data[group_id] = []
            
            # voltages should be shown in order, so we can just append
            data[group_id].append(voltage)
    
    return data

def loadSpikes(fileName):
    """Load spike times from file
    The spikes are typically stored in `detailed_spikes.csv` and look like

        //Neuron_groupID,Neuron_group,Neuron_ID,spike_time
        0,DG AIPRIM,0,52
        0,DG AIPRIM,0,67
        0,DG AIPRIM,1,52
        0,DG AIPRIM,1,68
        ...

    Arguments:
        fileName (str): location of the csv file

    Returns:
        list[(int,int,int)]: list of tuples of (groupId,neuronId,time)
    """
    data = []

    with open(fileName, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            group_id = int(row['//Neuron_groupID'])
            neuron_id = int(row['Neuron_ID'])
            spike_time = int(row['spike_time'])
            
            data.append( (group_id,neuron_id,spike_time) )
    
    return data

def loadFiringFreq(fileName, groupInfo):
    """Load the firing frequency data from file
    Which is typically in the form

        i,Neuron_groups,total_spikes,firing_rate
        0,Pyramidal,0,0
        0,Axo-axonic,0,0
        0,Basket,0,0
        0,Basket_CCK+,0,0
        ...

    Arguments:
        fileName (str): location of the csv file

    returns:
        dict(int->float): dictionary of group ids to
            firing rate
    """

    data = {}
    numI = 0

    with open(fileName, 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            numI = int(row['i']) # i is 'iterations' of the run
                                    # loop and we need to avg across
            group_name = row['Neuron_groups']
            firing_rate = float(row['firing_rate'])
            groupId = -1
            for g in groupInfo.keys():
                if groupInfo[g]['nType'] == group_name:
                    groupId = g

            if groupId not in data:
                data[groupId] = 0

            data[groupId] += firing_rate
    
    for key in data.keys():
        data[key] = data[key]/(numI+1)

    return data    

def writeConfig(configName, groupInfo, connInfo, configDir='./data/configs'):
    """Generate a config file for the CARLsim6 simulation

    Args:
        configName (str): unique name for the config file
        groupInfo (dict(id):(neuronType,e/i,popSize,izC,izk,izVr,izVt,iza,izb,izVp,izVm,izd)):
                groups and their corresponding parameters
        connInfo (dict((pre,post):(G,sparse))): dictionary of connection info
                where the keys are a tuple of pre and post synaptic group IDs and
                the values are a tuple of conductance and sparsity

    Returns:
        str: config file path
    """

    if not os.path.isdir(configDir):
        os.makedirs(configDir)

    configFileName = os.path.join(configDir, f'{configName}.csv')

    with open(configFileName, 'w') as f:
        f.write('//input current,background current,Neuron groupNo,Neuron Type,E/I,Population Size,stim group size,stim time,Izh C,Izh k,Izh Vr,Izh Vt,Izh a,Izh b,Izh Vpeak,Izh Vmin,Izh d\n')

        for id in groupInfo.keys():
            f.write(f"{groupInfo[id]['i']},{groupInfo[id]['backI']},{id},{groupInfo[id]['nType']},{groupInfo[id]['ei']},{groupInfo[id]['pop']},{groupInfo[id]['stimSize']},{groupInfo[id]['stimTime']},{groupInfo[id]['C']},{groupInfo[id]['k']},{groupInfo[id]['Vr']},{groupInfo[id]['Vt']},{groupInfo[id]['a']},{groupInfo[id]['b']},{groupInfo[id]['Vpeak']},{groupInfo[id]['Vmin']},{groupInfo[id]['d']}\n")

        f.write('#### End of neurons\n//Presynaptic Neuron Type,Postsynaptic Neuron Type,g,delay,Connection Probability\n')

        for (pre,post) in connInfo.keys():
            tmpConn = connInfo[(pre,post)]
            print(tmpConn)
            f.write(f"{pre},{post},{tmpConn['cond']},{tmpConn['delay']},{tmpConn['prob']},{tmpConn['range_low']},{tmpConn['range_med']},{tmpConn['range_high']}\n")
    
    return configFileName
