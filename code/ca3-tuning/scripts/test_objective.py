import networkFileUtils
from objective import *
from networkParams import getCA3FullScale, scaleNet
import subprocess
import os
from SimLogger import SimLogger
import copy

class Params:
    def __init__(self, groupInfo, connInfo, simTime):
        self.groupInfo = groupInfo
        self.connInfo = connInfo
        self.simTime = simTime

    def setFiringRates(self,rates):
        """set base firing rates of neuron types
        This is later used in the firing score (see objective.py)

        Arguments:
            rates (dict[int:float]): map group id to biological firing rate
        """
        self.firing_rate = rates


def main():
    simTag = 'full_ca3_006'
    groupInfo, connInfo, firingRates = getCA3FullScale()
    neuronScale = 1.0 # optional parameter to scale the number of neurons
                        # this is exclusively for making the sims run faster 


    groupInfo, connInfo = scaleNet(groupInfo=groupInfo, connInfo=connInfo, scaleFactor=0.01)

    groupInfo[0]['stimSize'] = groupInfo[0]['pop']
    groupInfo[0]['stimTime'] = 1
    groupInfo[0]['i'] = 200

    for g in groupInfo.keys():
        groupInfo[g]['backI'] = 10
    
    params = Params(groupInfo,connInfo,5000)
    params.setFiringRates(firingRates)

    baseParams = copy.deepcopy(params)

    # connInfo[(0,0)] = (0.5, 0.05)

    configFileName = networkFileUtils.writeConfig(simTag,groupInfo,connInfo,configDir='./data/configs')

    simDataFolder = './data/'+simTag
    if not os.path.exists(simDataFolder):
        os.mkdir(simDataFolder)

    SimLogger.saveObj(simTag,'params',params,objFolder=simDataFolder,makeNote=True)
    SimLogger.saveObj(simTag,'baseParams',baseParams,objFolder=simDataFolder,makeNote=True)
    p = subprocess.Popen(['./DG_simulation','-n',configFileName,'-s',simDataFolder, '-d'])
    p.wait()
    exitCode = p.poll()

    if exitCode!=0:
        SimLogger.logNotes(f"SIMULATION ENDED EARLY: EXIT CODE {exitCode}")
        return

    all_avg_v = networkFileUtils.loadAvgVoltage(simDataFolder+'/voltages.csv')
    avg_v = all_avg_v[0] # get the Pyramidal cell avg voltage
    firings = networkFileUtils.loadSpikes(simDataFolder+'/detailed_spikes.csv')
    firing_rate = networkFileUtils.loadFiringFreq(simDataFolder+'/firing_rates.csv', groupInfo)

    obj_score = score(simTag, avg_v, firings, firing_rate, params, baseParams, objDir=simDataFolder, pltDir=simDataFolder)
    SimLogger.logNotes(f'FINAL SCORE: {obj_score}')

if __name__ == '__main__':
    main()
