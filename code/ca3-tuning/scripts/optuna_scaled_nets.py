from objective import *
import networkFileUtils
from objective import *
from networkParams import *
import subprocess
import os
from SimLogger import SimLogger
import copy
import optuna
import argparse
import faulthandler
faulthandler.enable()

class Params:
    def __init__(self, groupInfo, connInfo, simTime):
        self.groupInfo = groupInfo
        self.connInfo = connInfo
        self.simTime = simTime
        self.weightedScore = False

    def setFiringRates(self,rates):
        """set base firing rates of neuron types
        This is later used in the firing score (see objective.py)

        Arguments:
            rates (dict[int:float]): map group id to biological firing rate
        """
        self.firing_rate = rates

    def setWeighting(self, weightedScore):
        self.weightedScore = weightedScore
        SimLogger.logNotes(f"SETTING WEIGHTED SCORE: {weightedScore}")
        if weightedScore:
            self.connWeighting = {}
            self.groupWeighting = {}
            totalConn = 0
            for (pre,post) in self.connInfo.keys():
                totalConn += int(self.connInfo[(pre,post)]['prob']*self.groupInfo[pre]['pop']*self.groupInfo[post]['pop'])
            for (pre,post) in self.connInfo.keys():
                self.connWeighting[(pre,post)] = int(self.connInfo[(pre,post)]['prob']*self.groupInfo[pre]['pop']*self.groupInfo[post]['pop'])/totalConn
            
            totalNeuron = 0
            for g in self.groupInfo.keys():
                totalNeuron += self.groupInfo[g]['pop']
            for g in self.groupInfo.keys():
                self.groupWeighting[g] = self.groupInfo[g]['pop']/totalNeuron


def trial_proc(trial, baseSimTag, scaleFactor=0.01, controlBackgroundCurrents=False, controlStimulationCurrent=False, reduceSpace=False, weightedScore=False, CUBA=False, limitGroups=None, controlGroupSize=None, controlConductance=None, daffodil=None, configDir='./data/configs', dataDir='./data'):
    simTag = f'{baseSimTag}_{trial.number:04d}'
    groupInfo, connInfo, firingRates = getCA3FullScale()

    if limitGroups != None:
        # we need to map the connections from the normal [0,7]
        #  to [0,len(limitGroups)) so we can take the previous
        #  groups and not skip any numbers
        groupNum = {}
        i=0
        for g in limitGroups:
            groupNum[g] = i
            i+=1

        groupTmp = {}
        connTmp = {}
        firingTmp = {}
        for k in groupInfo.keys():
            if k in limitGroups:
                groupTmp[groupNum[k]] = groupInfo[k]

        for (pre,post) in connInfo.keys():
            if pre in limitGroups and post in limitGroups:
                connTmp[(groupNum[pre],groupNum[post])] = connInfo[(pre,post)]

        for k in firingRates.keys():
            if k in limitGroups:
                firingTmp[groupNum[k]] = firingRates[k]

        groupInfo = groupTmp
        connInfo = connTmp
        firingRates = firingTmp

        if controlGroupSize != None:
            tmp = []
            for g in controlGroupSize:
                tmp.append(groupNum[g])
            controlGroupSize = tmp

    groupInfo, connInfo = scaleNet(groupInfo, connInfo, scaleFactor) # this does not scale 'cond'

    params = Params(groupInfo,connInfo,5000)
    params.setFiringRates(firingRates)
    baseParams = copy.deepcopy(params)

    if controlGroupSize != None:
        for g in controlGroupSize:
            groupInfo[g]['pop'] *= trial.suggest_float(f"{groupInfo[g]['nType']} pop multiplier", 0.9, 10.0)
            groupInfo[g]['pop'] = round(groupInfo[g]['pop'])

    for (pre,post) in connInfo.keys():
        # optuna can choose connection parameters to optimize activity
        if controlConductance:
            connInfo[(pre,post)]['cond'] *= trial.suggest_float(f"{groupInfo[pre]['nType']}->{groupInfo[post]['nType']} cond multiplier", controlConductance[0], controlConductance[1])
        probMax = 1.0 if connInfo[(pre,post)]['prob']>=0.5 else connInfo[(pre,post)]['prob']*2
        probMin = 1.0 if connInfo[(pre,post)]['prob']*0.5>1.0 else connInfo[(pre,post)]['prob']*0.5
        connInfo[(pre,post)]['prob'] = trial.suggest_float(f"{groupInfo[pre]['nType']}->{groupInfo[post]['nType']} p", probMin, probMax)

    # we can set the initial synchronous pyramidal cell activity to start
    #  the network
    groupInfo[0]['stimSize'] = groupInfo[0]['pop'] *0.1
    groupInfo[0]['stimTime'] = 10
    if controlStimulationCurrent:
        groupInfo[0]['i'] = trial.suggest_float(f"{groupInfo[0]['nType']} stimulation current",0, 50000)
    else:
        groupInfo[0]['i'] = 4500

    if controlBackgroundCurrents:
        for g in groupInfo.keys():
            groupInfo[g]['backI'] = trial.suggest_float(f"{groupInfo[g]['nType']} background current",0,100)
    else:
        for g in groupInfo.keys():
            if g==0:
                groupInfo[0]['backI'] = 500
            else:
                groupInfo[g]['backI'] = 350

    params = Params(groupInfo,connInfo,5000)
    params.setFiringRates(firingRates)
    params.setWeighting(weightedScore)

    if daffodil:
        daffodilGroupInfo, daffodilConnInfo, daffodilGroupMapping = convertToDaffodil(groupInfo,connInfo,firingRates,subGroupSize=daffodil)
        configFileName = networkFileUtils.writeConfig(simTag,daffodilGroupInfo,daffodilConnInfo,configDir=configDir)
    else:
        configFileName = networkFileUtils.writeConfig(simTag,groupInfo,connInfo,configDir=configDir)

    simDataFolder = dataDir +'/'+simTag
    if not os.path.exists(simDataFolder):
        os.mkdir(simDataFolder)

    SimLogger.saveObj(simTag,'params',params,objFolder=simDataFolder,makeNote=True)
    SimLogger.saveObj(simTag,'base_params',baseParams,objFolder=simDataFolder,makeNote=True)
    command = ['./DG_simulation','-n',configFileName,'-s',simDataFolder,'-d']
    if not CUBA:
        command.append('-c')
    p = subprocess.Popen(command)
    p.wait()
    exitCode = p.poll()
    if(exitCode != 0):
        SimLogger.logNotes(f"SIM ENDED EARLY: EXIT CODE {exitCode}")
        return 0

    all_avg_v = networkFileUtils.loadAvgVoltage(simDataFolder+'/voltages.csv')
    avg_v = all_avg_v[0] # get the Pyramidal cell avg voltage
    firings = networkFileUtils.loadSpikes(simDataFolder+'/detailed_spikes.csv')
    firing_rate = networkFileUtils.loadFiringFreq(simDataFolder+'/firing_rates.csv', groupInfo)
    
    if daffodil:
        # we have to recombine data back into original groups
        # for the avg_v, we only need to get all the pyramidal data and avg it together
        tmp = []
        totalNeurons = 0
        for i in daffodilGroupMapping.keys():
            if daffodilGroupMapping[i] == 0:
                if len(tmp)==0:
                    for v in all_avg_v[i]:
                        tmp.append(v*daffodilGroupInfo[i]['pop'])
                else:
                    for j, v in enumerate(all_avg_v[i]):
                        tmp[j] += v*daffodilGroupInfo[i]['pop']
                totalNeurons += daffodilGroupInfo[i]['pop']
        avg_v = [v/totalNeurons for v in tmp]

        # now we have to combine the firings which requires changing 
        # tuples to update the group and neuron id's
        tmp_firings = []
        next_group_id = {}
        neuron_map = {} # map daf_group, daf_neuron to reg_group, reg_neuron
        for (daf_group,daf_neuron,time) in firings:
            if (daf_group, daf_neuron) in neuron_map:
                reg_group, reg_neuron = neuron_map[(daf_group,daf_neuron)]
                tmp_firings.append((reg_group,reg_neuron,time))
            else:
                reg_group = daffodilGroupMapping[daf_group]
                if reg_group in next_group_id:
                    reg_neuron = next_group_id[reg_group]
                    tmp_firings.append((reg_group,reg_neuron,time))
                    next_group_id[reg_group] += 1
                else:
                    # haven't seen this group before
                    reg_neuron = 0
                    tmp_firings.append((reg_group,reg_neuron,time))
                    next_group_id[reg_group] = 1
                neuron_map[(daf_group,daf_neuron)] = (reg_group, reg_neuron)
        firings = tmp_firings

        # finally we convert the firing rate
        # the way the firing rate file reader parses the data
        #  the data is already aggregated by group, but needs to 
        #  be divided by the number of subgroups for each group
        numSubGroups = {}
        for g in daffodilGroupMapping.keys():
            reg_group = daffodilGroupMapping[g]
            numSubGroups[reg_group] = numSubGroups.get(reg_group,0) + 1
        for g in numSubGroups.keys():
            firing_rate[g] /= numSubGroups[g]


    if reduceSpace:
        # reduce space by deleting the large csv files in place for pkl'd data
        SimLogger.saveObj(simTag,'all_avg_v',all_avg_v,objFolder=simDataFolder,makeNote=True)
        SimLogger.saveObj(simTag,'firings',firings,objFolder=simDataFolder,makeNote=True)
        os.remove(simDataFolder+'/voltages.csv')
        os.remove(simDataFolder+'/detailed_spikes.csv')
        os.remove(simDataFolder+'/firing_rates.csv')

    try:
        obj_score = score(simTag, avg_v, firings, firing_rate, params, baseParams, objDir=simDataFolder, pltDir=simDataFolder,reduceSpace=reduceSpace)
        SimLogger.logNotes(f'FINAL SCORE: {obj_score}')
        return obj_score
    except Exception as e:
        SimLogger.logNotes(f'ERROR IN ANALYSIS: {str(e)}')
        return 0.0

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-s','--simTag',help='simulation tag')
    parser.add_argument('--scale', help='network scaling factor (log domain scaling)', type=float)
    parser.add_argument('--trials', help='num of trials for optuna to run', type=int)
    parser.add_argument('--control_background_currents', action='store_true', help='allow optuna to control all group background currents')
    parser.add_argument('--control_stimulation_current', action='store_true', help='allow optuna to control the stimulation current of the pyramidal')
    parser.add_argument('--sampler', default=None, type=str, help='set the optuna sampler, default is the TPESampler')
    parser.add_argument('--NSGAII_population', default=None, type=int, help='if using the NSGAIISampler, this sets the population for each generation')
    parser.add_argument('--reduce_space', action='store_true', help='reduce space by deleting large files and not generating plots')
    parser.add_argument('--weighted_score', action='store_true', help='weight the connection probability and firing rate scores based on the representation of that connection or group in the network')
    parser.add_argument('--CUBA', action='store_true', help='switch from conductance mode (COBA) to current mode (CUBA)')
    parser.add_argument('--limit_groups', nargs="+", type=int, default=None, help="Specify which group will be included in the network")
    parser.add_argument('--control_group_size', nargs="+", type=int, default=None, help="Specify list of groups neuron count that will be controlled by optuna (typically for enlarging inhibitory groups)")
    parser.add_argument('--control_conductance', nargs=2, type=float, default=None, help="allow optuna to modify the conductance values with a multiplier within the range passed here 'min max'")
    parser.add_argument('--daffodil', type=int, default=None, help='set config to follow daffodil prototyping constraints using a user input number of subgroups')
    parser.add_argument('--config_dir', type=str, default='./data/configs', help='Directory to store all configuration files')
    parser.add_argument('--data_dir',type=str,default='./data',help='Directory to contain all trial subdirectories')
    parser.add_argument('--db_dir',type=str,default='.',help='Direcotry to store the .db file generated by optuna')
    args = parser.parse_args()

    baseSimTag = args.simTag
    partialObjective = lambda trial: trial_proc(trial, baseSimTag=baseSimTag, scaleFactor=args.scale, controlBackgroundCurrents=args.control_background_currents, controlStimulationCurrent=args.control_stimulation_current, reduceSpace=args.reduce_space, weightedScore=args.weighted_score, CUBA=args.CUBA, limitGroups=args.limit_groups, controlGroupSize=args.control_group_size, controlConductance=args.control_conductance, daffodil=args.daffodil, configDir=args.config_dir, dataDir=args.data_dir)
    sampler = None
    if(args.sampler == None):
        sampler = optuna.samplers.TPESampler()
    elif(args.sampler == 'NSGAIISampler'):
        population = 50 if args.NSGAII_population==None else args.NSGAII_population
        sampler = optuna.samplers.NSGAIISampler(population_size=population)

    study = optuna.create_study(study_name=baseSimTag, storage=f'sqlite:///{args.db_dir}/{baseSimTag}.db',direction='maximize',load_if_exists=True,sampler=sampler)
    study.optimize(partialObjective, n_trials=args.trials)
