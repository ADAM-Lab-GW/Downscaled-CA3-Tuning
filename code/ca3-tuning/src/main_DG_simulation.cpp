/* * Copyright (c) 2016 Regents of the University of California. All rights reserved.
*
* Redistribution and use in source and binary forms, with or without
* modification, are permitted provided that the following conditions
* are met:
*
* 1. Redistributions of source code must retain the above copyright
*    notice, this list of conditions and the following disclaimer.
*
* 2. Redistributions in binary form must reproduce the above copyright
*    notice, this list of conditions and the following disclaimer in the
*    documentation and/or other materials provided with the distribution.
*
* 3. The names of its contributors may not be used to endorse or promote
*    products derived from this software without specific prior written
*    permission.
*
* THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
* "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
* LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
* A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
* CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
* EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
* PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
* PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
* LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
* NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
* SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*
* *********************************************************************************************** *
* CARLsim
* created by: (MDR) Micah Richert, (JN) Jayram M. Nageswaran
* maintained by:
* (MA) Mike Avery <averym@uci.edu>
* (MB) Michael Beyeler <mbeyeler@uci.edu>,
* (KDC) Kristofor Carlson <kdcarlso@uci.edu>
* (TSC) Ting-Shuo Chou <tingshuc@uci.edu>
* (HK) Hirak J Kashyap <kashyaph@uci.edu>
*
* CARLsim v1.0: JM, MDR
* CARLsim v2.0/v2.1/v2.2: JM, MDR, MA, MB, KDC
* CARLsim3: MB, KDC, TSC
* CARLsim4: TSC, HK
*
* CARLsim available from http://socsci.uci.edu/~jkrichma/CARLsim/
* Ver 12/31/2016
*/

// include CARLsim user interface
#include <carlsim.h>
#include <stdio.h>
#include <iostream>
#include <algorithm>
#include <vector>



// include stopwatch for timing
#include <stopwatch.h>

// include spike monitor to calculate mean firing rates
#include "simConfig.h"
#include <omp.h>



using namespace std;

int main(int argc, char *argv[]) {


    setbuf(stdout, NULL);
    printf("OMP_NUM_THREADS=%s\n",
       std::getenv("OMP_NUM_THREADS") ? std::getenv("OMP_NUM_THREADS") : "unset");
        printf("omp_get_max_threads()=%d\n", omp_get_max_threads());
        #pragma omp parallel
        {
        #pragma omp single
        printf("parallel region threads=%d\n", omp_get_num_threads());
        }
    
    SimConfig* simConfig = generateConfig(argc, argv);

    string name = simConfig->outputFilePath;

    if(simConfig->isDebug){
        printSimConfig(simConfig);
    }

    // keep track of execution time
    Stopwatch watch;
    
    // ---------------- CONFIG STATE -------------------

    // create the hpf spiking neural network on a GPU
    int numGPUs = 0;
    LoggerMode loggerMode = (simConfig->isDebug) ? USER : SILENT;
    CARLsim sim("dg_snn_CPU", CPU_MODE, loggerMode, numGPUs, simConfig->randSeed);


    // Set the method of integration to numerically solve the systems of ODEs
    // involved in the SNN
    sim.setIntegrationMethod(RUNGE_KUTTA4, 5);

    int numOfNeuronGroups = simConfig->configParser->getNumOfNeuronGroups();
    vector<float> inputCurrents = simConfig->configParser->getInputCurrent();
    vector<float> backgroundCurrents = simConfig->configParser->getBackgroundCurrent();
    vector<int> neuronGroupIDs = simConfig->configParser->getNeuronGroups();
    vector<int> populationSizes = simConfig->configParser->getPopulationSizes();
    vector<int> stimGroupSizes = simConfig->configParser->getStimGroupSizes();
    vector<int> stimTimes = simConfig->configParser->getStimTimes();
    vector<string> ExorInGroups = simConfig->configParser->getExorInGroups();
    vector<float> IzhCValues = simConfig->configParser->getIzhCValues();
    vector<float> IzhKValues = simConfig->configParser->getIzhKValues();
    vector<float> IzhVrValues = simConfig->configParser->getIzhVrValues();
    vector<float> IzhVtValues = simConfig->configParser->getIzhVtValues();
    vector<float> IzhAValues = simConfig->configParser->getIzhAValues();
    vector<float> IzhBValues = simConfig->configParser->getIzhBValues();
    vector<float> IzhVpeakValues = simConfig->configParser->getIzhVpeakValues();
    vector<float> IzhVminValues = simConfig->configParser->getIzhVminValues();
    vector<float> IzhDValues = simConfig->configParser->getIzhDValues();
    vector<string> NeuronTypesValues = simConfig->configParser->getNeuronTypesValues();
    int numOfConnections = simConfig->configParser->getNumberOfConnections();
    vector<int> PreSynapseNeurons = simConfig->configParser->getPreSynapseNeurons();
    vector<int> PostSynapseNeurons = simConfig->configParser->getPostSynapseNeurons();
    vector<float> GValues = simConfig->configParser->getGValues();
    vector<int> delays = simConfig->configParser->getDelays();
    vector<float> ConnectionProbabilities = simConfig->configParser->getConnectionProbabilities();
    vector<vector<float>> rangeWeights = simConfig->configParser->getConnectionRangeWeight();


    // vector<vector<vector<float>>> loadedWeights;
    
    // if(simConfig->isWeightLoaded){
    //     loadedWeights = loadMatrixFromFile(simConfig->weightFilePath);
    // }
    // int gIn1 = sim.createSpikeGeneratorGroup("input1", groupSizes[0][0], EXCITATORY_NEURON);
    // SpikeGeneratorFromFile SGF(simConfig->inputFilePath);
    // sim.setSpikeGenerator(gIn1, &SGF);   

    int neuronGroups[numOfNeuronGroups];

    for(int i = 0; i< numOfNeuronGroups; i++){
        if (ExorInGroups[i] == "e") {
            neuronGroups[i] = sim.createGroup(NeuronTypesValues[i], populationSizes[i], EXCITATORY_NEURON, 0, CPU_CORES);
        } else {
            neuronGroups[i] = sim.createGroup(NeuronTypesValues[i], populationSizes[i], INHIBITORY_NEURON, 0, CPU_CORES);

        }

        sim.setNeuronParameters(neuronGroups[i],
                                IzhCValues[i],
                                IzhKValues[i],
                                IzhVrValues[i],
                                IzhVtValues[i],
                                IzhAValues[i],
                                IzhBValues[i],
                                IzhVpeakValues[i],
                                IzhVminValues[i],
                                IzhDValues[i]);
    }

    for(int i = 0; i < numOfConnections; i++){
        if(delays[i] == 1){
            sim.connect(PreSynapseNeurons[i],PostSynapseNeurons[i], "random", RangeWeight(rangeWeights[i][0], rangeWeights[i][1], rangeWeights[i][2]), ConnectionProbabilities[i],RangeDelay(1), RadiusRF(-1.0), SYN_PLASTIC, GValues[i], 0.0f);
        }else{
            sim.connect(PreSynapseNeurons[i],PostSynapseNeurons[i], "random", RangeWeight(rangeWeights[i][0], rangeWeights[i][1], rangeWeights[i][2]), ConnectionProbabilities[i],RangeDelay(1,delays[i]), RadiusRF(-1.0), SYN_PLASTIC, GValues[i], 0.0f);
        }
    }

    NeuronMonitor* neuronMonitors[numOfNeuronGroups];
    for(int i=0; i<numOfNeuronGroups; i++){
        neuronMonitors[i] = sim.setNeuronMonitor(neuronGroups[i], "DEFAULT");
        neuronMonitors[i]->startRecording();
    }

    sim.setConductances(simConfig->isCOBA);

    // ---------------- SETUP STATE -------------------
    // build the network
    if(simConfig->isDebug) printf("SETTING UP NETWORKS...\n");
    watch.lap("setupNetwork");
    sim.setupNetwork();
    if(simConfig->isDebug) printf("NETWORK SETUP...\n");    

    SpikeMonitor* spikeMonitors[numOfNeuronGroups];
    for(int i=0; i<numOfNeuronGroups; i++){
        spikeMonitors[i] = sim.setSpikeMonitor(neuronGroups[i], "DEFAULT");
    }

 
    // Set the seed of the pseudo-random number generator based on the current system time
    std::srand(std::time(nullptr));

    // ---------------- RUN STATE -------------------
    watch.lap("runNetwork");
    
    
    string detailedFile = name + "/detailed_spikes.csv";
    string averageFile = name + "/firing_rates.csv";
    string voltageFile = name + "/voltages.csv";
    string voltageFile2 = name + "/representative_voltages.csv";

    ofstream spikeFile(averageFile);
    ofstream detailedSpikeFile(detailedFile);
    ofstream meanVoltageFile(voltageFile);
    ofstream representativeVoltageFile(voltageFile2);

    int inputGroup;

    // To record other metrics, add the name in this line
    spikeFile <<"i,Neuron_groups,total_spikes,firing_rate";

	spikeFile << endl;

    detailedSpikeFile<<"//Neuron_groupID,Neuron_group,Neuron_ID,spike_time"<<endl;

    meanVoltageFile << "//i,ms,i*ms,Neuron_groupID,Neuron_group,mean_voltage"<< endl;

    representativeVoltageFile << "//i,ms,i*ms,Neuron_groupID,Neuron_group,voltage"<< endl;
    
    // run hpf network for a total of 5 seconds, stimulating the major principal cell of each subregion
    for (int i=0; i<10; i++) {
        int spikes[numOfNeuronGroups];
        float firingRates[numOfNeuronGroups];
        float firingRate;
        int highFiringExitCode = 0; // the exit code will note which groups had too high firing rate
                                    // the simplest way is a bit string where we add 0 or 1 if the neuron
                                    //  group is firing to much, and then use bit shifts

        for (int j= 0; j <numOfNeuronGroups; j++){
            spikeMonitors[j]->startRecording();
        }
 
        // we have to run the network for chunks of time, totalling to a 500ms chunk
        // BUT we have the additional stim times that may be less than 500ms
        // To handle this we need to have an additional check to see if a stim time
        // should end prior to the 500ms chunk, in which case we run for a shorter time
        // and then turn off the additional stim and run for the remainder of the 500ms
        // This is further complicated by the fact each group may have different cutoff
        // points within this simulation
        int timeRun = 0;
        while(timeRun<500){
            int minTimeChunk = 500-timeRun; // the largest chunk will at most
                                            // cause the entire set of chunks to last
                                            // for a total of 500ms
            for(int j=0; j<numOfNeuronGroups; j++){
                std::vector<float> tmpCurrent(populationSizes[j], backgroundCurrents[j]);
                
                // check the min time left to stimulate each group
                if(stimTimes[j]!=0 && stimTimes[j]<minTimeChunk){
                    // within stim time        
                    minTimeChunk = stimTimes[j];
                    for(int k=0; k<stimGroupSizes[j]; k++){ // for the subset of neurons
                        tmpCurrent[k] = inputCurrents[j];   // set the stim currnet
                    }
                }
                // else if(i>=2){
                //     // after 1000ms of background current we will cutoff any background currents
                //     for(int k=0; k<stimGroupSizes[j]; k++){ // for the subset of neurons
                //         tmpCurrent[k] = 0.0f;   // set the stim currnet
                //     }
                // }
                // otherwise we leave it as the background current amplitude
                sim.setExternalCurrent(neuronGroups[j],tmpCurrent);
            }
            if(simConfig->isDebug) printf("RUNNING FOR %d\n",minTimeChunk);
            sim.runNetwork(0,minTimeChunk);
            timeRun += minTimeChunk;

            for(int j=0; j<numOfNeuronGroups; j++){
                // since we have run for minTimeChunk ms then we should reduce the 
                // remaining stim time by that amount
                if(stimTimes[j]>0){
                    stimTimes[j] -= minTimeChunk;
                }
            }
        }   // finished 500ms simulation chunk

        for (int j= 0; j <numOfNeuronGroups; j++){
            spikeMonitors[j]->stopRecording();
            firingRate = spikeMonitors[j]->getPopMeanFiringRate();
            highFiringExitCode = highFiringExitCode << 1;
            if (firingRate>250) {
              highFiringExitCode += 1;
            }

            if (highFiringExitCode>0) {
                if(simConfig->isDebug) cout <<"Firing rate too high, exiting simulation. Exit code: " << highFiringExitCode << ","<< NeuronTypesValues[j]<<endl;
                spikeFile.close();
                detailedSpikeFile.close();
                meanVoltageFile.close();
                representativeVoltageFile.close();
                exit(highFiringExitCode);
            }

            neuronMonitors[j]->stopRecording();
            std::vector< std::vector< float > > vectorV = neuronMonitors[j]->getVectorV();
            for (int k= 0; k < 500; k++ ){
                    representativeVoltageFile << i << "," << k << "," << i*500+ k <<","<<neuronGroupIDs[j] <<","<<NeuronTypesValues[j] << "," << vectorV[0][k] <<endl ;

                    meanVoltageFile << i << "," << k << "," << i*500+ k <<","<<neuronGroupIDs[j] <<","<<NeuronTypesValues[j] << "," << vectorV[vectorV.size()-1][k] <<endl ;
            }

            neuronMonitors[j]->startRecording();
        }	

        for (int j= 0; j <numOfNeuronGroups; j++){
            spikes[j] = spikeMonitors[j]->getPopNumSpikes();
            firingRates[j] = spikeMonitors[j]->getPopMeanFiringRate();
            std::vector< std::vector< int > > each_neuron_spike;
            each_neuron_spike =  spikeMonitors[j]->getSpikeVector2D();

            for (int k = 0; k <each_neuron_spike.size(); k++) {
            // Iterate through the inner vector
                if (each_neuron_spike[k].size() > 0) {
                    for (int l = 0; l< each_neuron_spike[k].size() ; l++) {
                        detailedSpikeFile << neuronGroupIDs[j] <<","<<NeuronTypesValues[j] << "," << k <<","<< each_neuron_spike[k][l]<< endl;

                    }
                }

            }

        }

        
        // To record other metrics, add a vector to record it and write it to the file like the others
        
        for (int m = 0; m<numOfNeuronGroups; m++) {
            spikeFile << i << "," << NeuronTypesValues[m] <<","<< spikes[m]<< "," <<firingRates[m]<<endl;
        }
		spikeFile << endl;
    }

    spikeFile.close();
    detailedSpikeFile.close();
    meanVoltageFile.close();
    representativeVoltageFile.close();
    //Calculate mean firing rate of specific Neuron

	
    watch.stop();
    if(simConfig->isDebug) printf("Watch stopped\n");
    return 0;
}
