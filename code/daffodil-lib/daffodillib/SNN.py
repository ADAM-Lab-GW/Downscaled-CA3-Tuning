import numpy as np
import daffodillib.outerproduct as outerproduct
import daffodillib.read_array as read_array
import daffodillib.Board.controller
from matplotlib import pyplot as plt
import daffodillib.hardware_read_write as hrw
import daffodillib.parameters as prm
import pickle
from collections import deque
import random
import gc

"""
The Spiking Neural Network (SNN) class is designed for biologically realistic
spiking neural networks with 9-parameter izhikevich neuron models and
excitatory and inhibitory connections
"""


class SNN:
    """
    Runs an entire spiking neural network

    """

    def __init__(self, board, vread, vset, vreset, vref, vgate, isCOBA=False):
        self.board = board
        self.vread = vread
        self.vset = vset
        self.vreset = vreset
        self.vref = vref
        self.vgate = vgate
        self.isCOBA = isCOBA # conductance based connections

        self.groups = []
        self.conns = []
        self.allocatedDevices = np.zeros((board.kernels, board.xdim, board.ydim))
        self.nextAvailKern = 0
        self.spikeTimes = []
        self.spikeCount = 0
        self.t = 0

    def getParams(self):
        """get all parameters of the network and the groups/connections within"""
        groupParams = {}
        for i in range(len(self.groups)):
            groupParams[i] = self.groups[i].getParams()
        
        connParams = {}
        for i in range(len(self.conns)):
            connParams[i] = self.conns[i].getParams()

        params = {'simulatedBoard':isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim),
                    'vread':self.vread,
                    'vset':self.vset,
                    'vreset':self.vreset,
                    'vref':self.vref,
                    'vgate':self.vgate,
                    'isCOBA':self.isCOBA,
                    'groups':groupParams,
                    'conns':connParams}
        return params

    def addGroup(self, a, b, d, k, C, vThresh, vRest, vPeak, vReset, isExc, N, delayMax=1, delayType='Constant'):
        g = SNN.Group(self, a, b, d, k, C, vThresh, vRest, vPeak, vReset, isExc, N, delayMax=delayMax, delayType=delayType)
        self.groups.append(g)
        return g

    def addSpikeGenGroup(self, spikeTimesNeurons, isExc, N):
        """Add a spike generator group to the network

        Args:
            spikeTimesNeurons (list[(int, int)]: list of tupes (time, NeuronID)
                for each spike that should be generated
        """
        g = SNN.SpikeGen(self, spikeTimesNeurons, isExc, N)
        self.groups.append(g)
        return g

    def addConn(
        self,
        preSynGroup,
        postSynGroup,
        weights,
        tau=5,
        xoffset=0,
        yoffset=0,
        kern=None,
        currentCutoff=400,
        skipInit=False,
        scalingFactor=200,
    ):
        c = SNN.Conn(
            self,
            preSynGroup,
            postSynGroup,
            weights,
            tau=tau,
            xoffset=xoffset,
            yoffset=yoffset,
            kern=kern,
            currentCutoff=currentCutoff,
            skipInit=skipInit,
            scalingFactor=scalingFactor,
        )
        self.conns.append(c)
        return c

    def addMultiGroupConn(
        self,
        preSynMap,
        postSynMap,
        weights,
        tau=5,
        xoffset=0,
        yoffset=0,
        kern=None,
        currentCutoff=400,
        skipInit=False,
        scalingFactor=200
    ):
        c = SNN.MultiGroupConn(
            self,
            preSynMap,
            postSynMap,
            weights,
            tau=tau,
            xoffset=xoffset,
            yoffset=yoffset,
            kern=kern,
            currentCutoff=currentCutoff,
            skipInit=skipInit,
            scalingFactor=scalingFactor
        )
        self.conns.append(c)
        return c

    def updateSNN(self):
        for c in self.conns:
            c.updateConn()
            if type(c)==SNN.MultiGroupConn:
                for (g, idx), current in zip(c.postSynMap, c.postSynCurrent):
                    g.addCurrentToNeuron(current, idx)
            else:
                c.postSynGroup.addCurrent(c.postSynCurrent)

        for g in self.groups:
            g.resetSpikes()
            g.updateVoltage()
            g.resetCurrent()
            self.spikeCount += np.count_nonzero(g.spikes)

        if self.isCOBA:
            for c in self.conns:
                c.resetCurrent()

        self.t += 1

    class Conn:
        """
        Connectionn between two groups of neurons
        """

        def __init__(
            self,
            SNN,
            preSynGroup,
            postSynGroup,
            weights,
            tau=5,
            xoffset=0,
            yoffset=0,
            kern=None,
            currentCutoff=400,
            skipInit=False,
            scalingFactor=200,
            reduced_data=False
        ):
            """

            .. warning::
                current `weights` matrix is a mapping of the pulses that are
                applied to the network for a simulated hardware board
                And `weights` represent the target current for the physical
                boards

            """
            self.preSynGroup = preSynGroup
            self.postSynGroup = postSynGroup
            self.postSynCurrent = np.zeros(postSynGroup.N)
            self.SNN = SNN
            self.board = SNN.board
            self.tau = tau
            self.decayFactor = 1 - (1/self.tau) if self.SNN.isCOBA else np.exp(-1 / self.tau)
            self.scalingFactor = scalingFactor
            self.connG = np.zeros(postSynGroup.N)
            self.reduced_data = reduced_data

            if kern is None:
                self.kern = SNN.nextAvailKern
                SNN.nextAvailKern += 1
            else:
                self.kern = kern

            self.baseLineCount = 0
            self.minPhysCurrentPerSpike = 40 # phsyical current minimum
            self.vmmBaseline = None
            self.vmmStored = []

            self.xoffset = xoffset
            self.yoffset = yoffset

            # baseline current measurement
            #  note that if the current generated from a single column vRead
            #  is > currentCuttoff, that will mark the device as stuck and
            #  remove the current during the processConnnectionMatrics step
            self.weights = weights
            self.baseCurrentLevel = np.empty((self.preSynGroup.N, self.postSynGroup.N))
            self.currentCuttoff = currentCutoff
            self.stuckDevices = np.empty(
                (self.preSynGroup.N, self.postSynGroup.N), dtype=bool
            )

            if not skipInit:
                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    self.initWeights(weights)
                else:
                    self.initWeightsHardware(weights)

            self.postSynCurrentStored = []
            self.postSynGStored = []
            self.gImpulseStored = []
            self.storeIndex = 0

            self.measureBaseCurrents()
            print(self.stuckDevices)
            print(self.baseCurrentLevel)

            # baseCurrentLevels don't match the weights, often
            #  with vmm_kernel_forward the device measurements are
            #  significantly lower, but consistent
            # Thus we will create an average difference between the
            #  target weight and measured base which we can add to physical
            #  devices later
            # vmmFix will give an avg difference between target and measurement
            #  and will be added for each spike that occurred
            if not isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                update = 0
                count = 0
                for i in range(self.preSynGroup.N):
                    for j in range(self.postSynGroup.N):
                        if self.stuckDevices[i][j]:
                            continue
                        print(f"W:{self.weights[i][j]}\ti:{self.baseCurrentLevel[i][j]}")
                        error = self.weights[i][j] - self.baseCurrentLevel[i][j]
                        update += error
                        count += 1
                print(f"update:{update}\tcount:{count}")

                if count > 0:
                    update /= count
                    self.vmmFix = update 
                else:
                    self.vmmFix = 0


        def getParams(self):
            """Get parameters defining the connection"""
            params = {'preSynGroup':self.SNN.groups.index(self.preSynGroup),
                        'postSynGroup':self.SNN.groups.index(self.postSynGroup),
                        'tau':self.tau,
                        'decayFactor':self.decayFactor,
                        'scalingFactor':self.scalingFactor,
                        'kern':self.kern,
                        'xoffset':self.xoffset,
                        'yoffset':self.yoffset,
                        'baseCurrent':self.baseCurrentLevel,
                        'currentCuttoff':self.currentCuttoff,
                        'stuckDevices':self.stuckDevices}
            return params

        def processConnectionMatrix(self, readvolt, spikes, rawCurrent=False):
            """handle the vmm_kernel_forward call and process the measured
            currents into currents that will be added to the neuron model

            This involves removing stuck devices. Note that spikes can be
            set to None to skip over this process (used in the initial
            device measurement)
            """
            vmm_back = read_array.vmm_kernel_forward(
                self.board,
                self.kern,
                readvolt,
                vgate=self.SNN.vgate,
                vref=self.SNN.vref,
                weight_shape=[self.preSynGroup.N, self.postSynGroup.N],
                xoffset=self.xoffset,
                yoffset=self.yoffset,
            )
            if rawCurrent:
                return vmm_back[self.yoffset : self.yoffset + self.postSynGroup.N]
            
            self.vmmStored.append(vmm_back.copy())
            
            lowCurrent = 4.54215116e-06
            numSpikes = np.sum(spikes)
            parallelErrorBase = 7.57025180E-07
            parallelError = 0 if numSpikes <= 1 else (numSpikes-1) * parallelErrorBase
            currentImpulse = []
            
            for index, i in enumerate(
                vmm_back[self.yoffset : self.postSynGroup.N + self.yoffset]
            ):
                if spikes is not None:
                    stuckDevSubset = self.stuckDevices[:, index]
                    stuckDevInUse = np.logical_and(stuckDevSubset, spikes)
                    stuckCurrent = np.sum(self.baseCurrentLevel[stuckDevInUse, index])
                    i -= stuckCurrent

                if i == 0:
                    currentImpulse.append(0)
                    continue
                
                currentImpulse.append( (i - lowCurrent*numSpikes - parallelError) * self.scalingFactor)

            return np.array(currentImpulse)

        def processConnectionMatrixHardware(self, readvolt, spikes, rawCurrent=False):
            """This is the main function that interacts with the hardware
            using the `vmm_kernel_forward` which essentially does a matrix
            multiplication operation

            Args:
                readvolt (list[float]): list of col voltages
                spikes (list[bool]): list of which neurons firing (to reduce noise)
                rawCurrent (bool): skips the post processing

            Returns:
                (list[float]): (un)processesed hardware current

            """
            numSpikes = np.count_nonzero(spikes)
            if numSpikes == 0 and rawCurrent == False and self.baseLineCount >= 10:
                # we can skip a hardware read if:
                #  there are no spikes to process
                #  we are not looking for raw current values
                #  we are still in the process of measuring the baseline current
                self.vmmStored.append([0]*self.board.ydim)
                return [0] * self.postSynGroup.N

            col_read_codes = [self.board.dac_invertvout(abs(v)) for v in readvolt]
            vmm_back = hrw.vmm_kernel_forward(
                self.board,
                self.kern,
                col_read_codes=col_read_codes,
                gate_code=self.board.dac_invertvout(abs(self.SNN.vref + 3.3)),
                ref_code=self.board.dac_invertvout(abs(self.SNN.vref)),
                ground_code=self.board.dac_invertvout(abs(self.board.vground)),
                weight_shape=[self.preSynGroup.N, self.postSynGroup.N],
                col_offset=self.xoffset,
                row_offset=self.yoffset,
                pulse_len=prm.read_pulse_len,
                configure=True,
            )
            if rawCurrent:
                return vmm_back[self.yoffset : self.yoffset + self.postSynGroup.N]

            self.vmmStored.append(vmm_back.copy())

            if self.baseLineCount == 0:
                self.vmmBaseline = vmm_back
                self.baseLineCount += 1
            elif self.baseLineCount < 10:
                tmp = []
                for i in range(len(self.vmmBaseline)):
                    tmp.append(
                        (self.vmmBaseline[i] * self.baseLineCount + vmm_back[i])
                        / (self.baseLineCount + 1)
                    )
                self.vmmBaseline = tmp
                self.baseLineCount += 1

            currentImpulse = []
            minCurrentThreshold = self.minPhysCurrentPerSpike * numSpikes
            for i in range(self.postSynGroup.N):
                if spikes is not None:
                    stuckDevSubset = self.stuckDevices[:, i]
                    stuckDevInUse = np.logical_and(stuckDevSubset, spikes)
                    stuckCurrent = np.sum(self.baseCurrentLevel[stuckDevInUse, i])

                # the cleaned current takes into account 4 factors
                # 1. the raw vmm current from the hardware
                # 2. the baseline current measured at the beginning which corresponds to 0 spikes
                # 3. the current from any stuck devices which we want to remove
                # 4. the vmmFix which is an avg correction factor to account for the difference between the measured baseline and target weights
                vmm_cleaned = (
                    vmm_back[i + self.yoffset]
                    - self.vmmBaseline[i + self.yoffset]
                    - stuckCurrent
                    + (self.vmmFix * numSpikes)
                )

                vmm_reduced = vmm_cleaned - minCurrentThreshold
                if vmm_reduced <= 0:
                    currentImpulse.append(0)
                else:
                    currentImpulse.append(vmm_reduced * self.scalingFactor)

            return np.array(currentImpulse)

        def updateConn(self):
            # get the currents from the device array
            readvolt = np.ones(self.board.xdim) * self.SNN.vref
            spikeColumns = np.zeros(self.board.xdim, dtype=bool)
            spikeColumns[
                self.xoffset : self.preSynGroup.N + self.xoffset
            ] = self.preSynGroup.spikes
            readvolt[spikeColumns] += (
                np.ones(self.board.xdim)[spikeColumns] * self.SNN.vread
            )

            if self.SNN.isCOBA:
                # conductance mode
                self.connG *= self.decayFactor

                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    gImpulse = self.processConnectionMatrix(
                        readvolt, self.preSynGroup.spikes
                    )
                else:
                    gImpulse = self.processConnectionMatrixHardware(
                        readvolt, self.preSynGroup.spikes
                    )

                # note we split exc and inh due to the difference in reversal
                #  potential for the connection
                if self.preSynGroup.isExc: 
                    self.connG += gImpulse 
                    self.postSynCurrent -= self.connG * self.postSynGroup.V
                else:
                    self.connG -= gImpulse
                    self.postSynCurrent += self.connG * (self.postSynGroup.V + 70.0)

                self.gImpulseStored.append(gImpulse)
                self.postSynCurrentStored.append(self.postSynCurrent.copy())
                if not self.reduced_data:
                    self.postSynGStored.append(self.connG.copy())
            else:
                # current mode
                self.postSynCurrent *= self.decayFactor
                
                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    currentImpulse = self.processConnectionMatrix(
                        readvolt, self.preSynGroup.spikes
                    )
                else:
                    currentImpulse = self.processConnectionMatrixHardware(
                        readvolt, self.preSynGroup.spikes
                    )

                if not self.preSynGroup.isExc: 
                    currentImpulse *= -1

                self.postSynCurrent += currentImpulse
                self.postSynCurrent = np.clip(self.postSynCurrent, 0, 600)
                self.postSynCurrentStored.append(self.postSynCurrent.copy())

        def initWeights(self, weights):
            assert isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim)
            assert weights.shape[0] + self.xoffset <= self.board.xdim
            assert weights.shape[1] + self.yoffset <= self.board.ydim

            self.board.setrefopamp(self.board.dac_invertvout(abs(self.SNN.vref)))
            self.board.set_kernel(self.kern)
            for x in range(weights.shape[0]):
                weight_vec = weights[x].astype(np.int32).tolist()
                row_pulses = [0 for i in range(self.board.ydim)]
                col_pulses = [0 for i in range(self.board.xdim)]

                col_pulses[self.xoffset + x] = -1*max(weight_vec)  # set pulse for this row
                row_pulses[self.yoffset : len(weight_vec) + self.yoffset] = weight_vec  # set pulses for weights of this row

                # y_vec = np.zeros(self.board.ydim, dtype=np.int32)
                # y_vec[
                #     self.yoffset : len(weight_vec) + self.yoffset
                # ] = weight_vec  # set pulses
                # for weights of this row
                # x_vec = np.zeros(self.board.xdim, dtype=np.int32)
                # x_vec[x + self.xoffset] = -1

                outerproduct.outer_product(
                    self.board,
                    self.SNN.vset,
                    self.SNN.vreset,
                    self.SNN.vgate,
                    row_pulses,
                    col_pulses,
                    self.SNN.vgate,
                )

            reads = read_array.read_kernel(
                self.board,
                self.kern,
                self.SNN.vread,
                self.SNN.vgate,
                self.SNN.vref,
                weight_shape=[self.preSynGroup.N, self.postSynGroup.N],
                xoffset=self.xoffset,
                yoffset=self.yoffset,
                configure=True,
            )
            print("READING")
            print(reads)

        def initWeightsHardware(self, weights):
            assert isinstance(self.board, daffodillib.Board.controller.Daffodil_Phys)

            for x in range(len(weights)):
                for y in range(len(weights[x])):
                    # note this is a naive method for the mapping of weights to devices
                    #  given that numerous devices may not work, other tools (such as
                    #  avoiding particular columns/rows may improve this methodology)
                    voltagelst, setcurrent, status = hrw.set_target(
                        self.board,
                        prm=prm,
                        kernel=self.kern,
                        x=x + self.xoffset,
                        y=y + self.yoffset,
                        vcol=prm.reset_vcol,
                        vrow=prm.set_vrow,
                        vgate=prm.reset_vgate,
                        tc=weights[x][y],
                        form=True,
                        set_current=True,
                        swfix_en=False,
                    )

        def measureBaseCurrents(self):
            """Get a base reading to correspond to the
            generated vmm current for any given input spike
            The updateConn function gives a base where
            we need to set the readVolts and then call the
            corresponding processMatrix method for the board
            """

            for nID in range(self.preSynGroup.N):
                readvolt = np.ones(self.board.xdim) * self.SNN.vref
                readvolt[self.xoffset + nID] += self.SNN.vread

                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    currentImpulse = np.array(
                        self.processConnectionMatrix(readvolt, spikes=None, rawCurrent=True)
                    )
                else:
                    currentImpulse = np.array(
                        self.processConnectionMatrixHardware(
                            readvolt, self.preSynGroup.spikes, rawCurrent=True
                        )
                    )

                self.stuckDevices[nID, :] = currentImpulse > self.currentCuttoff
                self.baseCurrentLevel[nID, :] = currentImpulse

        def injectCurrent(self, current):
            assert len(current) == len(self.postSynCurrent)
            self.postSynCurrent += current

        def resetCurrent(self):
            self.postSynCurrent = np.zeros(self.postSynGroup.N)

        def generatePostSynapticCurrentPlot(
            self, neuronID=None, filename="postSynCurrent"
        ):
            iData = np.array(self.postSynCurrentStored).T
            plt.figure(figsize=(3, 3))

            for i in range(len(iData)):
                if neuronID is not None and neuronID != i:
                    continue
                plt.plot(iData[i], label=f"N{i}")
            plt.xlabel("Time (ms)")
            plt.ylabel("Current")
            plt.title(f"file:{filename}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filename + ".png", dpi=300)
            plt.close()

            with open(filename + ".pkl", "wb") as f:
                pickle.dump(iData, f)

        def generateVMMPlot(self, neuronID=None, filename="vmm_kernel_forward"):
            iData = np.array(self.vmmStored).T[
                self.yoffset : self.postSynGroup.N + self.yoffset, :
            ]
            plt.figure(figsize=(3, 3))

            for i in range(len(iData)):
                if neuronID is not None and neuronID != i:
                    continue
                plt.plot(iData[i], label=f"N{i}")
            plt.xlabel("Time (ms)")
            plt.ylabel("VMM Current (uA)")
            plt.title(f"file:{filename}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filename + ".png", dpi=300)
            plt.close()

            with open(filename + ".pkl", "wb") as f:
                pickle.dump(iData, f)
        
        def generateGPlot(self, neuronID=None, filename="postSynG"):
            gData = np.array(self.postSynGStored).T
            plt.figure(figsize=(3, 3))

            for i in range(len(gData)):
                if neuronID is not None and neuronID != i:
                    continue
                plt.plot(gData[i], label=f"N{i}")
            plt.xlabel("Time (ms)")
            plt.ylabel("Conductance")
            plt.title(f"file:{filename}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filename + ".png", dpi=300)
            plt.close()

            with open(filename + ".pkl", "wb") as f:
                pickle.dump(gData, f)

        def saveData(self, filename="default"):
            filename += f'_{self.storeIndex:02d}'
            with open(filename+"_current.pkl", "wb") as f:
                pickle.dump(np.array(self.postSynCurrentStored).T, f)
            del self.postSynCurrentStored
            gc.collect()

            with open(filename+"_vmm.pkl","wb") as f:
                pickle.dump(np.array(self.vmmStored).T[
                        self.yoffset : self.postSynGroup.N + self.yoffset, :
                    ], f)
            del self.vmmStored
            gc.collect()
            
            with open(filename+'_gImpulse.pkl','wb') as f:
                pickle.dump(np.array(self.gImpulseStored).T, f)
            del self.gImpulseStored
            gc.collect()


            self.postSynCurrentStored = []
            self.vmmStored = []
            self.gImpulseStored = []

        def saveBaseCurrent(self, filename="base_current"):
            with open(filename + ".pkl", "wb") as f:
                pickle.dump( (self.baseCurrentLevel, self.stuckDevices), f)

    class MultiGroupConn:
        """
        Connectionn between two groups of neurons
        """

        def __init__(
            self,
            SNN,
            preSynMap,
            postSynMap,
            weights,
            tau=5,
            xoffset=0,
            yoffset=0,
            kern=None,
            currentCutoff=400,
            skipInit=False,
            scalingFactor=200,
            reduced_data=False
        ):
            """

            .. warning::
                current `weights` matrix is a mapping of the pulses that are
                applied to the network for a simulated hardware board
                And `weights` represent the target current for the physical
                boards

            Args:
                SNN (SNN): SNN object that this is a part of
                preSynMap ([(Group,int)]): List of (Group,index) tuples to ref presyn neurons
                postSynMap ([(group,int)]): List of (Group,index) tuples to ref postsyn neurons
                weights (np.array): weight matrix
                tau (int, optional): time constant of the connection. Defaults to 5.
                xoffset (int, optional): x offset on the board. Defaults to 0.
                yoffset (int, optional): y offset on the board. Defaults to 0.
                kern (int, optional): kernel index on the board. Defaults to None.
                currentCutoff (int, optional): cutoff current to mark device as stuck. Defaults to 400uA.
                skipInit (bool, optional): skip weight initialization. Defaults to False.
                scalingFactor (int, optional): scaling factor for the current from hardware to software. Defaults to 200.

            """
            self.preSynMap = preSynMap
            self.postSynMap = postSynMap
            self.preSynN = len(preSynMap)
            self.postSynN = len(postSynMap)
            self.postSynCurrent = np.zeros(self.postSynN)
            self.SNN = SNN
            self.board = SNN.board
            self.tau = tau
            self.decayFactor = 1 - (1/self.tau) if self.SNN.isCOBA else np.exp(-1 / self.tau)
            self.scalingFactor = scalingFactor
            self.connG = np.zeros(self.postSynN)
            self.reduced_data = reduced_data

            if kern is None:
                self.kern = SNN.nextAvailKern
                SNN.nextAvailKern += 1
            else:
                self.kern = kern

            self.baseLineCount = 0
            self.minPhysCurrentPerSpike = 40 # phsyical current minimum
            self.vmmBaseline = None
            self.vmmStored = []

            self.xoffset = xoffset
            self.yoffset = yoffset

            # baseline current measurement
            #  note that if the current generated from a single column vRead
            #  is > currentCuttoff, that will mark the device as stuck and
            #  remove the current during the processConnnectionMatrics step
            self.weights = weights
            self.baseCurrentLevel = np.empty((self.preSynN, self.postSynN))
            self.currentCuttoff = currentCutoff
            self.stuckDevices = np.empty(
                (self.preSynN, self.postSynN), dtype=bool
            )

            if not skipInit:
                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    self.initWeights(weights)
                else:
                    self.initWeightsHardware(weights)

            self.postSynCurrentStored = []
            self.postSynGStored = []
            self.gImpulseStored = []
            self.storeIndex = 0

            print("MEASURE BASE CURRENT")
            self.measureBaseCurrents()
            print(self.stuckDevices)
            print(self.baseCurrentLevel)

            # baseCurrentLevels don't match the weights, often
            #  with vmm_kernel_forward the device measurements are
            #  significantly lower, but consistent
            # Thus we will create an average difference between the
            #  target weight and measured base which we can add to physical
            #  devices later
            # vmmFix will give an avg difference between target and measurement
            #  and will be added for each spike that occurred
            if not isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                update = 0
                count = 0
                for i in range(self.preSynN):
                    for j in range(self.postSynN):
                        if self.stuckDevices[i][j]:
                            continue
                        error = self.weights[i][j] - self.baseCurrentLevel[i][j]
                        error = self.weights[i][j] - self.baseCurrentLevel[i][j]
                        update += error
                        count += 1
                print(f"update:{update}\tcount:{count}")

                if count > 0:
                    update /= count
                    self.vmmFix = update 
                else:
                    self.vmmFix = 0

        def getParams(self):
            """Get parameters defining the connection"""
            params = {'preSynMap':[(self.SNN.groups.index(g), idx) for (g, idx) in self.preSynMap],
                        'postSynMap':[(self.SNN.groups.index(g), idx) for (g, idx) in self.postSynMap],
                        'tau':self.tau,
                        'decayFactor':self.decayFactor,
                        'scalingFactor':self.scalingFactor,
                        'kern':self.kern,
                        'xoffset':self.xoffset,
                        'yoffset':self.yoffset,
                        'baseCurrent':self.baseCurrentLevel,
                        'currentCuttoff':self.currentCuttoff,
                        'stuckDevices':self.stuckDevices}
            return params

        def processConnectionMatrix(self, readvolt, spikes, rawCurrent=False):
            """handle the vmm_kernel_forward call and process the measured
            currents into currents that will be added to the neuron model

            This involves removing stuck devices. Note that spikes can be
            set to None to skip over this process (used in the initial
            device measurement)
            """
            vmm_back = read_array.vmm_kernel_forward(
                self.board,
                self.kern,
                readvolt,
                vgate=self.SNN.vgate,
                vref=self.SNN.vref,
                weight_shape=[self.preSynN, self.postSynN],
                xoffset=self.xoffset,
                yoffset=self.yoffset,
            )
            if rawCurrent:
                return vmm_back[self.yoffset : self.yoffset + self.postSynN]
            
            self.vmmStored.append(vmm_back.copy())

            lowCurrent = 4.54215116e-06
            numSpikes = np.sum(spikes)
            parallelErrorBase = 7.57025180E-07
            parallelError = 0 if numSpikes <= 1 else (numSpikes-1) * parallelErrorBase
            currentImpulse = []
            
            for index, i in enumerate(
                vmm_back[self.yoffset : self.postSynN + self.yoffset]
            ):
                if spikes is not None:
                    stuckDevSubset = self.stuckDevices[:, index]
                    stuckDevInUse = np.logical_and(stuckDevSubset, spikes)
                    stuckCurrent = np.sum(self.baseCurrentLevel[stuckDevInUse, index])
                    i -= stuckCurrent

                if i == 0:
                    currentImpulse.append(0)
                    continue
                
                currentImpulse.append((i - numSpikes*lowCurrent - parallelError) * self.scalingFactor)

            return np.array(currentImpulse)

        def processConnectionMatrixHardware(self, readvolt, spikes, rawCurrent=False):
            """This is the main function that interacts with the hardware
            using the `vmm_kernel_forward` which essentially does a matrix
            multiplication operation

            Args:
                readvolt (list[float]): list of col voltages
                spikes (list[bool]): list of which neurons firing (to reduce noise)
                rawCurrent (bool): skips the post processing

            Returns:
                (list[float]): (un)processesed hardware current

            """
            numSpikes = np.count_nonzero(spikes)
            if numSpikes == 0 and rawCurrent == False and self.baseLineCount >= 10:
                # we can skip a hardware read if:
                #  there are no spikes to process
                #  we are not looking for raw current values
                #  we are still in the process of measuring the baseline current
                self.vmmStored.append([0]*self.board.ydim)
                return [0] * self.postSynN

            col_read_codes = [self.board.dac_invertvout(abs(v)) for v in readvolt]
            vmm_back = hrw.vmm_kernel_forward(
                self.board,
                self.kern,
                col_read_codes=col_read_codes,
                gate_code=self.board.dac_invertvout(abs(self.SNN.vref + 3.3)),
                ref_code=self.board.dac_invertvout(abs(self.SNN.vref)),
                ground_code=self.board.dac_invertvout(abs(self.board.vground)),
                weight_shape=[self.preSynN, self.postSynN],
                col_offset=self.xoffset,
                row_offset=self.yoffset,
                pulse_len=prm.read_pulse_len,
                configure=True,
            )
            if rawCurrent:
                return vmm_back[self.yoffset : self.yoffset + self.postSynN]

            self.vmmStored.append(vmm_back.copy())

            if self.baseLineCount == 0:
                self.vmmBaseline = vmm_back
                self.baseLineCount += 1
            elif self.baseLineCount < 10:
                tmp = []
                for i in range(len(self.vmmBaseline)):
                    tmp.append(
                        (self.vmmBaseline[i] * self.baseLineCount + vmm_back[i])
                        / (self.baseLineCount + 1)
                    )
                self.vmmBaseline = tmp
                self.baseLineCount += 1

            currentImpulse = []
            minCurrentThreshold = self.minPhysCurrentPerSpike * numSpikes
            for i in range(self.postSynN):
                if spikes is not None:
                    stuckDevSubset = self.stuckDevices[:, i]
                    stuckDevInUse = np.logical_and(stuckDevSubset, spikes)
                    stuckCurrent = np.sum(self.baseCurrentLevel[stuckDevInUse, i])

                # the cleaned current takes into account 4 factors
                # 1. the raw vmm current from the hardware
                # 2. the baseline current measured at the beginning which corresponds to 0 spikes
                # 3. the current from any stuck devices which we want to remove
                # 4. the vmmFix which is an avg correction factor to account for the difference between the measured baseline and target weights
                vmm_cleaned = (
                    vmm_back[i + self.yoffset]
                    - self.vmmBaseline[i + self.yoffset]
                    - stuckCurrent
                    + (self.vmmFix * numSpikes)
                )
    
                vmm_reduced = vmm_cleaned - minCurrentThreshold
                if vmm_reduced <= 0:
                    currentImpulse.append(0)
                else:
                    currentImpulse.append(vmm_reduced * self.scalingFactor)

            return np.array(currentImpulse)

        def updateConn(self):
            # get the currents from the device array
            readvolt = np.ones(self.board.xdim) * self.SNN.vref
            spikeColumns = np.zeros(self.board.xdim, dtype=bool)
            spikeColumns[
                self.xoffset : self.preSynN + self.xoffset
            ] = [g.spikes[idx] for (g, idx) in self.preSynMap] # remapping of presyn spikes
            preSpikes = [g.spikes[idx] for (g, idx) in self.preSynMap]
            readvolt[spikeColumns] += (
                np.ones(self.board.xdim)[spikeColumns] * self.SNN.vread
            )

            if self.SNN.isCOBA:
                # conductance mode
                self.connG *= self.decayFactor

                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    gImpulse = self.processConnectionMatrix(
                        readvolt, preSpikes
                    )
                else:
                    gImpulse = self.processConnectionMatrixHardware(
                        readvolt, preSpikes
                    )

                # note we split exc and inh due to the difference in reversal
                #  potential for the connection
                i = 0
                # print(f"preSpikes: {preSpikes}")
                # print(f"gSyn: {self.scalingFactor}")
                # print(f"gImpulse: {gImpulse}")
                for (preG,prei),(postG,posti) in zip(self.preSynMap,self.postSynMap):
                    if preG.isExc:
                        self.connG[i] += gImpulse[i]
                        self.postSynCurrent[i] -= self.connG[i] * postG.V[posti]
                    else:
                        self.connG[i] -= gImpulse[i]
                        self.postSynCurrent[i] += self.connG[i] * (postG.V[posti]+70.0)
                    i += 1

                self.gImpulseStored.append(gImpulse)
                self.postSynCurrentStored.append(self.postSynCurrent.copy())
                if not self.reduced_data:
                    self.postSynGStored.append(self.connG.copy())
            else:
                # current mode
                self.postSynCurrent *= self.decayFactor
                
                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    currentImpulse = self.processConnectionMatrix(
                        readvolt, preSpikes
                    )
                else:
                    currentImpulse = self.processConnectionMatrixHardware(
                        readvolt, preSpikes
                    )

                i = 0
                for (preG,prei),(postG,posti) in zip(self.preSynMap,self.postSynMap):
                    multipler = 1 if preG.isExc else -1
                    self.postSynCurrent[i] += (currentImpulse[i]*multipler)
                    self.postSynCurrent[i] = np.clip(self.postSynCurrent[i],0,600)

                self.postSynCurrentStored.append(self.postSynCurrent.copy())

        def initWeights(self, weights):
            assert isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim)
            assert weights.shape[0] + self.xoffset <= self.board.xdim
            assert weights.shape[1] + self.yoffset <= self.board.ydim

            self.board.setrefopamp(self.board.dac_invertvout(abs(self.SNN.vref)))
            self.board.set_kernel(self.kern)
            for x in range(weights.shape[0]):
                weight_vec = weights[x].astype(np.int32).tolist()
                y_vec = np.zeros(self.board.ydim, dtype=np.int32)
                y_vec[
                    self.yoffset : len(weight_vec) + self.yoffset
                ] = weight_vec  # set pulses
                # for weights of this row
                x_vec = np.zeros(self.board.xdim, dtype=np.int32)
                x_vec[x + self.xoffset] = -1

                outerproduct.outer_product(
                    self.board,
                    self.SNN.vset,
                    self.SNN.vreset,
                    self.SNN.vgate,
                    y_vec.tolist(),
                    x_vec.tolist(),
                    self.SNN.vgate,
                )

            reads = read_array.read_kernel(
                self.board,
                self.kern,
                self.SNN.vread,
                self.SNN.vgate,
                self.SNN.vref,
                weight_shape=[self.preSynN, self.postSynN],
                xoffset=self.xoffset,
                yoffset=self.yoffset,
                configure=True,
            )
            print("READING")
            print(reads)

        def initWeightsHardware(self, weights):
            assert isinstance(self.board, daffodillib.Board.controller.Daffodil_Phys)

            for x in range(len(weights)):
                for y in range(len(weights[x])):
                    # note this is a naive method for the mapping of weights to devices
                    #  given that numerous devices may not work, other tools (such as
                    #  avoiding particular columns/rows may improve this methodology)
                    voltagelst, setcurrent, status = hrw.set_target(
                        self.board,
                        prm=prm,
                        kernel=self.kern,
                        x=x + self.xoffset,
                        y=y + self.yoffset,
                        vcol=prm.reset_vcol,
                        vrow=prm.set_vrow,
                        vgate=prm.reset_vgate,
                        tc=weights[x][y],
                        form=True,
                        set_current=True,
                        swfix_en=False,
                    )

        def measureBaseCurrents(self):
            """Get a base reading to correspond to the
            generated vmm current for any given input spike
            The updateConn function gives a base where
            we need to set the readVolts and then call the
            corresponding processMatrix method for the board
            """

            for nID in range(self.preSynN):
                readvolt = np.ones(self.board.xdim) * self.SNN.vref
                readvolt[self.xoffset + nID] += self.SNN.vread

                if isinstance(self.board, daffodillib.Board.controller.Daffodil_Sim):
                    currentImpulse = np.array(
                        self.processConnectionMatrix(readvolt, spikes=None, rawCurrent=True)
                    )
                else:
                    currentImpulse = np.array(
                        self.processConnectionMatrixHardware(
                            readvolt, [g.spikes[i] for (g,i) in self.preSynMap], rawCurrent=True
                        )
                    )

                self.stuckDevices[nID, :] = currentImpulse > self.currentCuttoff
                self.baseCurrentLevel[nID, :] = currentImpulse

        def injectCurrent(self, current):
            assert len(current) == len(self.postSynCurrent)
            self.postSynCurrent += current

        def resetCurrent(self):
            self.postSynCurrent = np.zeros(self.postSynN)

        def generatePostSynapticCurrentPlot(
            self, neuronID=None, filename="postSynCurrent"
        ):
            iData = np.array(self.postSynCurrentStored).T
            plt.figure(figsize=(3, 3))

            for i in range(len(iData)):
                if neuronID is not None and neuronID != i:
                    continue
                plt.plot(iData[i], label=f"N{i}")
            plt.xlabel("Time (ms)")
            plt.ylabel("Current")
            plt.title(f"file:{filename}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filename + ".png", dpi=300)
            plt.close()

            with open(filename + ".pkl", "wb") as f:
                pickle.dump(iData, f)

        def generateVMMPlot(self, neuronID=None, filename="vmm_kernel_forward"):
            iData = np.array(self.vmmStored).T[
                self.yoffset : self.postSynN + self.yoffset, :
            ]
            plt.figure(figsize=(3, 3))

            for i in range(len(iData)):
                if neuronID is not None and neuronID != i:
                    continue
                plt.plot(iData[i], label=f"N{i}")
            plt.xlabel("Time (ms)")
            plt.ylabel("VMM Current (uA)")
            plt.title(f"file:{filename}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filename + ".png", dpi=300)
            plt.close()

            with open(filename + ".pkl", "wb") as f:
                pickle.dump(iData, f)
        
        def generateGPlot(self, neuronID=None, filename="postSynG"):
            gData = np.array(self.postSynGStored).T
            plt.figure(figsize=(3, 3))

            for i in range(len(gData)):
                if neuronID is not None and neuronID != i:
                    continue
                plt.plot(gData[i], label=f"N{i}")
            plt.xlabel("Time (ms)")
            plt.ylabel("Conductance")
            plt.title(f"file:{filename}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filename + ".png", dpi=300)
            plt.close()

            with open(filename + ".pkl", "wb") as f:
                pickle.dump(gData, f)

        def saveData(self, filename="default"):
            filename += f'_{self.storeIndex:02d}'

            with open(filename+"_current.pkl", "wb") as f:
                pickle.dump(np.array(self.postSynCurrentStored).T, f)
            del self.postSynCurrentStored
            gc.collect()


            with open(filename+"_vmm.pkl","wb") as f:
                pickle.dump(np.array(self.vmmStored).T[
                        self.yoffset : self.postSynN + self.yoffset, :
                    ], f)
            del self.vmmStored
            gc.collect()

            with open(filename+'_gImpulse.pkl','wb') as f:
                pickle.dump(np.array(self.gImpulseStored).T, f)
            del self.gImpulseStored
            gc.collect()

            self.postSynCurrentStored = []
            self.vmmStored = []
            self.gImpulseStored = []
            self.storeIndex += 1

        def saveBaseCurrent(self, filename="base_current"):
            with open(filename + ".pkl", "wb") as f:
                pickle.dump( (self.baseCurrentLevel, self.stuckDevices), f)

    class Group:
        """
        group of 9-parameter Izhikevich neurons governed by

        .. math::
            \frac{dV}{dt}=(k(V-V_{rest})(V-V_{thresh})-u+I)/C

            \frac{dU}{dt}=a(b(V-V_{rest})-U)

            V>V_{peak} \rightarrow V=V_{reset}

            V>V_{peak} \rightarrow U=U+d

        """

        def __init__(self, SNN, a, b, d, k, C, vThresh, vRest, vPeak, vReset, isExc, N, delayMax=1, delayType='Constant'):
            self.SNN = SNN
            self.a = a
            self.b = b
            self.d = d
            self.k = k
            self.C = C
            self.vThresh = vThresh
            self.vRest = vRest
            self.vPeak = vPeak
            self.vReset = vReset
            self.isExc = isExc
            self.N = N
            self.timeStep = 1

            self.V = np.ones(N) * vRest  # voltage of all neurons
            self.U = np.zeros(N)  # recover var for all neurons
            self.dV = np.zeros(N)
            self.dU = np.zeros(N)
            self.inputCurrent = np.zeros(N)
            self.spikes = np.zeros(N, dtype=bool)
            self.spikesFound = self.spikes
            self.delayMax = delayMax
            self.delayType = delayType
            if delayMax > 0:
                self.spikesDelay = deque([self.spikes]*self.delayMax)
                if delayType == 'RandomConstant':
                    self.delayTimes = np.random.randint(0,high=delayMax,size=N)

            self.Vstored = []
            self.Ustored = []
            self.spikesStored = []

        def getParams(self):
            """Get the parameters for the 9-param group"""
            params = {'a':self.a,
                        'b':self.b,
                        'd':self.d,
                        'k':self.k,
                        'C':self.C,
                        'vThresh':self.vThresh,
                        'vRest':self.vRest,
                        'vReset':self.vReset,
                        'isExc':self.isExc,
                        'N':self.N,
                        'timeStep':self.timeStep,
                        'index':self.SNN.groups.index(self)}
            return params

        def handleSpikeDelay(self, spikesFound):
            # insert spikes
            if self.delayType == 'Constant':
                self.spikesDelay.append(spikesFound)

            elif self.delayType == 'Random':
                for i in range(self.N):
                    if spikesFound[i]:
                        delay = random.randint(0, self.delayMax-1)
                        self.spikesDelay[delay][i] = True
                self.spikesDelay.append(np.zeros(self.N, dtype=bool))

            elif self.delayType =='RandomConstant':
                for i in range(self.N):
                    if spikesFound[i]:
                        self.spikesDelay[self.delayTimes[i]][i] = True
                self.spikesDelay.append(np.zeros(self.N, dtype=bool))        
            else:
                print('ERROR UNHANDLED DELAY TYPE!!!')            

            return self.spikesDelay.popleft()

        def updateVoltage(self):
            self.dV = (
                self.k * (self.V - self.vRest) * (self.V - self.vThresh)
                - self.U
                + self.inputCurrent
            ) / self.C
            self.dU = self.a * (self.b * (self.V - self.vRest) - self.U)
            self.V += self.dV * self.timeStep
            self.U += self.dU * self.timeStep

            spikesFound = self.V > self.vPeak 
            self.V[spikesFound] = self.vReset
            self.U[spikesFound] += self.d

            self.Vstored.append(self.V.copy())
            self.Ustored.append(self.U.copy())

            if self.delayMax > 0:
                # we are hanlding 
                self.spikes = self.handleSpikeDelay(spikesFound)
            else:
                # no delay to handle
                self.spikes = spikesFound

            self.spikesStored.append(self.spikes.copy())

        def resetSpikes(self):
            self.spikes = np.zeros(self.N)

        def resetCurrent(self):
            self.inputCurrent = np.zeros(self.N)

        def addCurrent(self, current):
            assert len(current) == len(self.inputCurrent)
            self.inputCurrent += current

        def addCurrentToNeuron(self, current, idx):
            self.inputCurrent[int(idx)] += current

        def generateVoltagePlot(self, neuronID=None, filename="voltage", figsize=(3,3)):
            vData = np.array(self.Vstored).T
            plt.figure(figsize=figsize)

            for i in range(len(vData)):
                if neuronID is not None and neuronID != i:
                    continue
                plt.plot(vData[i], label=f"N{i}")
            plt.xlabel("Time (ms)")
            plt.ylabel("Voltage (mV)")
            plt.title(f"file:{filename}")
            # plt.ylim(-120,50)
            plt.legend()
            plt.tight_layout()
            plt.savefig(filename + ".png", dpi=300)
            plt.close()

            with open(filename + ".pkl", "wb") as f:
                pickle.dump(vData, f)

        def saveData(self, filename="default"):
            with open(filename + "_voltage.pkl", "wb") as f:
                pickle.dump(np.array(self.Vstored).T, f)
            
            with open(filename + "_spikes.pkl","wb") as f:
                pickle.dump(np.array(self.spikesStored).T, f)
    
    class SpikeGen:
        """
        group of spike generators
        """

        def __init__(self, SNN, spikeTimesNeurons, isExc, N):
            """Add a spike generator group to the network

            Args:
                spikeTimesNeurons (list[(int, int)]: list of tupes (time, NeuronID)
                    for each spike that should be generated

                isExc (bool): is the group excitatory

                N (int): number of neurons in group
            """
            assert max([n for (t,n) in spikeTimesNeurons]) <= N

            self.spikeTimesNeurons = spikeTimesNeurons
            self.SNN = SNN
            self.isExc = isExc
            self.N = N
            self.timeStep = 1

            self.inputCurrent = np.zeros(N)
            self.spikes = np.zeros(N, dtype=bool)

            self.maxT = max([t for (t,n) in spikeTimesNeurons])

            self.spikeArr = np.zeros((N,self.maxT+1), dtype=bool)
            for (t,n) in spikeTimesNeurons:
                self.spikeArr[n,t] = True

            self.spikesStored = []

        def getParams(self):
            """Get the parameters defining the SpikeGen group"""
            params = {'spikeTimesNeurons':self.spikeTimesNeurons,
                        'isExc':self.isExc,
                        'N':self.N,
                        'spikeArr':self.spikeArr,
                        'index':self.SNN.groups.index(self)}
            return params

        def updateVoltage(self):
            if self.SNN.t < self.maxT:
                self.spikes = self.spikeArr[:,self.SNN.t]
            self.spikesStored.append(self.spikes.copy())

        def resetSpikes(self):
            self.spikes = np.zeros(self.N)

        def resetCurrent(self):
            self.inputCurrent = np.zeros(self.N)

        def generateVoltagePlot(self, neuronID=None, filename=None,
                figsize=None):
            pass
