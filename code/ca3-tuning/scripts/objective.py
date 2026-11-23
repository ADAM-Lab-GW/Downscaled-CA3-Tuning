"""Objective function and additional functions for
optuna tuning of scaled network variants
This is meant to be used as the main base for
determining which networks are successful

See score for the main method
"""
from SimLogger import SimLogger, FigLogger
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy import stats
from scipy.fft import fft, fftfreq
from scipy.optimize import curve_fit

def silence_score(firing, params, trialTag, objDir='./data/obj', pltDir='./data/obj', reduceSpace=False):
    groupInfo = params.groupInfo
    simTime = params.simTime
    activityScore = 0 # tracking num of bins with activity
    binTime = 66 # time length for bins
    numBins = int(simTime/binTime)+1

    activityBins = {}
    for key in groupInfo.keys():
        activityBins[key] = []
        for i in range(numBins):
            activityBins[key].append(0)

    raster_x = []
    raster_y = []
    for (group, neuron, t) in firing:
        binNum = int(t/binTime)
        activityBins[group][binNum] += 1
        if group==0:
            raster_x.append(t)
            raster_y.append(neuron)

    numGroups = len(groupInfo.keys())

    activityScore = 0 # number of group bins that have activity
    scoreBins = int(1000/binTime) # only score the last 1sec of bins
    for b in range(numBins-scoreBins, numBins):
        for g in groupInfo.keys():
            if activityBins[g][b] > 0:
                activityScore += 1

    silence_score = (activityScore/(scoreBins*numGroups))**2

    if not reduceSpace:
        fig, axs = plt.subplots(1,1,figsize=(8, 4))
        plt.scatter(raster_x, raster_y, alpha=0.25, s=1.0)
        plt.axvspan((numBins-scoreBins)*binTime, numBins*binTime, ymin=0, ymax=max(raster_y), color='gold', alpha=0.25)
        plt.xlabel('Time (ms)')
        plt.ylabel('Neuron ID')
        plt.grid(True)
        plt.savefig(f'{pltDir}/{trialTag}_raster.png',dpi=300)
        plt.savefig(f'{pltDir}/{trialTag}_raster.svg')
        plt.clf()

    SimLogger.logNotes(f'{trialTag} SILENCE_SCORE = {silence_score}')
    SimLogger.saveObj(trialTag,'activityBins',activityBins,objFolder=objDir)
    
    return silence_score

def freq_range_score(trialTag, f_log, p_log, p_fit_log, rhythm_low, rhythm_high, pltDir='./data/obj', reduceSpace=False):
    """Freq range score creates a score based on a particular rhythm range (scores from 0 to 1)
    With the score being based on the peak frequency relative to a log-log linear fit
    The idea being that a more chaotic network would stay close to the log-log linear fit
    of FFT but periodic networks will have peaks that will be drastically above the standard

    Args:
        trialTag (str): unique trial identifier
        f_log (list(float)): list of the log of frequencies
        p_log (list(float)): list of the corresponding powers (log domain)
        p_fit_log (list(float)): list of the corresponding powers for the log-log fit
        rhythm_low (float): minimum frequency to consider for this rhythm
        rhythm_high (float): maximum frequency to consider for this rhythm
        pltDir (str): location to store plots
        reduceSpace (bool): reduce storage space (mainly by not generating graphs)
    """

    f = 10**f_log
    p = 10**p_log
    p_fit = 10**p_fit_log

    p_ratio_peak = 0
    f_peak = 0
    i_peak = 0
    p_ratio_x = [] # these two variables are exclusively
    p_ratio_y = [] #  for the plotting later

    for i in range(len(f)):
        if f[i] > rhythm_low and f[i] < rhythm_high:
            p_ratio_tmp = p[i]/p_fit[i]
            p_ratio_x.append(f[i])
            p_ratio_y.append(p_ratio_tmp)
            if p_ratio_peak<p_ratio_tmp:
                p_ratio_peak = p_ratio_tmp
                f_peak = f[i]
                i_peak = i

    SimLogger.logNotes(f'PEAK Freq: {f_peak}')
    SimLogger.logNotes(f'PEAK Power: {p[i]}')
    SimLogger.logNotes(f'PEAK Ratio: {p_ratio_peak}')

    # Final score is a linear value from 1-11 -> 0.0-1.0 and then a score of 1.0
    #  above a ratio of 11
    rangeScore = 0
    if p_ratio_peak > 1 and p_ratio_peak < 11:
        rangeScore = (p_ratio_peak-1)/10
    elif p_ratio_peak >= 11:
        rangeScore = 1.0

    if not reduceSpace:
        plt.title(f'{rhythm_low}-{rhythm_high}Hz : score={rangeScore:.4f}')
        plt.plot(p_ratio_x,p_ratio_y,label='ratio between raw and regression')
        plt.axvline(f_peak,ymin=min(p_ratio_y), ymax=max(p_ratio_y), color='red', label=f'PEAK: {f_peak:.2f}Hz')
        plt.legend()
        plt.xlabel('Frequency')
        plt.ylabel('Power Ratio (relative to fit)')
        plt.savefig(f'{pltDir}/{trialTag}_freq_{int(rhythm_low)}-{int(rhythm_high)}.png',dpi=300)
        plt.savefig(f'{pltDir}/{trialTag}_freq_{int(rhythm_low)}-{int(rhythm_high)}.svg')
        plt.clf()

    rangeDict = {}
    rangeDict['rangeScore'] = rangeScore
    rangeDict['f_peak'] = f_peak
    rangeDict['p_peak'] = p[i_peak]
    rangeDict['p_ratio_peak'] = p_ratio_peak
    return rangeDict

def periodicity_score(trialTag, avg_v,network = 'CA3', smooth_freq=10, cutoff_time=3000, objDir='./data/obj', pltDir='./data/obj', reduceSpace=False):
    """Score based on the periodicity
    This takes the average voltage trace, and then takes the fourier transform
    and create the spectral density analysis and smoothed
    Using the power, we find the peaks in the three ranges
    three rhythm bands
    1. beta  : 13-25Hz
    2. theta : 4-12Hz
    3. gamma : 25-100Hz

    Args:
        trialTag (str): trial tag (used for saving the plots/data)
        avg_v (list(float)): list of the average voltage over time of the simulation
        smooth_freq (int): number of bins averaged together for the freq smoothing (default 10)
        cutoff_time (int): time to start looking for periodic activity, esentially
            to skip over the transient period, in ms (default 1000 [ms])
        objDir (str): folder for where pickled objects will be saved
        pltDir (str): folder for where plots will be saved
        reduceSpace (bool): reduce the memory space (mainly by not generating graphs)
    """

    if not reduceSpace:
        # Plot the power spectrum density graph
        fig, axs = plt.subplots(1,1,figsize=(8, 4))
        plt.plot(range(len(avg_v)), avg_v)
        plt.xlabel('Time (ms)')
        plt.ylabel('Average Voltage (mV)')
        plt.grid(True)
        plt.savefig(f'{pltDir}/{trialTag}_avg_voltage.png',dpi=300)
        plt.savefig(f'{pltDir}/{trialTag}_avg_voltage.svg')
        plt.clf()

    avg_v = avg_v[cutoff_time:]

    frequencies = fft(avg_v)
    fft_v = fftfreq(len(avg_v), 1 / 1000)
    power = np.abs(fft_v)**2

    ps = np.abs(np.fft.fft(avg_v))**2

    time_step = 0.001 # 1 ms
    freqs = np.fft.fftfreq(len(avg_v), time_step)
    idx = np.argsort(freqs)

    ps = ps[idx]
    freqs = freqs[idx]

    for i in range(len(freqs)-smooth_freq):
        tmp = 0
        for b in range(smooth_freq):
            tmp += ps[i+b]
        ps[i] = tmp/smooth_freq

    if not reduceSpace:
        # Plot the power spectrum density graph
        fig, axs = plt.subplots(1,1,figsize=(8, 4))
        plt.plot(freqs, ps)
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Power Spectral Density')
        plt.title('Power Spectrum Density of Average Voltage')
        plt.grid(True)
        plt.xlim(0, 120)
        plt.ylim(1000, 1000000000)
        plt.yscale('log')
        plt.savefig(f'{pltDir}/{trialTag}_freq_smoothed.png',dpi=300)
        plt.savefig(f'{pltDir}/{trialTag}_freq_smoothed.svg')
        plt.clf()

    f = []
    p = []
    for i in range(len(freqs)):
        if freqs[i]>0 and freqs[i]<100:
            f.append(freqs[i])
            p.append(ps[i])

    SimLogger.saveObj(trialTag, 'freqs', f, objFolder=objDir)
    SimLogger.saveObj(trialTag, 'power', p, objFolder=objDir)

    # find a log-log domain linear regression
    def linear(f, M, B):
        return f*M + B
    f_log = np.log10(f)
    p_log = np.log10(p)
    popt, pcov = curve_fit(linear, f_log, p_log, p0=[-1,8])
    SimLogger.saveObj(trialTag, 'log-log_fit_popt', popt, objFolder=objDir)
    SimLogger.saveObj(trialTag, 'log-log_fit_pcov', pcov, objFolder=objDir)
    p_fit_log = linear(f_log, *popt)

    if not reduceSpace:
        plt.title(f'log-log fit p = {popt[0]:.2f}*f + {popt[1]:.2f}')
        plt.plot(f_log,p_fit_log,label='log-log linear fit')
        plt.plot(f_log, p_log, label='smoothed network')
        plt.legend()
        plt.xlabel('Frequency (log)')
        plt.ylabel('Power (log)')
        plt.savefig(f'{pltDir}/{trialTag}_freq_fit.png',dpi=300)
        plt.savefig(f'{pltDir}/{trialTag}_freq_fit.svg')
        plt.clf()

    theta_score = freq_range_score(trialTag, f_log, p_log, p_fit_log, 4, 12, pltDir=pltDir,reduceSpace=reduceSpace)
    beta_score = freq_range_score(trialTag, f_log, p_log, p_fit_log, 13, 25, pltDir=pltDir,reduceSpace=reduceSpace)
    gamma_score = freq_range_score(trialTag, f_log, p_log, p_fit_log, 25, 100, pltDir=pltDir,reduceSpace=reduceSpace)
    
    freq_scores = {}
    freq_scores['theta'] = theta_score
    freq_scores['beta'] = beta_score
    freq_scores['gamma'] = gamma_score
    SimLogger.saveObj(trialTag, 'freq_score_dict', freq_scores, objFolder=objDir)

    if network=='CA3':
        return 0.3*theta_score['rangeScore'] + 0.5*beta_score['rangeScore'] + 0.2*gamma_score['rangeScore']
    else: # DG
        return 0.35*theta_score['rangeScore'] + 0.15*beta_score['rangeScore'] + 0.5*gamma_score['rangeScore']


def firing_score(trialTag, firing_rate, params, base_params, objDir='./data/obj', reduceSpace=False):
    """Firing score to determine the score based on the firing rates of each neuron type
    and then determining if that frequency is similar to what it should be (biologically)
    
    """
    # how to handle the normalized pdf functions
    groupInfo = params.groupInfo
    numGroups = len(groupInfo.keys())

    firingRateScore = {}
    totalScore = 0
    for g in groupInfo.keys():
        baseFiringRate = base_params.firing_rate[g]

        pdf = stats.norm.pdf(firing_rate[g], loc=baseFiringRate, scale=baseFiringRate*0.1)
        firingRateScore[g] = pdf / stats.norm.pdf(baseFiringRate, loc=baseFiringRate, scale=baseFiringRate*0.1)
        totalScore += firingRateScore[g]

    SimLogger.saveObj(trialTag, 'firingRate', firing_rate, objFolder=objDir)
    SimLogger.saveObj(trialTag, 'firingScore', firingRateScore, objFolder=objDir)
    
    SimLogger.logNotes(f"READING WEIGHTED SCORE {params.weightedScore}")
    if(params.weightedScore):
        totalScore = 0
        for g in groupInfo.keys():
            SimLogger.logNotes(f"GROUP {g} SCORE: {firingRateScore[g]*params.groupWeighting[g]}")
            totalScore += firingRateScore[g]*params.groupWeighting[g]
    else:
        # equal weighting
        totalScore = totalScore/numGroups
    
    return totalScore

def changes_score(trialTag, params, base_params, objDir='./data/obj', reduceSpace=False):
    connInfo = params.connInfo

    conn_score = {}
    totalScore = 0
    for c in connInfo.keys():
        base_conn = base_params.connInfo[c]
        conn = params.connInfo[c]
        #meanG = base_conn['cond']
        sparse = base_conn['prob']
        #trialG = conn['cond']
        trialS = conn['prob']

        #pdf_g = stats.norm.pdf(trialG, loc=meanG, scale=meanG*0.1)
        #norm_pdf_g = pdf_g / stats.norm.pdf(meanG, loc=meanG, scale=meanG*0.1)

        pdf_s = stats.norm.pdf(trialS, loc=sparse, scale=sparse*0.1)
        norm_pdf_s = pdf_s / stats.norm.pdf(sparse, loc=sparse, scale=sparse*0.1)
        #conn_score[c] = (norm_pdf_g, norm_pdf_s)
        conn_score[c] = norm_pdf_s
        totalScore += norm_pdf_s

    numConns = len(connInfo.keys())
    SimLogger.saveObj(trialTag, 'change_score_dict', conn_score, objFolder=objDir)
    
    if(params.weightedScore):
        totalScore = 0
        for c in connInfo.keys():
            SimLogger.logNotes(f"CONN {c}: {conn_score[c]*params.connWeighting[c]}")
            totalScore += conn_score[c]*params.connWeighting[c]
    else:
        # equal weighting
        totalScore = totalScore/numConns

    return totalScore

def score(trialTag, avg_v, firing, firing_rate, params, base_params, network = 'CA3', objDir='./data/obj', pltDir='./data/obj', reduceSpace=False):
    """Determine the score of the network based on 4 weighted components
    1. Silence of the network
    2. Periodicity of the network
    3. Match firing rates
    4. Minimal changes from the biology

    Args:
        trialTag (str): unique identifier for this trial (should be a combination of
                        the simTag and trial number)
        avg_v (lst(float)): average voltage over time used in the periodicity calc
        firing (lst(ing,int,int)): list of firing times (group id, neuron id, time)
        params
        base_params
    """
    score = {}
    score['silence'] = 0.4*silence_score(firing, params, trialTag, objDir, pltDir=pltDir, reduceSpace=reduceSpace) 
    score['periodicity'] = 0.4*periodicity_score(trialTag, avg_v, network = network, objDir=objDir, pltDir=pltDir, reduceSpace=reduceSpace)
    score['firing'] = 0.1*firing_score(trialTag, firing_rate, params, base_params, objDir=objDir, reduceSpace=reduceSpace)
    score['change'] = 0.1*changes_score(trialTag, params, base_params, objDir=objDir, reduceSpace=reduceSpace)
    SimLogger.saveObj(trialTag, 'score', score, objFolder=objDir, makeNote=True)

    return score['silence']+score['firing']+score['periodicity']+score['change']
    
