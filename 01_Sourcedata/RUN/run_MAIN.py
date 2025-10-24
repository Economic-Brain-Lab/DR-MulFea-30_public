#!/Users/uqdrange/miniconda3/envs/psychopy3/bin/python
# -*- coding: utf-8 -*-
# @Author: Dragan Rangelov <uqdrange>
# @Date:   05-2-2019
# @Email:  d.rangelov@uq.edu.au
# @Last modified by:   uqdrange
# @Last modified time: 22-10-2019
# @License: CC-BY-4.0
#===============================================================================
# issue tracker
#===============================================================================
# TODO: there is a delay at block transitions with EEG triggers on
# NOTE: bhv data may not be compressed depending on python version 
# NOTE: for kappa = 1, FWHM = 128 degrees
#===============================================================================
# importing libraries
#===============================================================================
from __future__ import division, print_function
import sys

sys.dont_write_bytecode = True
import os
from auxfunctions import createMonitor
from datetime import datetime
import eegtriggers as eegtrigs
from eyelink import TrackerEyeLink
from experimentinfo import ExperimentInfo
import json
from motionstim import MotionStim
import numpy as np
import pandas as pd
import pickle
from psychopy import core, monitors, logging, visual, misc
import psutil
from responsestim import ResponseStim
from runfunctions import runTrial
#===============================================================================
# setting process priority
#===============================================================================
ps = psutil.Process()
if sys.platform == 'win32': ps.nice(psutil.REALTIME_PRIORITY_CLASS)
else: ps.nice(0)
#===============================================================================
# main experiment function
#===============================================================================
def main(info, params, trials, intro):
    '''
    Main experiment routine
    Params:
        - info: session specific information
        - params: parameters for the experiment
        - intro: instructions
    '''
    #===========================================================================
    # setting experimental parameters
    #===========================================================================
    # GENERAL
    refreshRate = int(info.monitorRefreshRate)
    sNo = info.subjectNumber.rjust(3,'0')
    runfile = info.runfile
    monitor = monitors.Monitor(info.monitorName)
    feedback = info.feedback

    cueWidth = misc.deg2pix(
        params['stim']['cueWidth']['value'],
        monitor
    )
    
    fixationRadius = misc.deg2pix(
        params['stim']['fixationRadius']['value'],
        monitor
    )
    
    # PATCHES
    circleRadius = misc.deg2pix(
        params['stim']['circleRadius']['value'],
        monitor
    )    
    circleNDots = params['stim']['circleNDots']['value']
    circleOffset = misc.deg2pix(
        params['stim']['circleOffset']['value'],
        monitor
    )

    # RESPONSE area
    dialRadiusMin, dialRadiusMax = [
        misc.deg2pix(i, monitor)
        for i in params['stim']['dialRadius']['value']
    ]

    # DOTS
    dotSize = misc.deg2pix(
        params['stim']['dotSize']['value'],
        monitor
    )
    dotSpeed = misc.deg2pix(
        params['stim']['dotSpeed']['value'],
        monitor
    )
    dotOffsetPerFrame = dotSpeed / refreshRate
    dotCoherence = params['stim']['dotCoherence']['value']
    dotLife = int(params['stim']['dotLife']['value'] * refreshRate)

    # TEXT
    textHeight = misc.deg2pix(
        params['stim']['textHeight']['value'],
        monitor
    )
    textWidth = misc.deg2pix(
        params['stim']['textWidth']['value'],
        monitor
    )
    textPosition = misc.deg2pix(
        params['stim']['textPosition']['value'],
        monitor
    )

    # TIMING
    # how long to wait after fixation to start the trial
    fixationDuration = int(
        params['stim']['fixationDuration']['value'] * refreshRate
    )
    # how long to wait after fixation to start the trial
    warningDuration = int(
        params['stim']['warningDuration']['value'] * refreshRate
    )
    # the minimum and maximum of buffer duration
    bufferDuration = [
        int(i * refreshRate)
        for i in params['stim']['bufferDuration']['value']
    ]
    # how long ot present task-relevant motion
    signalDuration = int(
        params['stim']['signalDuration']['value'] * refreshRate
    ) 
    # how long to present the response feedback
    feedbackDuration = np.NaN
    if feedback:
        feedbackDuration = int(
            params['stim']['feedbackDuration']['value'] * refreshRate
        ) 
    # intertrial interval duration
    ITI = np.int(
        params['stim']['ITI']['value']
        * refreshRate
    )
    #===========================================================================
    # container structures to select attributes while drawing stimuli
    #=========================================================================== 
    positions = dict((
        val_circle, 
        [circleOffset * [-1, 1][idx_circle], 0] 
    ) for idx_circle, val_circle in enumerate(['left', 'right']))
    
    kappas = dict((circle, dotCoherence) for circle in ['left', 'right'])
    
    bhvData = pd.DataFrame()
    #===========================================================================
    # creating objects
    #===========================================================================
    win = visual.Window(
        monitor = info.monitorName, 
        units = 'pix',
        size = [1000, 750],
        fullscr = info.fullScreen, 
        color  = 'black',
        screen = int(info.monitorNumber)
    )

    stimText = visual.TextStim(win,
                               height = textHeight,
                               wrapWidth = textWidth,
                               pos = textPosition,
                               alignText='left',
                               anchorHoriz = 'left')
    stimText.text = 'Loading the experiment. Please wait.'
    stimText.draw()
    win.flip()

    cueVertices = np.array([
        [0, -cueWidth * .5],
        [-cueWidth * .5, 0],
        [0, cueWidth * .5],
        [cueWidth * .5, 0]         
    ])
    stimCue = dict([
        (
            val_cue, 
            visual.ShapeStim(
                win,
                vertices = cueVertices[[[0,1,2],[0,2,3],[0,1,2,3]][idx_cue]],
                fillColor =  params['stim']['cueColor']['value'],
                lineColor = params['stim']['cueColor']['value']
            )
        )
    for idx_cue, val_cue in enumerate(['left', 'right', 'both'])])
    stimCue['centre'] = visual.Circle(
        win,
        radius = cueWidth * .5,
        fillColor =  params['stim']['cueColor']['value'],
        lineColor = params['stim']['cueColor']['value']
    )

    stimDots = dict([(
        stim, 
        MotionStim(
            win,
            fieldElements = circleNDots,
            fieldKappa = kappas[stim],
            fieldPos = positions[stim],
            fieldSize = circleRadius,
            dotLife = dotLife,
            dotOffset = dotOffsetPerFrame)
    ) for stim in ['left', 'right']])
    # set properties of individual dots
    for stim in stimDots.values():
        stim.sizes = dotSize
        stim.elementTex = 'none'
        stim.elementMask = 'circle'

    stimFix = [
        visual.Circle(
            win,
            radius = cueWidth * .5,
            fillColor =  params['stim']['cueColor']['value'],
            lineWidth = 0
        ),
        visual.Circle(
            win,
            radius = cueWidth * .15,
            fillColor =  'black',
            lineColor = 'black'
        )
    ]

    stimWarn = visual.TextStim(
        win,
        text = '!',
        height = cueWidth * 2
    )

    responseDevice = ResponseStim(
        win,
        dialRadiusMin = dialRadiusMin,
        dialRadiusMax = dialRadiusMax,
        responseMotion = info.responseMotion,
        colorWheelSV = params['stim']['colorWheelSV']['value'],
        padHeightCm = params['hardware']['padHeight']['value'],
        lineWidthPix = 2
    )

    if info.sendTriggers:
        triggers = info.triggers

    ilnk = None
    if info.trackEyes:
        # set eye tracker
        calibTargetSize = misc.deg2pix(.75, monitor)
        innerAreaProportion = .25
        texRes = 256
        xys = np.indices([texRes, texRes], dtype = np.float)
        xys -= xys.max() * .5
        xys /= xys.max()
        xys_abs = np.abs(xys[0] + xys[1] * 1j)
        mask = np.array((xys_abs <= 1) & (xys_abs >= innerAreaProportion),
                        dtype = np.int)
        mask[mask == 0] = -1
        calibTarget = visual.ImageStim(win,
                                       image = np.ones([texRes, texRes]),
                                       mask = mask,
                                       texRes = texRes,
                                       size = calibTargetSize)
        ilnk = TrackerEyeLink(win,
                              sampleRate = 500,
                              saccadeSensitivity = 0,
                              calibrationType = 'HV5',
                              target = calibTarget,
                              text = stimText)
    #===========================================================================
    # run trials
    #===========================================================================
    ses = runfile
    trialNumber = 0
    while True:
        win.mouseVisible = False
        if responseDevice.stop:
            break
        # get trial info
        thisTrial = trials.iloc[trialNumber].copy()
        # how long to wait for the response
        responseDeadline = np.NaN
        if ses == 'MAIN' or (ses == 'DEMO' and thisTrial['blockNr'] > 5):
            try:
                responseDeadline = int(
                    params['stim']['responseDeadline']['value'] * refreshRate 
                )
            except ValueError:
                pass
        #=======================================================================
        # take a break
        #=======================================================================
        responseDevice.update()
        if trialNumber == 0 or thisTrial['blockNr'] != lastTrial['blockNr']:
            win.color = 'gray'
            win.flip()
            if info.trackEyes and ilnk.tracker.isRecording() == 0:
                # stop recording and save data
                ilnk.endRecording()
            
            introText = ['Press SPACE key when you are ready to start the next block.']
            if ses == 'DEMO':
                key = list(intro[runfile].keys())[thisTrial['blockNr'] - 1]
                introText = intro[runfile][key]
                if (key == 'trainSpeed' and not responseDeadline) or (key == 'trainGaze' and not ilnk):
                    introText = [
                        "In this part, everything will be the same as previously.",
                        "",
                        "When you are ready, press SPACE key to start."
                    ]
            elif trialNumber == 0:
                introText = intro[runfile]

            stimText.text = '\n'.join(introText)
            while True:
                stimText.draw()
                win.flip()
                if responseDevice.stop or responseDevice.cont or info.simulate:
                    win.color = 'black'
                    win.flip()
                    break
                responseDevice.update()
            if info.trackEyes and ilnk.tracker.isConnected():
                # start recording and open an new data file
                timestamp =  datetime.now().strftime("%y%m%d%H%M%S")
                edfFileName = info.path + '/EYE/sub-{}_task-{}_run-{}_{}.edf'.format(
                    sNo,
                    runfile,
                    thisTrial['blockNr'],
                    timestamp
                )
                ilnk.beginRecording(win,
                                    edfFileName = edfFileName)
        #=======================================================================
        # %% run the trial
        #=======================================================================
        responseDevice.update()
        if info.sendTriggers:
            triggers.sendTrigger(
                # send trigger coding for trial number per block
                thisTrial['blockNr']
            )
        logMssg= '_'.join([
            f'SES:{ses}',
            f'BLK:{thisTrial["blockNr"]}',
            f'TRL:{thisTrial["trialNr"]}',
            'EVENT:START',
            '',
            '',
            ''])
        logging.warning(logMssg)
        logging.flush()
        [
            responseAngle,
            responseTime,
            responseConf,
            flipTimes,
            aborted
        ] = runTrial(
            win,
            ilnk,
            ses,
            info.simulate,
            thisTrial, 
            stimCue,
            stimDots,
            stimFix,
            stimWarn,
            responseDevice,
            fixationRadius,
            fixationDuration,
            bufferDuration,
            signalDuration,
            responseDeadline,
            feedbackDuration,
            warningDuration,
            kappas
        )
        if info.simulate:
            responseTime /= refreshRate
        frameDurations = np.array(flipTimes)[1:] - np.array(flipTimes[:-1])
        flips, freqs = np.unique(frameDurations.round(3), return_counts = True)
        logMssg= '_'.join([
            f'SES:{ses}',
            f'BLK:{thisTrial["blockNr"]}',
            f'TRL:{thisTrial["trialNr"]}',
            'EVENT:END',
            f'ABORT:{aborted}',
            f'FLIPS:{"|".join([str(i) for i in flips])}',
            f'FREQS:{"|".join([str(i) for i in freqs])}'])
        logging.warning(logMssg)
        logging.flush()
        if info.sendTriggers:
            triggers.sendTrigger(
                # send trial number within a block
                thisTrial['trialNr']
            )
        if info.trackEyes:
            ilnk.sendMessage(logMssg)

        dataTypes = (
            ['experiment', 'refreshRate']
            + ['kappa']
            + [key for key in dir(info) if 'subject' in key]
            + ['responseAngle', 'responseTime', 'responseConf', 'abort'])

        dataValues = (
            [[info.experiment], [int(refreshRate)]]
            + [[dotCoherence]]
            + [[info.__dict__[key]] for key in dir(info) if 'subject' in key]
            + [[responseAngle], [responseTime], [responseConf], [aborted]]
        )
        trialData = pd.concat([
            thisTrial.to_frame().transpose().reset_index(drop = True),
            pd.DataFrame(data = dict(zip(dataTypes, dataValues)))
        ], axis = 1)
        # collect all trial-specific data
        bhvData = pd.concat([
            bhvData,
            trialData
        ], ignore_index= True)
        # this is needed to determine block breaks
        lastTrial = thisTrial.copy()
        # repeat the trial at the end of block
        if aborted == "YES":
            addHere = np.where(
                trials['blockNr'] == thisTrial['blockNr']
            )[0][-1] + 1
            trials = pd.concat(
                [trials.iloc[:addHere].append(thisTrial), trials.iloc[addHere:]],
                ignore_index = True
            )
            assert trials is not None

        # ITI break
        for frame in range(ITI):
            win.flip()
        
        # exit the trial loop
        if trialNumber == trials.index.max():
            break
        else:
            trialNumber += 1
    #===========================================================================
    # finish experiment and save data
    #===========================================================================
    stimText.text = 'We are done with this part. Thank you.'
    responseDevice.update()
    win.color = 'gray'
    win.flip()
    bhvData.to_csv(info.path + '/BHV/sub-{}_ses-{}_bhv.tsv.gz'.format(sNo,runfile),
                   sep = '\t',
                   na_rep = 'n/a',
                   index = False,
                   float_format = '%.3f',
                   mode = 'a',
                   compression = 'gzip')
    if info.trackEyes and ilnk.tracker.isRecording() == 0:
        # stop recording and save data
        ilnk.endRecording()
        # stop eye-tracker
        ilnk.closeConnection()
    while True:
        stimText.draw()
        win.flip()
        if responseDevice.stop or responseDevice.cont or info.simulate:
            break
        responseDevice.update()
    win.close()
#==============================================================================
# running the main function
#==============================================================================
# %%
if __name__ == '__main__':
    RUNPATH, FILENAME = os.path.split(__file__)
    ROOTPATH = os.path.dirname(RUNPATH)
    EXPERIMENT = os.path.split(ROOTPATH)[-1]
    RUNFILE = FILENAME.split('.')[0].split('_')[-1]
    #===========================================================================
    # get experiment info and create monitor if necessary
    #===========================================================================
    with open(ROOTPATH + '/RUN/exp_information.json', 'r') as f:
        dataToCollect = json.load(f)
    # GUI dialog to collect experimental info
    expInfo = ExperimentInfo(title = EXPERIMENT,
                             data = dataToCollect['expData'])
    expInfo.__dict__['path'] = ROOTPATH
    expInfo.__dict__['experiment'] = EXPERIMENT
    expInfo.__dict__['runfile'] = RUNFILE
    # create monitor if necessary
    if expInfo.monitorName not in monitors.getAllMonitors():
        createMonitor(expInfo.monitorName, dataToCollect['monData'])
    if expInfo.sendTriggers:
        if not eegtrigs.USB2LPT:
            portInfo = ExperimentInfo(title = 'Parallel port',
                                      data = dataToCollect['portAddress'])
            expInfo.__dict__['triggers'] = eegtrigs.EegTriggerLPT(
                portNumber = int(portInfo.portAddress, 16)
            )
        else:
            expInfo.__dict__['triggers'] = eegtrigs.EegTriggerUSB()
    #===========================================================================
    # set up logging
    #===========================================================================
    SNO = expInfo.subjectNumber.rjust(3,'0')
    logging.LogFile(ROOTPATH + '/LOG/sub-{}_ses-{}_log.log'.format(
        SNO,
        RUNFILE))
    #===========================================================================
    # get experimental parameters
    #===========================================================================
    with open(ROOTPATH + '/RUN/exp_parameters.json', 'r') as f:
        expParams = json.load(f)
    #===========================================================================
    # get experimental instructions
    #===========================================================================
    with open(ROOTPATH + '/RUN/exp_instructions.json', 'r') as f:
        expIntro = json.load(f)
    #===========================================================================
    # create trial structure
    #===========================================================================
    # must be divisible by four
    nTrialsPerBlock = int(expParams[RUNFILE.lower()]['nTrialsPerBlock']['value'])
    nBlocks = int(expParams['main']['nBlocks']['value'])
    nMotionDirs = int(expParams['stim']['nMotionDirs']['value'])
    motionDiffs_min, motionDiffs_max = expParams['stim']['motionDiffs']['value']
    nMotionDiff = int(nMotionDirs * (motionDiffs_max - motionDiffs_min) / 360)
    motionDiffs = np.deg2rad(np.linspace(
        motionDiffs_min, motionDiffs_max, nMotionDiff
    ).astype('int')).round(3)
    # which stimulus is task relevant
    cue = ['left', 'right', 'both', 'centre']
    # expand list for the number of trials per condition
    if RUNFILE == 'MAIN':
        cue *= int(nTrialsPerBlock / len(cue))
        expTrials = pd.concat([pd.DataFrame(dict( 
            subID = f'sub-{SNO}',
            trialNr = np.arange(nTrialsPerBlock).astype('int') + 1,
            blockNr = blockNr + 1,
            cue = np.random.permutation(cue),
            dirAvrg = np.random.choice(
                np.linspace(-np.pi, np.pi, nMotionDirs).round(3),
                nTrialsPerBlock
            )
        )) for blockNr in np.arange(nBlocks)])
    if RUNFILE == 'DEMO':
        cue = (
            # single cue per block
            [[c] * nTrialsPerBlock for c in cue]
            + [
                np.random.permutation(cue * int(nTrialsPerBlock / len(cue)))
                for blck in range(3)
            ]
        )
        expTrials = pd.concat([pd.DataFrame(dict( 
            subID = f'sub-{SNO}',
            trialNr = np.arange(nTrialsPerBlock).astype('int') + 1,
            blockNr = blockNr + 1,
            cue = blockCue,
            dirAvrg = np.random.choice(
                np.linspace(-np.pi, np.pi, nMotionDirs).round(3),
                nTrialsPerBlock
            )
        )) for blockNr, blockCue in enumerate(cue)])
    # sample other thetas 
    expTrials = expTrials.assign(**dict([
        (f"dir{['Left','Right'][idx_dir]}", val_dir)
        for idx_dir, val_dir in enumerate(np.angle(
            np.exp(expTrials['dirAvrg'].values * 1j)[:, None] 
            * np.exp((
                np.random.choice(motionDiffs, expTrials.shape[0])[:, None] 
                * np.array([
                    np.random.permutation([-.5,.5])
                    for idx_trl in range(expTrials.shape[0])
                ])
            ) * 1j)
        ).round(3).T)
    ]))
    expTrials['dirCol'] = np.random.choice(
        np.linspace(-np.pi, np.pi, nMotionDirs).round(3),
        expTrials.shape[0]
    )
    expTrials['dirTarg'] = expTrials[[
        'dirAvrg', 
        'dirLeft', 
        'dirRight', 
        'dirCol'
    ]].values[
        np.arange(expTrials.shape[0]),
        np.array([
            ['both', 'left', 'right', 'centre'].index(task) 
            for task in expTrials['cue']
        ])
    ]
    expTrials.reset_index(inplace = True, drop = True)
    #===========================================================================
    # run the main function
    #===========================================================================
    main(expInfo, expParams, expTrials, expIntro)
    #===========================================================================
    # close the file
    #===========================================================================
    core.quit()
# %%
