# @Author: Dragan Rangelov <uqdrange>
# @Date:   30-7-2019
# @Email:  d.rangelov@uq.edu.au
# @Last modified by:   uqdrange
# @Last modified time: 06-8-2019
# @License: CC-BY-4.0
#===============================================================================
# issue tracker
#===============================================================================
# %%
#===============================================================================
# importing libraries
#===============================================================================
from __future__ import division, print_function
import sys
sys.dont_write_bytecode = True
from auxfunctions import wrapTopi
import numpy as np
from psychopy import logging, misc
from psychopy import event as pp_event
#===============================================================================
# functions to present stimuli and collect response
#===============================================================================
def collectResponse(simulatedResponseTime,
                    responseDevice):
    responded = False
    # has the response been given
    if responseDevice.responded or not np.isnan(simulatedResponseTime):
        responded = True

    return responded

def simulateBehaviour(responseDeadline, simulate):
    '''
    convenience function to simulate response and response time
    '''
    simulatedResponse = wrapTopi(np.random.random_sample() * 2 * np.pi)
    if np.isnan(responseDeadline):
        simulatedResponseTime = 0
    else:
        simulatedResponseTime = np.random.choice(responseDeadline)
    if simulate:
        output = (simulatedResponse, simulatedResponseTime)
    else:
        output = (np.NaN, np.NaN)
    return output

def runTrial(
    win,
    ilnk,
    ses,
    simulate,
    trialDef,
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
):
    # TODO: update input arguments
    '''
    Arguments:
        * win - window object for stimuli to be shown on
        * ses - experiment session, MAIN or PRACTICE
        * simulate - flag whether to simulate the behaviour (True or False)
        * trialDef - data frame containing parameters for the trial
        * stimCue - dictionary containing visual objects for the cues
        * stimDots - dictionary containing visual objects for the dot patches
        * stimFix - visual object for fixation stimulus
        * responseDevice -  object for presenting response dial, 
                            collecting responses and
                            presenting feedback
        * bufferDuration - N frames for the period of random motion at beginning
        * signalDuration - N frames for the period of coheren motion
        * responseDeadline - N frames for the maximum response duration
        * feedbackDuration - N frames for the feedback stimulus
    Returns:
        * responseAngle - what was the reported angle
        * responseTime - how long it took to respond, in ms
        * flipTimes - list of flip times during the trial 
    '''
    simulatedResponse, simulatedResponseTime = simulateBehaviour(
        responseDeadline,
        simulate)
    bufferDuration = np.random.choice(np.arange(*bufferDuration))
    trialNumber = trialDef['trialNr']
    # set correct target angle for feedback
    responseDevice.targAngle = trialDef['dirTarg']
    # initialize lists to store trial data
    flipTimes = []
    abort = 'NO'
    responseAngle = np.NaN
    responseTime = np.NaN
    responseConf = np.NaN
    responded = False
    trialFrame = 0
    respFrame = 0
    feedbackFrame = 0
    drawWheel = False
    if trialDef['cue'] == 'centre':
        drawWheel = True
    stimFix[0].setColor([
        (np.rad2deg(trialDef['dirCol']) % 360 + 360) % 360,
        *responseDevice.colorWheelSV
    ], colorSpace = 'hsv')
    logStim = False
    
    # looping over frames per trial
    while True:
        #=======================================================================
        # update response interface
        #=======================================================================
        responseDevice.update()
        #=======================================================================
        # stop trial or take a pause
        #=======================================================================
        if responseDevice.stop or responseDevice.cont:
            break
        elif responseDevice.pause:
            responseDevice.pause = False
            while True:
                if responseDevice.pause:
                    break
                responseDevice.update()
            responseDevice.pause = False
        #=======================================================================
        # check responses
        #=======================================================================
        if responseDevice.waitResponse:
            responded = collectResponse(
                simulatedResponseTime,
                responseDevice
            )
        #=======================================================================
        # terminate trial
        #=======================================================================
        if responded:
            responseDevice.waitResponse = False
            [
                responseAngle, 
                responseTime
            ] = [
                [
                    responseDevice.respAngle,
                    responseDevice.respTime
                ],
                [
                    simulatedResponse,
                    simulatedResponseTime
                ]
            ][simulate]
            responseConf = round(
                (responseDevice.pedestal.radius - responseDevice.dialRadiusMin)
                / (responseDevice.dialRadiusMax - responseDevice.dialRadiusMin),
                3
            )

            # logging response onset
            mssg = '_'.join([f'SES:{ses}',
                             f'BLK:{trialDef["blockNr"]}',
                             f'TRL:{trialNumber}',
                             f'RSP:theta={responseAngle}_time={responseTime}_conf={responseConf}',
                             '',
                             '',
                             '',
                             ''])
            logging.warning(mssg)
            logging.flush()

            # present feedback
            if not np.isnan(feedbackDuration):
                # # show angles
                # oldTxt = stimWarn.text
                # newTxt = "{}_{}_{}_{}".format(*[
                #     (trialDef[f'dir{dir}'] / np.pi).round(2)
                #     for dir in ['Left', 'Avrg', 'Right', 'Col']
                # ])
                # stimWarn.text = newTxt
                while feedbackFrame < feedbackDuration:
                    responseDevice.draw(
                        drawFeedback = True, 
                        drawWheel = drawWheel)
                    # stimWarn.draw()
                    win.flip()
                    feedbackFrame += 1
                # stimWarn.text = oldTxt
                # while True: 
                #     pressed_keys = pp_event.getKeys(['n'])
                #     if pressed_keys:
                #         break
            break
        elif (
            # if there is a response deadline
            not np.isnan(responseDeadline)
            # if the deadline is reached
            and respFrame == responseDeadline
        ):
            abort = 'YES'        
            break
        #=======================================================================
        # set stimulus properties and present stimuli
        #=======================================================================
        # compute dot offsets
        for key_stim, val_stim in stimDots.items():
            if trialFrame < fixationDuration + bufferDuration:
                val_stim.kappa = 0
            else:
                val_stim.kappa = kappas[key_stim]
            val_stim.setNewXYs(mu = trialDef[f'dir{key_stim.capitalize()}'])
        
        # log the trial onset or signal onset
        if trialFrame == 0:
            event = 'CUE'
            logStim = True
        elif trialFrame == fixationDuration:
            event = 'BUFFER'
            logStim = True
        elif trialFrame == fixationDuration + bufferDuration:
            event = 'SIGNAL'
            logStim = True
        elif trialFrame == fixationDuration + bufferDuration + signalDuration:
            # set random starting position of the response dial
            responseDevice.resetDial(np.angle(np.exp(
                2 * np.pi * np.random.random() * 1j
            )).round(3))
            responseDevice.waitResponse = True
            responseDevice.mouse.clickReset()
            event = 'RESPONSE'
            logStim = True
            
        # draw stimuli depending on event type
        if event == 'CUE':
            stimCue[trialDef['cue']].draw()
            stimFix[1].draw()
            for stim in stimDots.values():
                stim.draw()
            # Check eye position
            if ilnk:
                eyePos = ilnk.getSample()
                eyeRad = np.sqrt(np.sum(eyePos ** 2))
                # If eye has left the fixation, don't count that frame
                if int(eyeRad) > int(fixationRadius):
                    trialFrame = 0
        elif event in ['BUFFER', 'SIGNAL']:
            for stim in stimFix:
                stim.draw()
            for stim in stimDots.values():
                stim.draw()
            # Check eye position
            if ilnk and (
                # fixation contingent protocol in all trials of MAIN
                ses == 'MAIN' or 
                # fixation contingent protocol only in block 7 of DEMO
                (ses == 'DEMO' and trialDef['blockNr'] == 7)
            ):
                eyePos = ilnk.getSample()
                eyeRad = np.sqrt(np.sum(eyePos ** 2))
                # If eye has left the fixation, abort trial
                if int(eyeRad) > int(fixationRadius):
                    abort = 'YES'
                    break             
        elif event == 'RESPONSE':
            responseDevice.draw(drawWheel = drawWheel)                           

        # saving trial info
        flipTimes += [win.flip()]

        mssg = '_'.join([f'SES:{ses}',
                         f'BLK:{trialDef["blockNr"]}',
                         f'TRL:{trialNumber}',
                         f'EVENT:{event}',
                         f'CUE:{trialDef["cue"]}',
                         f'LEFT:{trialDef["dirLeft"]}',
                         f'RIGHT:{trialDef["dirRight"]}',
                         f'AVRG:{trialDef["dirAvrg"]}',
                         f'COLR:{trialDef["dirCol"]}'])
        if logStim:
            logging.warning(mssg)
            logging.flush()
            logStim = False

        trialFrame += 1
        if event == 'RESPONSE' and not np.isnan(responseDeadline):
            respFrame += 1
    
    # show feedback if we aborted the trial 
    if warningDuration and abort == 'YES':
        for frame in range(0, warningDuration):
                stimWarn.draw()
                win.flip()

    return (
        responseAngle, 
        responseTime,
        responseConf,
        flipTimes,
        abort
    )

# %%
