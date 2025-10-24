# -*- coding: utf-8 -*-
# @Author: Dragan Rangelov <uqdrange>
# @Date:   07-3-2019
# @Email:  d.rangelov@uq.edu.au
# @Last modified by:   uqdrange
# @Last modified time: 26-3-2019
# @License: CC-BY-4.0
#===============================================================================
# importing libraries
#===============================================================================
from __future__ import division, print_function
import numpy as np
from psychopy.visual import Circle, RadialStim
from psychopy.event import Mouse
from psychopy.event import getKeys
from psychopy.misc import cm2pix, hsv2rgb
#===============================================================================
# defining class
#===============================================================================
class ResponseStim():
    '''
    Stimulus display showing response interface with methods to monitor for
    responses.
    '''
    def __init__(self, win,
                 edges = 128,
                 dialRadiusMin = 1,
                 dialRadiusMax = 10,
                 lineWidthPix = 1,
                 colorWheelSV = [None,None],
                 responseMotion = 'circular',
                 padHeightCm = 8):
        '''
        Params:
        - win: window on which the response interface is shown
        - padHeightCm: the height (y axis) of the touchpad in cm
        - dialRadiusDeg: the radius of the response area (clockface) in dva
        - lineWidthPix: line thicknes of the response area in pix
        '''
        # creating response sprites
        self.__dict__['pedestal'] = Circle(
            win,
            edges=edges,
            radius = .5 * (dialRadiusMax - dialRadiusMin),
            lineWidth = lineWidthPix,
            lineColor = 'white',
            autoLog = False)
        self.__dict__['pedestalMin'] = Circle(
            win,
            edges=edges,
            radius = dialRadiusMin,
            lineWidth = lineWidthPix,
            lineColor = 'yellow',
            autoLog = False)
        self.__dict__['pedestalMax'] = Circle(
            win,
            edges=edges,
            radius = dialRadiusMax,
            lineWidth = lineWidthPix,
            lineColor = 'yellow',
            autoLog = False)

        self.__dict__['pointer'] = Circle(win,
                                          edges = edges,
                                          radius = dialRadiusMin * .20,
                                          fillColor = 'white',
                                          autoLog = False)

        self.__dict__['feedback'] = Circle(win,
                                           radius = dialRadiusMin * .20,
                                           fillColor = [0, 1, 0],
                                           lineColor = [0, 1, 0],
                                           autoLog = False)


        self.__dict__['mouse'] = Mouse(visible = False,
                                       win = win)
        # create color wheel stimulus
        if np.all(np.array(colorWheelSV) != None):
            textureRes = 360
            S, V = colorWheelSV
            hsv = np.ones([textureRes,textureRes,3], dtype=float)
            # reverse to match direction in trigonometry
            hsv[:,:,0] = np.linspace(0,360,textureRes, endpoint=False)[::-1]
            hsv[:,:,1] = S
            hsv[:,:,2] = V
            rgb = hsv2rgb(hsv)

            #mask gives the fraction of the that is visible
            mask = np.zeros([100,1])
             # percentage of the circle radius which is 1 (visible)
            mask[-int(100 *(dialRadiusMax - dialRadiusMin) / dialRadiusMax):] = 1 
            # annoyingly with interpolate=True the mask outer edge can 
            # get blended with innermost pixel

            self.__dict__['wheel'] = RadialStim(
                win, 
                tex=rgb,
                # rotate to match 0 in trigonometry 
                ori = 90,
                mask = mask,
                size = dialRadiusMax * 2,
                angularRes=256, angularCycles=1, 
                interpolate=True)
        else:
            self.__dict__['wheel'] = None

        # asigning attributes
        self.__dict__['win'] = win
        self.__dict__['dialRadiusMin'] = dialRadiusMin
        self.__dict__['dialRadiusMax'] = dialRadiusMax
        self.__dict__['dialRadius'] = .5 * (dialRadiusMax - dialRadiusMin)
        self.__dict__['colorWheelSV'] = colorWheelSV
        self.__dict__['responseMotion'] = responseMotion
        self.__dict__['padHeightPix'] = cm2pix(padHeightCm, self.win.monitor)
        # these parameters control response collection
        self.__dict__['waitResponse'] = False # should we monitor for response
        self.__dict__['responded'] = False # has response been given
        self.__dict__['stop'] = False # should we stop experiment
        self.__dict__['cont'] = False # should we continue experiment
        self.__dict__['pause'] = False # should we continue experiment
        self.__dict__['respTime'] = np.NaN # initialize RT
        self.__dict__['respAngle'] = np.NaN # initialize RT
        self.__dict__['targAngle'] = np.NaN

        self.update()
        self.resetDial(.5 * np.pi)

    def resetDial(self, theta):
        newPos_cmplx = np.exp(theta * 1j)
        newPos = (
            np.array([newPos_cmplx.real, newPos_cmplx.imag])
            * self.dialRadius
        )
        self.pointer.pos = newPos
        self.pedestal.radius = self.dialRadius
        self.mouse.setPos(newPos)

    def draw(self, drawFeedback = False, drawWheel = False):
        '''
        draw individual elements of the response display
        '''
        if drawWheel and self.wheel:
            self.wheel.draw()
        self.pedestalMin.draw(self.win)
        self.pedestalMax.draw(self.win)
        self.pedestal.draw(self.win)
        self.pointer.draw(self.win)
        feedbackRadius = np.sqrt(np.sum(np.array(self.pointer.pos)**2))
        if drawFeedback:
            feedbackPosition_cmplx = np.exp(self.targAngle * 1j)
            self.feedback.pos = (np.array([feedbackPosition_cmplx.real,
                                           feedbackPosition_cmplx.imag])
                                * feedbackRadius)
            self.feedback.draw(self.win)

    def update(self):
        '''
        update response interface
        '''
        self.stop = False
        self.cont = False
        keys = getKeys()
        if u'q' in keys:
            self.stop = True
        elif u'space' in keys:
            self.cont = True
        elif u'p' in keys:
            self.pause = True

        # get response position
        x_pos, y_pos = self.mouse.getPos()
        newDialRadius = self.dialRadiusMin
        if self.responseMotion == 'circular':
            # compute position as a combination of x and y coordinates
            newPos_cmplx = x_pos + y_pos * 1j
            newDialRadius = np.abs(newPos_cmplx)
            if newDialRadius < self.dialRadiusMin:
                newDialRadius = self.dialRadiusMin
            if newDialRadius > self.dialRadiusMax:
                newDialRadius = self.dialRadiusMax
            self.pointer.pos = (
                # get position on the unit circle
                np.array([newPos_cmplx.real, newPos_cmplx.imag])
                / np.abs(newPos_cmplx)
            # shift position for the new radius
            ) * newDialRadius
            self.pedestal.radius = newDialRadius
        elif self.responseMotion == 'linear':
            # compute proportion relative to the width of response pad
            newPos_cmplx = np.exp(2 * np.pi * 1j
                                  # this wrap the y_pos to the range of pad width
                                  * ((y_pos + self.padHeightPix) % self.padHeightPix)
                                  # this computes the proportion relative to the pad width
                                  / self.padHeightPix) * np.exp(.5 * np.pi * 1j)
            self.pointer.pos = (
                np.array([newPos_cmplx.real, newPos_cmplx.imag])
                / np.abs(newPos_cmplx)
            ) * self.dialRadiusMin

        self.theta = np.angle(newPos_cmplx)
        
        if self.waitResponse:
            responses, times = self.mouse.getPressed(getTime = True)
            if np.sum(responses):
                self.responded = True
                # saving response angle and response time
                self.respTime = round(times[responses.index(1)], 3)
                self.respAngle = round(self.theta, 3)
            else:
                self.respTime = np.NaN
                self.respAngle = np.NaN
        else:
            self.responded = False
