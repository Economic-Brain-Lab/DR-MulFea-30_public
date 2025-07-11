'''
Author: Dragan Rangelov (d.rangelov@uq.edu.au)
File Created: 2024-03-12
-----
Last Modified: 2024-03-12
Modified By: Dragan Rangelov (d.rangelov@uq.edu.au)
-----
Licence: Creative Commons Attribution 4.0 International
Copyright 2019-2024 Dragan Rangelov, The University of Queensland
'''
#===============================================================================
# %% issue tracker
#===============================================================================
# NOTE: sub-02 interrupted recording
#===============================================================================
# %% set plotting
#===============================================================================
import matplotlib as mpl
mpl.use('qt5agg')
import matplotlib.pyplot as plt
plt.ion()
#===============================================================================
# %% import libraries
#===============================================================================
import logging as log
import mne
import numpy as np
import pandas as pd
from pathlib import Path
#===============================================================================
# %% BEHAVIOURAL ANALYSES
#===============================================================================
bhv_files = sorted(Path().rglob('*MAIN*bhv*'))
bhv_df = pd.concat([
    pd.read_csv(dfile, sep = '\t', na_values='n\a') 
    for dfile in bhv_files
])
bhv_df = bhv_df.loc[bhv_df['abort'] == 'NO']
bhv_df.loc[:,'responseError'] = np.angle(
    np.exp(bhv_df.loc[:,'dirTarg'] * 1j) 
    / np.exp(bhv_df.loc[:,'responseAngle'] * 1j)
)
# %%
bins = np.linspace(-np.pi, np.pi, 12)
fig = plt.figure(figsize = [8,10])
for subIDX, subID in enumerate(bhv_df['subID'].unique()):
    for taskIDX, task in enumerate(bhv_df['cue'].unique()):
        ax = fig.add_subplot(
            5, 4, 
            np.linspace(1,20,20).astype('int').reshape(5, 4)[subIDX, taskIDX]
        )
        ax.hist(bhv_df.loc[
            (bhv_df['subID'] == subID)
            & (bhv_df['cue'] == task),
            'responseError'
        ], bins = bins)
        ax.set_title(f'{subID}, {task}')
        ax.set_xlim(-np.pi - .5, np.pi + .5)
        ax.set_xticks([-np.pi, 0, np.pi])
        ax.set_xticklabels([-1,0,1])
        ax.set_ylim(-10, 175)
        ax.set_yticks([0, 50, 100, 150])
        ax.spines['left'].set_bounds(0,150)
        ax.spines['bottom'].set_bounds(-np.pi, np.pi)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if taskIDX > 0:
            ax.spines['left'].set_visible(False)
            ax.yaxis.set_visible(False)
        if subIDX < 4:
            ax.spines['bottom'].set_visible(False)
            ax.xaxis.set_visible(False)
fig.tight_layout()
fig.savefig('./04_Export/responseErrors.png', dpi = 600)
plt.close('all')
# %%
bins = np.linspace(0, 1, 12)
fig = plt.figure(figsize = [8,10])
for subIDX, subID in enumerate(bhv_df['subID'].unique()):
    for taskIDX, task in enumerate(bhv_df['cue'].unique()):
        ax = fig.add_subplot(
            5, 4, 
            np.linspace(1,20,20).astype('int').reshape(5, 4)[subIDX, taskIDX]
        )
        ax.hist(bhv_df.loc[
            (bhv_df['subID'] == subID)
            & (bhv_df['cue'] == task),
            'responseConf'
        ], bins = bins)
        ax.set_title(f'{subID}, {task}')
        ax.set_xlim(0 - .16, 1 + .16)
        ax.set_xticks([0, .5, 1])
        ax.set_ylim(-10, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines['left'].set_bounds(0,100)
        ax.spines['bottom'].set_bounds(0, 1)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if taskIDX > 0:
            ax.spines['left'].set_visible(False)
            ax.yaxis.set_visible(False)
        if subIDX < 4:
            ax.spines['bottom'].set_visible(False)
            ax.xaxis.set_visible(False)
fig.tight_layout()
fig.savefig('./04_Export/responseConf.png', dpi = 600)
plt.close('all')
# %%
bins = np.linspace(0, 6, 12)
fig = plt.figure(figsize = [8,10])
for subIDX, subID in enumerate(bhv_df['subID'].unique()):
    for taskIDX, task in enumerate(bhv_df['cue'].unique()):
        ax = fig.add_subplot(
            5, 4, 
            np.linspace(1,20,20).astype('int').reshape(5, 4)[subIDX, taskIDX]
        )
        ax.hist(bhv_df.loc[
            (bhv_df['subID'] == subID)
            & (bhv_df['cue'] == task),
            'responseTime'
        ], bins = bins)
        ax.set_title(f'{subID}, {task}')
        ax.set_xlim(0 - .96, 6 + .96)
        ax.set_xticks([0,2,4,6])
        ax.set_ylim(-10, 175)
        ax.set_yticks([0, 50, 100, 150])
        ax.spines['left'].set_bounds(0,150)
        ax.spines['bottom'].set_bounds(0, 6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        if taskIDX > 0:
            ax.spines['left'].set_visible(False)
            ax.yaxis.set_visible(False)
        if subIDX < 4:
            ax.spines['bottom'].set_visible(False)
            ax.xaxis.set_visible(False)
fig.tight_layout()
fig.savefig('./04_Export/responseTime.png', dpi = 600)
plt.close('all')
#===============================================================================
# %% EEG analyses
# TODO: save annotations with the file
#===============================================================================
log_files = sorted(Path().rglob('*MAIN*log*'))
for log_file in log_files:
    subID = log_file.stem.split('_')[0]
    eeg_file = sorted(Path().rglob(f'*{subID}*MAIN*eeg*'))[0]
    with log_file.open('r') as f:
        logs = f.readlines()
    log_time, _, log_mssg = zip(*[l.split('\t') for l in logs if 'SES' in l])
    # NOTE: the logs are synced with START and END logs. For START log, block 
    # number is sent as trigger, whereas for END log, trial number is sent
    idx_mssg, trig_mssg = zip(*[
        (idx_mssg, val_mssg) 
        for idx_mssg, val_mssg in enumerate(log_mssg) 
        if ('START' in val_mssg) or ('END' in val_mssg)
    ])
    log_time = np.array(log_time).astype('float')
    eeg = mne.io.read_raw_bdf(eeg_file, preload=True)
    events = mne.find_events(eeg)
    # select only user-controlled triggers
    events = events[events[:,-1] <= 255]
    smpls, _, trigs = events.T
    times = smpls / eeg.info['sfreq']
    try:
        assert len(trig_mssg) == trigs.size
        log.warning(f"{subID}:triggers matching")
    except AssertionError:
        # TODO: add proper logging
        log.warning(f"{subID}:triggers mismatch")
        continue
    idx_trls = list(map(
        lambda x: np.arange(*x), 
        list(zip(
            np.array(idx_mssg)[::2], # first log per trial
            np.array(idx_mssg)[1::2] + 1)) # last log per trial
    ))
    np.array([log_time[trl] for trl in idx_trls]).shape - np.array(log_time)[np.array(idx_mssg)[::2]][:, None]
    # %%
