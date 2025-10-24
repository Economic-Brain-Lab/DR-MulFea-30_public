'''
Author: Dragan Rangelov (drangelov@swin.edu.au)
File Created: 2025-07-15
-----
Last Modified: 2025-07-15
Modified By: Dragan Rangelov (drangelov@swin.edu.au)
-----
Licence: Creative Commons Attribution 4.0 International
Copyright 2025-2025 Dragan Rangelov, Swinburne University of Technology
'''
#===============================================================================
# %% issue tracker
#===============================================================================
# DONE: transfer source files (BHV, EYE, EEG) to raw data
# MOVD: combine EYE data per run into a single asc file, while dropping headers
# DONE: transform EYE data from asc format to MNE-Python Raw data
# MOVD: add LOGs to EEG files as annotations
# MOVD: add LOGs to EYE files as annotations
# NOTE: load pandas data frames with index_col = 0
#       sub-007 no EYE data, 
#       sub-009 only runs 1 and 3 available
#       sub-010 restarted after three runs 
#       sub-012 only five runs available
#       sub-029 stopped session after seven runs
#       sub-041 restarted after one trial in the first run (no EEG data recorded) 
#       sub-010 and sub-041 have two and one trial extra after dropping aborted
#       remove sub-007, sub-009, sub-012, sub-029
dropSubs = ['sub-007','sub-009', 'sub-012', 'sub-029'] # this leaves 36 dsets
#===============================================================================
# importing libraries
#===============================================================================
# TODO: comment this out prior to submitting the job
# idx = int(sys.argv[1])
# %% import functions for plotting
import matplotlib as mpl
mpl.use('qt5agg')
mpl.interactive(True)
import matplotlib.pyplot as plt
plt.ion()
import seaborn as sbn
# %% import libraries
import EEG_functions as eegfun
import json
import logging
logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s %(levelname)s %(message)s',
    datefmt = '%d-%b-%y %H:%M'
)
import mne
import numpy as np
import os
import pandas as pd
from pathlib import Path
import sys
#===============================================================================
# %% setting path
#===============================================================================
ROOTPATH = Path.cwd().parent
bhvFiles = sorted(ROOTPATH.rglob('**/01_Sourcedata/**/*ses-MAIN_bhv.tsv.gz'))
eegFiles = sorted(ROOTPATH.rglob('**/01_Sourcedata/**/*ses-MAIN_eeg.bdf'))
eyeFiles = sorted(ROOTPATH.rglob('**/01_Sourcedata/**/*task-MAIN_*.edf'))
logFiles = sorted(ROOTPATH.rglob('**/01_Sourcedata/**/*ses-MAIN_log.log'))
#===============================================================================
# %% BHV files
#===============================================================================
# for f in bhvFiles:
#     subID = f.stem.split('_')[0]
#     if subID in dropSubs:
#           continue
#     df = pd.read_csv(f, sep = '\t', na_values = 'n/a')
#     #  drop restarted sessions
#     df = df.loc[df['subID'] != 'subID']
#     RAWPATH = ROOTPATH / '02_Rawdata' / subID / 'bhv'
#     RAWPATH.mkdir(exist_ok=True, parents=True)
#     df.to_csv(
#          RAWPATH / f'{subID}_ses-MAIN_bhv.tsv.gz',
#          sep = '\t',
#          na_rep = 'n/a'
#     )
# # check trial numbers for complete participants
# rawdata_bhv = sorted((ROOTPATH / '02_Rawdata').rglob('*ses-MAIN_bhv.tsv.gz'))
# bhv_df = pd.concat([
#     pd.read_csv(f, sep = '\t', na_values = 'n/a', index_col = 0)
#     for f in rawdata_bhv
# ])
#===============================================================================
# %% EYE files
#===============================================================================
# tmp_df = pd.DataFrame(
#     data =dict([
#         (['subID', 'ses', 'run', 'dtime'][idx_col], val_col)
#         for idx_col, val_col in enumerate(zip(*[
#             f.stem.split('_') for f in eyeFiles
#         ]))
#     ])
# )
# for input in eyeFiles:
#     subID, ses, run, dtime = input.stem.split('_')
#     ses = f"ses-{ses.split('-')[-1]}"
#     # recode run as time rather than ordinal number
#     run = f"run-{dtime[-6:]}"
#     if subID in dropSubs:
#          continue
#     EXPORTPATH = ROOTPATH / '02_Rawdata' / subID / 'eye'
#     EXPORTPATH.mkdir(exist_ok = True, parents = True)
#     output = f"{subID}_{ses}_{run}_eye.asc"
#     out = os.system(' '.join([
#         './_edf2asc_allOS/edf2asc_linux',
#         '-vel', '-miss n/a', '-nv', '-t', '-res', '-y',
#         f'-p {EXPORTPATH}',
#         str(input),
#         output
#     ]))
#===============================================================================
# %% EEG files 
#===============================================================================
# # dpath = eegFiles[idx]
# for dpath in eegFiles:
#     sub, ses, mod = dpath.stem.split('.')[0].split('_')
#     # skip incomplete data sets
#     if sub in dropSubs:
#          continue

#     # loading raw data
#     logging.info(f'Loading source data for {sub}')
#     raw = mne.io.read_raw_bdf(dpath, preload = True)
#     raw.set_montage('biosemi64', on_missing='ignore')

#     picks = mne.pick_channels(
#          ch_names = raw.ch_names,
#          include = [f'EXG{ch}' for ch in range(3,7)]
#     )
#     vEOG = raw.get_data()[picks[3]] - raw.get_data()[picks[2]]
#     hEOG = raw.get_data()[picks[1]] - raw.get_data()[picks[0]]
#     info = mne.create_info(
#         ch_names=[u'hEOG',u'vEOG'], 
#         sfreq=raw.info['sfreq'], 
#         ch_types='eog'
#     )
#     newEOG = mne.io.RawArray(np.stack([hEOG, vEOG]), info=info)
#     raw.add_channels(add_list=[newEOG], force_update_info=True)
#     raw.drop_channels([f'EXG{ch}' for ch in range(1,9)])
#     EXPORTPATH = ROOTPATH / '02_Rawdata' / sub / 'eeg'
#     EXPORTPATH.mkdir(exist_ok = True, parents = True)
#     raw.save(
#         EXPORTPATH / f'{sub}_{ses}_{mod}-raw.fif.gz'
#     )
#===============================================================================
# %% LOG files
#===============================================================================
for dpath in logFiles:
    sub, ses, mod = dpath.stem.split('.')[0].split('_')
    # skip incomplete data sets
    if sub in dropSubs:
        continue
    # load source data
    logging.info(f'Loading source data for {sub}')
    with dpath.open('r') as f:
        logs = f.readlines()
    # drop unnecessary lines
    time, _, mssg = zip(*[
        l.strip('\n').split('\t') for l in logs
        # filter logs that were not events
        if 'SES:MAIN_BLK:' in l
    ])
    # compute unique trial id
    trl_unq = np.concatenate([
        [idx_mssg] * len(val_mssg)
        for idx_mssg, val_mssg in enumerate(np.split(mssg, [
            idx_mssg for
            idx_mssg, val_mssg in enumerate(mssg)
            if 'EVENT:START' in val_mssg
        ])[1:])
    ])
    # collect all event logs
    sesID, blkID, trlID, evntID = zip(*[
        [
            n.split(':')[-1] for n in m
        ]
        for m in [
            m.split('_')[:4] for m in mssg
            if 'RSP' not in m
        ]
    ])

    log_df = pd.DataFrame(dict(
        time = np.array([
            val_time
            for idx_time, val_time in enumerate(time)
            if 'RSP' not in mssg[idx_time]
        ]).astype('float'),
        session = sesID,
        block = np.array(blkID).astype('int'),
        trial = np.array(trlID).astype('int'),
        trial_unq = [
            val_trl 
            for idx_trl, val_trl in enumerate(trl_unq)
            if 'RSP' not in mssg[idx_trl]
        ],
        event = evntID
    ))
    # what were the task and stimuli
    _, blck, trl, _, cue, left, right, avrg, colr = zip(*[
        [
            n.split(':')[-1] for n in m
        ] for m in 
        [m.split('_') for m in mssg if 'EVENT:CUE' in m]
    ])
    stim_df = pd.DataFrame(dict(
        block = np.array(blck).astype('int'),
        trial = np.array(trl). astype('int'),
        trial_unq = [
            val_trl 
            for idx_trl, val_trl in enumerate(trl_unq)
            if 'EVENT:CUE' in mssg[idx_trl]
        ],
        cue = cue,
        left = np.array(left).astype('float'),
        right = np.array(right).astype('float'),
        avrg = np.array(avrg).astype('float'),
        colr = np.array(colr).astype('float')
    ))
    # how the trial ended
    blck, trl, abrt, flps, frqs = zip(*[
        [
            n.split(':')[-1] for n in m
            if ('BLK' in n) or ('TRL' in n) or ('ABORT' in n) or ('FLIPS' in n) or ('FREQS' in n)
        ] for m in 
        [m.split('_') for m in mssg if 'ABORT' in m]
    ])
    end_df = pd.DataFrame(dict(
        block = np.array(blck).astype('int'),
        trial = np.array(trl). astype('int'),
        trial_unq = [
            val_trl 
            for idx_trl, val_trl in enumerate(trl_unq)
            if 'ABORT' in mssg[idx_trl]
        ],
        abort = abrt,
        flips = flps,
        freqs = frqs
    ))
    # what was the response
    blck, trl, rsp, rt, conf = zip(*[
        [
            n.split(':')[-1] for n in m
        ] for m in 
        [m.split('_')[1:-4] for m in mssg if 'RSP' in m]
    ])
    rsp = [float(r.split('=')[-1]) for r in rsp]
    rt = [float(r.split('=')[-1]) for r in rt]
    conf = [float(r.split('=')[-1]) for r in conf]
    rsp_df = pd.DataFrame(dict(
        block = np.array(blck).astype('int'),
        trial = np.array(trl). astype('int'),
        trial_unq = [
            val_trl 
            for idx_trl, val_trl in enumerate(trl_unq)
            if 'RSP' in mssg[idx_trl]
        ],
        rsp = rsp,
        rt = rt,
        conf = conf
    ))
    # collect everything in one table
    log_df = log_df.merge(
        stim_df,
        on = ['trial_unq', 'trial', 'block'],
        # just add new data to the matching rows in the main df
        how = 'left'
    ).merge(
        end_df,
        on = ['trial_unq', 'trial', 'block'],
        # just add new data to the matching rows in the main df
        how = 'left'
    ).merge(
        rsp_df,
        on = ['trial_unq', 'trial', 'block'],
        # just add new data to the matching rows in the main df
        how = 'left'
    )
    # save raw logs
    EXPORTPATH = ROOTPATH / '02_Rawdata' / sub / 'log'
    EXPORTPATH.mkdir(exist_ok = True, parents = True)

    log_df.to_csv(
        EXPORTPATH / f'{sub}_{ses}_{mod}.tsv.gz',
        sep = '\t', na_rep = 'n/a',
        index = False
    )   
# %%
