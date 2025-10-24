'''
Author: Dragan Rangelov (drangelov@swin.edu.au)
File Created: 2025-07-24
-----
Last Modified: 2025-07-24
Modified By: Dragan Rangelov (drangelov@swin.edu.au)
-----
Licence: Creative Commons Attribution 4.0 International
Copyright 2025-2025 Dragan Rangelov, Swinburne University of Technology
'''
#===============================================================================
# issue tracker
#===============================================================================
# DONE: run feature-specific analyses for each presented stimulus
#       1. one central colour, 2. two peripheral motions, 3. one average motion
# DONE: run tunning analyses per cue type 
# TODO: run analyses using just task-relevant trials as training trials
# TODO: check how many trials per task there are?
#===============================================================================
# %% set up plotting
#===============================================================================
# DONE: comment this out before submitting the job
# import matplotlib as mpl
# mpl.use('qt5agg')
# import matplotlib.pyplot as plt
# plt.ion()
#===============================================================================
# %% set up logging
#===============================================================================
import logging
logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s %(levelname)s %(message)s',
    datefmt = '%d-%b-%y %H:%M'
)
#===============================================================================
# %% import libraries
#===============================================================================
import EEG_functions as eegfun
import h5py as hdf
import itertools
import json
import mmodel as mm
import mne
import numpy as np
import pandas as pd
from pathlib import Path
import pickle
from scipy import signal
from scipy import stats as sps
import seaborn as sbn
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.metrics.pairwise import pairwise_distances
from sklearn import svm
from skimage import measure
from statsmodels.stats import multitest
import statsmodels.api as sm
import statsmodels.formula.api as smf
import sys
import TunMah_woutTempGen as dmah
#===============================================================================
# %% setting paths
#===============================================================================
ROOTPATH = Path.cwd().parent
#===============================================================================
# %% Mahalanobis distance
#===============================================================================
epochPaths = sorted(ROOTPATH.rglob("*ses-MAIN_csd-epo.fif.gz"))
badSubs = ['sub-002']
# filter outlier datasets
epochPaths = [
    dpath for dpath in epochPaths
    if dpath.stem.split('_')[0] not in badSubs
]
# DONE: comment this out when submitting jobs to cluster
# IDX_JOB = 0
IDX_JOB = int(sys.argv[1])
dpath = epochPaths[IDX_JOB]
sub, ses, mod = dpath.stem.split('_')
logging.info(f'Analysing {sub}')
epochData = mne.read_epochs(dpath, preload = True)
# drop bad epochs
with (dpath.parent / f'{sub}_{ses}_bads.json').open('r') as f:
    badEpochs = json.load(f)['epochs']
epochData.drop(badEpochs)
bhv_df = epochData.metadata.copy()
csd = epochData.copy().pick('csd').get_data()
# smoothing eeg data
SD = int(epochData.info['sfreq'] * .016)
gwin = signal.windows.gaussian(
    # the window width is 16 SD (-8 to +8). That should be enough.
    16 * SD,
    SD
)
padWidth = int(epochData.info['sfreq'] * .5)
csd = signal.convolve(
    np.pad(
        csd, 
        pad_width = (
            (0, 0), 
            (0, 0), 
            (padWidth, padWidth)
        ),
        mode = 'reflect'
    ), 
    gwin[None, None], 
    'same'
)[..., padWidth:-padWidth]
NCHANS = 16
channels = np.sort(np.angle(
    np.exp(np.arange(
        np.pi/NCHANS,
        2*np.pi+np.pi/NCHANS,
        2*np.pi/NCHANS
    ) * 1j) 
))
bin_width = .5 * np.pi
# # feature-specific analyses per stimulus feature
# cv = list(LeaveOneOut().split(csd))
# for attr in ['left', 'avrg', 'right', 'colr']:
#     logging.info(f'Estimating tuning for {attr.upper()}')
#     thetas = np.angle(np.exp(bhv_df[attr] * 1j))
#     dist = dmah.compute_MahDist(
#         csd, 
#         thetas, 
#         cv, 
#         channels, 
#         bin_width
#     )
#     dist = np.stack(dist)
#     tun = -(dist - dist.mean(1)[:,None])
#     # save tuning data
#     tun_info = mne.create_info(
#         ch_names = [str(ch) for ch in channels.round(2)], 
#         sfreq = epochData.info['sfreq'],
#     )
#     tun_info['description'] = 'Similarity matrices computed using Mahalanobis distance.'
#     epochTun = mne.EpochsArray(
#         tun,
#         tun_info,
#         tmin = epochData.times.min(),
#         events = epochData.events, 
#         event_id = dict([
#             (key, val)
#             for key, val in epochData.event_id.items()
#             if val in epochData.events[:,-1]
#         ]),
#         metadata = epochData.metadata
#     )
#     SAVEPATH = ROOTPATH / '03_Derivatives' / sub
#     SAVEPATH.mkdir(exist_ok = True, parents = True)
#     epochTun.save(
#         SAVEPATH / f'{sub}_{ses}_att-{attr.upper()}_tun-epo.fif.gz',
#         overwrite = True
#     )
# feature-specific analyses per stimulus feature
for attr in ['left', 'avrg', 'right', 'colr']:
    logging.info(f'Estimating tuning for attr-{attr.upper()}')
    dist = []
    idx_trl = []
    for cue in ['left', 'both', 'right', 'centre']:
        logging.info(f'Estimating tuning for cue-{cue.upper()}')
        idx_cue = bhv_df['cue'] == cue
        this_theta = np.angle(np.exp(bhv_df.loc[idx_cue, attr] * 1j))
        this_csd = csd[idx_cue]
        this_cv = list(LeaveOneOut().split(this_csd))
        this_dist = dmah.compute_MahDist(
            this_csd, 
            this_theta, 
            this_cv, 
            channels, 
            bin_width
        )
        dist += [this_dist]
        idx_trl += [np.where(idx_cue)[0]]
    # sort trials back into original sequence 
    dist = np.concatenate(dist)[np.concatenate(idx_trl).argsort()]
    # transform data from distances to similarities
    tun = -(dist - dist.mean(1)[:,None])
    # save tuning data
    tun_info = mne.create_info(
        ch_names = [str(ch) for ch in channels.round(2)], 
        sfreq = epochData.info['sfreq'],
    )
    tun_info['description'] = 'Similarity matrices computed using Mahalanobis distance.'
    epochTun = mne.EpochsArray(
        tun,
        tun_info,
        tmin = epochData.times.min(),
        events = epochData.events, 
        event_id = dict([
            (key, val)
            for key, val in epochData.event_id.items()
            if val in epochData.events[:,-1]
        ]),
        metadata = epochData.metadata
    )
    SAVEPATH = ROOTPATH / '03_Derivatives' / sub
    SAVEPATH.mkdir(exist_ok = True, parents = True)
    epochTun.save(
        SAVEPATH / f'{sub}_{ses}_att-{attr.upper()}_perCue_tun-epo.fif.gz',
        overwrite = True
    )