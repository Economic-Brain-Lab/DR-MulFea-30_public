'''
Author: Dragan Rangelov (drangelov@swin.edu.au)
File Created: 2025-07-08
-----
Last Modified: 2025-07-22
Modified By: Dragan Rangelov (drangelov@swin.edu.au)
-----
Licence: Creative Commons Attribution 4.0 International
Copyright 2025-2025 Dragan Rangelov, Swinburne University of Technology
'''
#===============================================================================
# %% issue tracker
#===============================================================================
# DONE: match the number of start triggers to the number of trials in the logs
# NOTE: triggers were sent at the beginning (EVENT:START) and at the end (END)
#       EVENT:START = block number, EVENT:END = trial number per block
#       triggers that are larger than 255 indicate interruptions in recording
# NOTE: sub-002 - interrupted recording between block 8 and block 9, no loss 
#       sub-010 - one extra trials in logs, the last unique trial, id 855
#       sub-037 and sub-038 had only a few triggers
#       sub-042 - interrupted recording after five blocks
# DONE: annotations fail for sub-041 (ln 114)and sub-035 (ln 203)
#       writing json fails because of numpy arrays
#       finding bad epochs fails
dropSubs = ['sub-037', 'sub-038', 'sub-042']
#===============================================================================
# %% importing libraries
#===============================================================================
# DONE: comment this out prior to submitting the job
# # import functions for plotting
# import matplotlib as mpl
# mpl.use('qt5agg')
# mpl.interactive(True)
# import matplotlib.pyplot as plt
# plt.ion()
# import seaborn as sbn
# # sbn.set()
# import libraries
import json
import logging
logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s %(levelname)s %(message)s',
    datefmt = '%d-%b-%y %H:%M'
)
import mne
import numpy as np
import pandas as pd
from pathlib import Path
import EEG_functions as eegfun
import sys
#===============================================================================
# %% preprocessing and epoching
#===============================================================================
ROOTPATH = Path().cwd().parent
rawFiles = [
    dpath
    for dpath in sorted(ROOTPATH.rglob('*ses-MAIN_eeg-raw.fif.gz'))
    if dpath.stem.split('_')[0] not in dropSubs
]
logFiles = [
    dpath
    for dpath in sorted(ROOTPATH.rglob('*ses-MAIN_log.tsv.gz'))
    if dpath.stem.split('_')[0] not in dropSubs
]   
# %% DONE: comment this prior to submitting a jog
# idx = 32
idx = int(sys.argv[1])
       
rawPath = rawFiles[idx]
logPath = logFiles[idx]

sub, ses, mod = rawPath.stem.split('.')[0].split('_')
subNr = int(sub.split('-')[-1])

bads = {}

# loading raw data
logging.info(f'Loading raw data for {sub}')
raw = mne.io.read_raw_fif(rawPath, preload = True)
log = pd.read_csv(logPath, sep = '\t', na_values = 'n/a')

# drop extra logged trial for sub-010
if sub == 'sub-010':
    log = log.loc[log['trial_unq'] != 855]
# drop first trial for sub-041
if sub == 'sub-041':
    # this will drop first trial (index 0) when merging with EEG triggers
    log['trial_unq'] -= 1

# create unique trial keys
log['event_key'] = [
    f'{trl_unq}_{blk}_{trl}'
    for trl_unq, blk, trl in log[['trial_unq','block', 'trial']].values
]
# add onset times for trials
log = log.merge(
    log.loc[log['event'] == 'START', ['event_key','time']],
    on = 'event_key', how = 'inner', suffixes = ['','_start']
)
# compute event times relative to trial onset
log['time_event'] = log['time'] - log['time_start']

events = mne.find_events(raw)
# drop non-triggers (values out of 0-255)
events = events[events[:,-1] < 256]
smpls, _, trigs = events.T
times = smpls / raw.info['sfreq']
# get onsets of the START event trigger - to align EEG and LOG clocks
trigs_df = pd.DataFrame(dict(
    onset = times.reshape(-1,2)[:,0],
    event_key = [
        f'{idx_trig}_{blk}_{trl}' 
        for idx_trig, [blk, trl] in enumerate(trigs.reshape(-1,2))
    ]
))
log = log.merge(
      trigs_df,
      on = 'event_key', how = 'inner'
)
log['time_trig'] = log['time_event'] + log['onset']
# set annotations
raw.set_annotations(mne.Annotations(
    onset = log.loc[log['abort'] == 'NO','time_trig'],
    duration = .004,
    description = [
        f'{str(trl_unq).rjust(3,"0")}_{str(blk).rjust(3,"0")}_{str(trl).rjust(3,"0")}_{event}'
        for trl_unq, blk, trl, event 
        in log.loc[
            # select only good trials
            log['abort'] == 'NO', 
            ['trial_unq', 'block', 'trial', 'event']
        ].values
    ]
))

# re-referencing
logging.info(f'Re-referencing for {sub}')
avRef, _ = mne.set_eeg_reference(
    raw.copy(),
    projection = False
)
del raw

# low-pass filtering eeg electrodes
logging.info(f'band-pass filtering eeg electrodes for {sub}')
filtered = avRef.copy()
picks = mne.pick_types(filtered.info, meg=False, eeg=True)
filtered.filter(l_freq=.1, h_freq=99, picks=picks)
filtered.notch_filter(50, picks)
del avRef

# band-pass filtering eog electrodes
logging.info(f'band-pass filtering eog electrodes for {sub}')
picks = mne.pick_types(filtered.info, meg=False, eog=True)
filtered.filter(l_freq=1, h_freq=10, picks=picks)

# detection and interpolating bad channels
logging.info(f'interpolating bad channels for {sub}')
eegfun.findBadChannels(filtered)
bads['channels'] = filtered.info['bads']
interpolated = filtered.copy().interpolate_bads(verbose = False)
del filtered

# re-referencing channels
logging.info('re-referencing channels for {}'.format(sub))
interpolated, _ = mne.set_eeg_reference(
    interpolated,
    projection = False
)

# run ICA artefact detection and rejection
logging.info(f'ICA artefact detection and rejection for {sub}')
dwnsmpld_eeg = interpolated.copy().resample(256)
ica = mne.preprocessing.ICA(
    random_state=int(sub.split('-')[-1])
).fit(dwnsmpld_eeg)
ica.exclude = eegfun.findBadICA(
    dwnsmpld_eeg,
    ica,
    epochs = False,
    eog_correlation=3
)
bads['ICA'] = ica.exclude
clean = eegfun.dropBadICA(
    interpolated,
    ica
)
del interpolated
del dwnsmpld_eeg

# CSD transform
csd = mne.preprocessing.compute_current_source_density(
    clean
)
del clean

# epoching time-locked to the onset of coherent motion
events, event_id = mne.events_from_annotations(
    csd,
    regexp='.*SIGNAL',
    verbose=False
)
epochs = mne.Epochs(
    csd,
    events,
    event_id = event_id,
    tmin = -.2, tmax = .8,
    baseline = (-.05,.05), detrend = 1,
    preload= True,
    reject = None, flat = None,
    reject_by_annotation = None
).resample(256)

epochs.metadata = log.loc[(log['abort'] == 'NO') & (log['event'] == 'SIGNAL')]

bads['epochs'] = list(map(
    # need to convert to python integer to save as a json file
    lambda x: int(x),
    eegfun.findBadEpochs(
        epochs,
        # need to pick csd channels as the default is eeg
        picks = mne.pick_types(epochs.info, csd = True)
    )
))

# save data
logging.info(f'saving data for {sub}')
EXPORTPATH = ROOTPATH / '03_Derivatives' / f'{sub}'
EXPORTPATH.mkdir(parents=True, exist_ok=True)
ica.save(str(
    EXPORTPATH
    / f'{sub}_{ses}_ica.fif.gz'
))
csd.save(str(
    EXPORTPATH
    / f'{sub}_{ses}_csd-raw.fif.gz'
))
epochs.save(str(
    EXPORTPATH
    / f'{sub}_{ses}_csd-epo.fif.gz'
))
with open(EXPORTPATH / f'{sub}_{ses}_bads.json', 'a+') as badsFile:
    json.dump(bads, badsFile, indent=2)
