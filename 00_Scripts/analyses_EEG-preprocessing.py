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
# issue tracker
#===============================================================================

#===============================================================================
# importing libraries
#===============================================================================
# TODO: comment this out prior to submitting the job
# %% import functions for plotting
import matplotlib as mpl
mpl.use('qt5agg')
mpl.interactive(True)
import matplotlib.pyplot as plt
plt.ion()
import seaborn as sbn
# sbn.set()
# %% import libraries
import json
import logging
logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s %(levelname)s %(message)s',
    datefmt = '%d-%b-%y %H:%M'
)
import mne
import numpy as np
from pathlib import Path
import EEG_functions as eegfun
import sys
#===============================================================================
# %% preprocessing and epoching
#===============================================================================
ROOTPATH = Path('/home/uqdrange/scratch/DR-MulFea-26')
rawFiles = sorted(ROOTPATH.rglob('*eeg-raw.fif.gz'))
idx = int(sys.argv[1])
dpath = rawFiles[idx]

sub, session, modality = dpath.stem.split('.')[0].split('_')
subNr = int(sub.split('-')[-1])

bads = {}

# loading raw data
logging.info(f'Loading raw data for {sub}')
raw = mne.io.read_raw_fif(dpath, preload = True)
raw.set_montage('standard_1020', on_missing='ignore')

if subNr < 100:
    raw.set_channel_types(dict(
        HEOG = 'eog',
        VEOG = 'eog',
        RM = 'misc',
        LM = 'misc'
    ))
    raw.rename_channels(dict(
        HEOG = 'hEOG',
        VEOG = 'vEOG'
    ))
else:
    info = mne.create_info(
        ch_names=[u'hEOG',u'vEOG'], 
        sfreq=raw.info['sfreq'], 
        ch_types='eog'
    )
    Fp1, Fp2, FT9, FT10 = mne.pick_channels(
        raw.ch_names, 
        ['Fp1', 'Fp2', 'FT9', 'FT10']
    )
    hEOG = raw[FT9][0] - raw[FT10][0]
    vEOG = np.concatenate([raw[Fp1][0],raw[Fp2][0]], 0).mean(0)[None, :]
    newEOG = mne.io.RawArray(np.concatenate([hEOG, vEOG]), info=info)
    raw.add_channels(add_list=[newEOG], force_update_info=True)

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
    regexp='.*_SIGLIFE:1_.*',
    verbose=False
)
epochsPeripheral = mne.Epochs(
    csd,
    events,
    event_id = event_id,
    tmin = -.1, tmax = 1.5,
    baseline = (-.05,.05), detrend = 1,
    preload= True,
    reject = None, flat = None,
    reject_by_annotation = None
).resample(256)

events, event_id = mne.events_from_annotations(
    csd,
    regexp='.*_SIGLIFE:-1_.*',
    verbose=False
)
epochsCentral = mne.Epochs(
    csd,
    events,
    event_id = event_id,
    tmin = -.1, tmax = 1.5,
    baseline = (-.05,.05), detrend = 1,
    preload= True,
    reject = None, flat = None,
    reject_by_annotation = None
).resample(256)

# NOTE: we will not identify bad epochs as the peripheral epochs are 
# quite different depending on their temporal separation from the signal
# save data
logging.info(f'saving data for {sub}')
EXPORTPATH = ROOTPATH / '03_Derivatives' / f'{sub}'
EXPORTPATH.mkdir(parents=True, exist_ok=True)
ica.save(str(
    EXPORTPATH
    / f'{sub}_{session}_ica.fif.gz'
))
csd.save(str(
    EXPORTPATH
    / f'{sub}_{session}_csd-raw.fif.gz'
))
epochsPeripheral.save(str(
    EXPORTPATH
    / f'{sub}_{session}_periph-epo.fif.gz'
))
epochsCentral.save(str(
    EXPORTPATH
    / f'{sub}_{session}_centre-epo.fif.gz'
))
with open(EXPORTPATH / f'{sub}_{session}_bads.json', 'a+') as badsFile:
        json.dump(bads, badsFile, indent=2)
