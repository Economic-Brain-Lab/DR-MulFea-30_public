'''
Author: Dragan Rangelov (drangelov@swin.edu.au)
File Created: 2025-07-23
-----
Last Modified: 2025-07-23
Modified By: Dragan Rangelov (drangelov@swin.edu.au)
-----
Licence: Creative Commons Attribution 4.0 International
Copyright 2025-2025 Dragan Rangelov, Swinburne University of Technology
'''
#===============================================================================
# %% Issue tracker
#===============================================================================
# NOTE: sub-002 is an EEG outlier
# TODO: plot topomap of ERPs averaged across all conditions
# TODO: large GLM of CPP amplitudes with task as predictor:
#       1. Left vs Right - this should reveal no differences
#       2. Overt vs Covert Focused Attention - Colour vs. Single motion
#       3. Covert Focused vs Divided Attention - Single motion vs Average motion
# For both absolute error magnitude (Jay) and confidence judgments (Tom)
# TODO: confirm that analyses were conducted without behavioural outliers
#===============================================================================
# %% set up plotting
#===============================================================================
import matplotlib as mpl
mpl.use('qt5agg')
mpl.interactive(True)
import matplotlib.pyplot as plt
plt.ion()
import seaborn as sbn
#===============================================================================
# %% import libraries
#===============================================================================
import json
import logging
logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s %(levelname)s %(message)s',
    datefmt = '%d-%b-%y %H:%M'
)
import mne
import numpy as np
from scipy import signal
import pandas as pd
from pathlib import Path
import pickle
from pymer4 import Lmer, Lm
import EEG_functions as eegfun
from scipy import stats as sps
from statsmodels.stats import multitest
import statsmodels.formula.api as smf
import sys
#===============================================================================
# %% get files
#===============================================================================
ROOTPATH = Path().cwd().parent
csdFiles = sorted(ROOTPATH.rglob('**/03_Derivatives/**/*_csd-epo.fif.gz'))
badsFiles = sorted(ROOTPATH.rglob('**/03_Derivatives/**/*_bads.json'))
# tunFiles = (
#     set(sorted(ROOTPATH.rglob('**/03_Derivatives/**/*tun-epo.fif.gz')))
#     - set(sorted(ROOTPATH.rglob('**/03_Derivatives/**/*perCue_tun-epo.fif.gz')))
# )
tunFiles = sorted(ROOTPATH.rglob('**/03_Derivatives/**/*perCue_tun-epo.fif.gz'))
# #===============================================================================
# # %% characterise bads
# #===============================================================================
# data_bads = []
# for sub_bad in badsFiles:
#     with sub_bad.open('r') as f:
#         data = json.load(f)
#         sub = sub_bad.stem.split('_')[0]
#         nBadChannels = len(data['channels'])
#         nBadICA = len(data['ICA'])
#         nBadEpochs = len(data['epochs'])
#         data_bads += [[sub, nBadChannels, nBadICA, nBadEpochs]]
# agg_bads = pd.DataFrame(
#     data_bads, 
#     columns = ['subNo', 'nBadChannels', 'nBadICA','nBadEpochs']
# )
# agg_bads.describe()
#===============================================================================
# %% load files and drop bad epochs
#===============================================================================
epoch_data = {}
meta_data = {}
for e_path, b_path in zip(csdFiles, badsFiles):
    sub, ses, mod = e_path.stem.split('_')
    if sub == 'sub-002':
        continue
    logging.info(f'Loading epoched CSD data for {sub}')
    with b_path.open('r') as f:
        bad_epochs = json.load(f)['epochs']
    epochs = mne.read_epochs(e_path)
    epochs.drop(bad_epochs)
    # smoothing eeg data
    SD = int(epochs.info['sfreq'] * .016)
    gwin = signal.windows.gaussian(
        # the window width is 16 SD (-8 to +8). That should be enough.
        16 * SD,
        SD
    )
    padWidth = int(epochs.info['sfreq'] * .5)
    epochs._data = signal.convolve(
        np.pad(
            epochs._data, 
            pad_width = ( 
                (0, 0),
                (0, 0), 
                (padWidth, padWidth)
            ),
            mode = 'reflect'
        ), 
        gwin[None,None], 
        'same'
    )[..., padWidth:-padWidth]
    epoch_data[sub] = epochs
    meta_data[sub] = epochs.metadata
# #===============================================================================
# # %% find outlier participants
# # NOTE: sub-002 is an EEG outlier
# #===============================================================================
# badSub = eegfun.findBadSets([
#     e_data.average().pick('csd').get_data()
#     for e_data in epoch_data.values()
# ])
#===============================================================================
# %% analyse ERPs
#===============================================================================
agg_erp = dict([
    (cue, dict([
        (
            sub_key, 
            # select just trial of a specific task
            sub_val[meta_data[sub_key]['cue'] == cue].average()
        )
        for sub_key, sub_val in epoch_data.items()
    ]))
    # average trials per task
    for cue in ['left', 'both', 'right', 'centre']
])
gav_erp = dict([
    (
        cue_key,
        mne.grand_average([sub_val for sub_val in cue_val.values()])
    )
    for cue_key, cue_val in agg_erp.items()
])
# #===============================================================================
# # %% plot topographies
# #===============================================================================
# n_chns, n_smpls = gav_erp['both'].data.shape
# topo_mask = np.zeros([n_chns, n_smpls], dtype = 'bool')
# topo_times = np.linspace(0,.75,4)
# which_times = gav_erp['both'].time_as_index(topo_times)
# CPP = ['FC1', 'FCz', 'FC2', 'Fz', 'Cz']
# N2b = ['PO3', 'POz', 'PO4']
# picks = mne.pick_channels(gav_erp['both'].ch_names, CPP + N2b)
# which_chnls = picks
# for _time in which_times:
#     topo_mask[which_chnls,_time] =True
# # %% set configuration
# sbn.set_style('ticks')
# sbn.set_palette('husl', 75, desat = .60)
# fsmall, fmed, flarge = [8, 10, 11]
# # fsmall, fmed, flarge = [10, 11, 11]
# plt.rc('font', size=fmed)          # controls default text sizes
# # plt.rc('font', family='Deja Vu Sans')
# plt.rc('axes', facecolor=(0, 0, 0, 0))
# plt.rc('axes', titlesize=fsmall)     # fontsize of the axes title
# plt.rc('axes', labelsize=fsmall)    # fontsize of the x and y labels
# plt.rc('xtick', labelsize=fsmall)    # fontsize of the tick labels
# plt.rc('ytick', labelsize=fsmall)    # fontsize of the tick labels
# plt.rc('legend', fontsize=fsmall)    # legend fontsize
# plt.rc('figure', titlesize=fmed)

# # %% plot topographies
# fig = plt.figure(figsize = (4.4, 4.4))

# axTopo = [
#     plt.subplot2grid(
#         (26,24), 
#         (
#             (idx_ax // 4) * 6, 
#             (idx_ax % 4) * 6
#         ),
#         rowspan = 6,
#         colspan = 6,
#         fig = fig
#     )
#     for idx_ax in range(16)
# ]
# for idx_ax, val_ax in enumerate(axTopo):
#     erp = gav_erp[['centre', 'left', 'right', 'both'][idx_ax // 4]]
#     im = mne.viz.plot_topomap(
#         data = erp.data[:,which_times[idx_ax % 4]],
#         pos = erp.info, 
#         vlim = (-5e-3,5e-3), 
#         sphere = .07, 
#         mask = topo_mask[:, which_times[idx_ax % 4]], 
#         mask_params = dict(
#             markersize = 4, markeredgewidth = .75, linewidth = 0,
#             # markerfacecolor = 'white', markeredgecolor = 'white'
#         ),
#         cmap = 'coolwarm',
#         axes = val_ax
#     )
# for idx_ax, val_ax in enumerate(axTopo[:4]):
#     lbl = [f'{t:.2f}' for t in topo_times][idx_ax]
#     if idx_ax == 0:
#         lbl += ' s'
#     val_ax.set_title(lbl)

# for idx_ax, val_ax in enumerate(axTopo):
#     # skip axes that are not leftmost
#     if idx_ax % 4 > 0: continue
#     lbl = ['Colour', 'Left Motion', 'Right', 'Average'][idx_ax // 4]
#     val_ax.set_ylabel(lbl)

# axCBar = plt.subplot2grid(
#     (26,24), 
#     (25, 0),
#     rowspan = 1,
#     colspan = 24,
#     fig = fig
# )
# plt.colorbar(
#     mappable = im[0], orientation = 'horizontal', cax = axCBar, shrink = .05
# )

# axCBar.tick_params('x', direction = 'inout', length = 5)
# axCBar.set_xticks([-4e-3, 0, 4e-3])
# axCBar.set_xticklabels(['-4', ' 0 $\dfrac{mV}{m^2}$', ' 4'])
# axCBar.tick_params(direction = 'inout', length = 5)

# fig.subplots_adjust(.05,.1,.95,.95)
# fig.savefig(ROOTPATH / '04_Export' / 'gavTopo_v00.png', dpi = 600)
#===============================================================================
# %% compare N2b and CPP across conditions
#===============================================================================
CPP = ['FC1', 'FCz', 'FC2', 'Fz', 'Cz']
# CPP = ['Cz', 'CP1', 'CPz', 'CP2', 'Pz']
N2b = ['PO3', 'POz', 'PO4']
cpp = mne.pick_channels(gav_erp['both'].ch_names, CPP)
n2b = mne.pick_channels(gav_erp['both'].ch_names, N2b)

cpp_erp = np.concatenate([
    np.array([
    [
        agg_erp[task][sub].data[cpp].mean(0)
        for sub in agg_erp[task]
    ]
    for task in ['centre', 'left', 'right', 'both']
    ]), 
    np.array([
        [
            agg_erp[task][sub].data[cpp].mean(0)
            for sub in agg_erp[task]
        ]
        for task in ['left', 'right']
    ]).mean(0)[None]
])

n2b_erp = np.concatenate([
    np.array([
    [
        agg_erp[task][sub].data[n2b].mean(0)
        for sub in agg_erp[task]
    ]
    for task in ['centre', 'left', 'right', 'both']
    ]), 
    np.array([
        [
            agg_erp[task][sub].data[n2b].mean(0)
            for sub in agg_erp[task]
        ]
        for task in ['left', 'right']
    ]).mean(0)[None]
])
# %% compare amplitudes
n2b_LvsR_tval, n2b_LvsR_pval = sps.ttest_rel(
    *n2b_erp[[1,2]],
    axis = 0
)
n2b_LvsR_padj = multitest.fdrcorrection(n2b_LvsR_pval)[1]

cpp_LvsR_tval, cpp_LvsR_pval = sps.ttest_rel(
    *cpp_erp[[1,2]],
    axis = 0
)
cpp_LvsR_padj = multitest.fdrcorrection(cpp_LvsR_pval)[1]

n2b_OvsC_tval, n2b_OvsC_pval = sps.ttest_rel(
    *n2b_erp[[0,4]],
    axis = 0
)
n2b_OvsC_padj = multitest.fdrcorrection(n2b_OvsC_pval)[1]

cpp_OvsC_tval, cpp_OvsC_pval = sps.ttest_rel(
    *cpp_erp[[0,4]],
    axis = 0
)
cpp_OvsC_padj = multitest.fdrcorrection(cpp_OvsC_pval)[1]

n2b_FvsD_tval, n2b_FvsD_pval = sps.ttest_rel(
    *n2b_erp[[4,3]],
    axis = 0
)
n2b_FvsD_padj = multitest.fdrcorrection(n2b_FvsD_pval)[1]

cpp_FvsD_tval, cpp_FvsD_pval = sps.ttest_rel(
    *cpp_erp[[4,3]],
    axis = 0
)
cpp_FvsD_padj = multitest.fdrcorrection(cpp_FvsD_pval)[1]
# %% compute grand averages and standard errors
gav_n2b = n2b_erp.mean(1)
gav_cpp = cpp_erp.mean(1)
n_cond, n_sub, _ = n2b_erp.shape
sem_n2b = np.sqrt(np.var(
    n2b_erp - n2b_erp.mean(0)[None] + n2b_erp.mean(0).mean(0)[None, None],
    axis = 1, ddof = 1
) * (n_cond / (n_cond - 1)) / n_sub)
sem_cpp = np.sqrt(np.var(
    cpp_erp - cpp_erp.mean(0)[None] + cpp_erp.mean(0).mean(0)[None, None],
    axis = 1, ddof = 1
) * (n_cond / (n_cond - 1)) / n_sub)

# %% set configuration
sbn.set_style('ticks')
# define color palettes
cmap = dict(
    centre = '#afa068',
    left = '#62a0b0',
    both = '#bd85e7',
    right = '#dd889a'
)
sbn.set_palette(cmap.values())

fsmall, fmed, flarge = [8, 10, 11]
# fsmall, fmed, flarge = [10, 11, 11]
plt.rc('font', size=fmed)          # controls default text sizes
# plt.rc('font', family='Deja Vu Sans')
plt.rc('axes', facecolor=(0, 0, 0, 0))
plt.rc('axes', titlesize=fsmall)     # fontsize of the axes title
plt.rc('axes', labelsize=fsmall)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('ytick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('legend', fontsize=fsmall)    # legend fontsize
plt.rc('figure', titlesize=fmed)

# %% plot time-courses
fig = plt.figure(figsize = (4.4, 4.4))

axN2b = plt.subplot2grid(
    (24, 1), 
    (0, 0),
    rowspan = 8,
    colspan = 1,
    fig = fig
)

for idx_task, val_task in enumerate(['centre', 'left', 'right', 'both']):
    axN2b.fill_between(
        gav_erp['both'].times,
        gav_n2b[idx_task] - sem_n2b[idx_task],
        gav_n2b[idx_task] + sem_n2b[idx_task],
        color = cmap[val_task], alpha = .3
    )
    axN2b.plot(
        gav_erp['both'].times,
        gav_n2b[idx_task],
        color = cmap[val_task],
        label = ['Color', 'Left Motion', 'Right', 'Average'][idx_task]
    )

axN2b_p = plt.subplot2grid(
    (24, 1), 
    (8, 0),
    rowspan = 4,
    colspan = 1,
    fig = fig
)
for idx_padj, val_padj in enumerate([
    n2b_LvsR_padj, 
    n2b_OvsC_padj, 
    n2b_FvsD_padj
]): 
    axN2b_p.plot(
        gav_erp['both'].times,
        -np.log(val_padj),
        color = 'black', ls = [':', '--', '-' ][idx_padj],
        label = ['L/R', 'O/C', 'F/D'][idx_padj]
    )
axN2b_p.axhline(-np.log(.05), color = 'gray', ls = '-.', lw = .5)

axCPP = plt.subplot2grid(
    (24, 1), 
    (12, 0),
    rowspan = 8,
    colspan = 1,
    fig = fig
)

for idx_task, val_task in enumerate(['centre', 'left', 'right', 'both']):
    axCPP.fill_between(
        gav_erp['both'].times,
        gav_cpp[idx_task] - sem_cpp[idx_task],
        gav_cpp[idx_task] + sem_cpp[idx_task],
        color = cmap[val_task], alpha = .3
    )
    axCPP.plot(
        gav_erp['both'].times,
        gav_cpp[idx_task],
        color = cmap[val_task],
        label = ['Color', 'Left Motion', 'Right', 'Average'][idx_task]
    )

axCPP_p = plt.subplot2grid(
    (24, 1), 
    (20, 0),
    rowspan = 4,
    colspan = 1,
    fig = fig
)
for idx_padj, val_padj in enumerate([
    cpp_LvsR_padj, 
    cpp_OvsC_padj, 
    cpp_FvsD_padj
]): 
    axCPP_p.plot(
        gav_erp['both'].times,
        -np.log(val_padj),
        color = 'black', ls = [':', '--', '-' ][idx_padj],
        label = ['L/R', 'O/C', 'F/D'][idx_padj]
    )
axCPP_p.axhline(-np.log(.05), color = 'gray', ls = '-.', lw = .5)

# %% edit axes
for ax in [axN2b, axCPP]:
    ax.spines['left'].set_position(('data', 0))
    ax.spines['left'].set_bounds(-.002,.002)
    ax.set_yticks([-.002,.002])
    ax.set_yticklabels(['-2','2 $\dfrac{mV}{m^2}$'])
    ax.spines['bottom'].set_position(('data', 0))
    ax.spines['bottom'].set_bounds(-.2,.8)
    ax.set_xlim(-.2,.8)
    ax.set_xticks(np.linspace(-.2,.8, 6).round(1))
    ax.set_xticklabels([''] * 6)
    ax.tick_params('both', direction = 'inout', length = 5)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
axN2b_p.xaxis.set_visible(False)
for spine in axN2b_p.spines.values():
    spine.set_visible(False)
for ax in [axN2b_p, axCPP_p]:
    ax.yaxis.set_visible(False)
    ax.set_xlim(-.2,.8)
    for spine in ['left','top','right']:
        ax.spines[spine].set_visible(False)
    ax.set_ylim(-.5,4.5)
    ax.text(
        .2, -np.log(.05), r'$-\ln(.05)$', fontsize = fsmall, 
        transform = ax.transData, ha = 'center', va = 'center',
        bbox=dict(facecolor='white')
    )
hndl, lbls = axN2b.get_legend_handles_labels()
axN2b.legend(
    [hndl[1],hndl[3],hndl[2], hndl[0]],
    ['Left motion', 'Average', 'Right', 'Colour'], 
    ncol = 4, frameon = False,
    loc = 'upper center', 
    bbox_to_anchor = (.5,1), bbox_transform = fig.transFigure,
    handlelength = 1, columnspacing = 1
)
hndl, lbls = axN2b_p.get_legend_handles_labels()
axN2b_p.legend(
    hndl, ['L vs R', 'O vs C', 'F vs D'],
    ncol = 1, frameon = False,
    loc = 'lower left', 
    bbox_to_anchor = (-.2,3), bbox_transform = axN2b_p.transData,
    handlelength = 2, columnspacing = 1
)
axCPP_p.set_xticklabels(['-.2', '0 s', '.2', '.4', '.6', '.8'])
# %%
fig.subplots_adjust(.05,.05,.95,.95)
fig.savefig(ROOTPATH / '04_Export' / 'gavERP_v00.png', dpi = 600)
#===============================================================================
# %% Large GLMs of absolute errors and confidence reports for N2b and CPP
#===============================================================================
CPP = ['FC1', 'FCz', 'FC2', 'Fz', 'Cz']
# CPP = ['Cz', 'CP1', 'CPz', 'CP2', 'Pz']
N2b = ['PO3', 'POz', 'PO4']
cpp = mne.pick_channels(gav_erp['both'].ch_names, CPP)
n2b = mne.pick_channels(gav_erp['both'].ch_names, N2b)

aggCPP = np.concatenate([
    epoch_data[sub].get_data()[:, cpp].mean(1)
    for sub in epoch_data
])
aggN2b = np.concatenate([
    epoch_data[sub].get_data()[:, n2b].mean(1)
    for sub in epoch_data
])

aggBHV = pd.concat([
    meta_data[sub].assign(sno = int(sub.split('-')[-1]))
    for sub in meta_data
]).reset_index()

aggBHV['tar'] = aggBHV[['left','colr','right','avrg']].values[
    np.arange(aggBHV.shape[0]),
    # get index of target signal
    aggBHV['cue'].apply(
        lambda x: 
            ['left','centre','right','both'].index(x)
    ).values
]
aggBHV['serr'] = np.angle(
    np.exp(aggBHV['tar'] * 1j)
    / np.exp(aggBHV['rsp'] * 1j)
)
aggBHV['aerr'] = np.abs(aggBHV['serr'])
aggBHV['cond'] = aggBHV['cue'].replace(dict(
    left = 'CF',
    right = 'CF',
    centre = 'OF',
    both = 'CD'
))
#===============================================================================
# %% fitting AERR
#===============================================================================
# Overt versus Covert Focused Attention
mdf_aerr_OvC = []
for idx_tsmpl, val_tsmpl in enumerate(
    np.stack([aggN2b,aggCPP]).T
):
    print(f'time sample {idx_tsmpl}')
    tmp_df = aggBHV.copy()
    (
        tmp_df['n2b'],
        tmp_df['cpp']
    ) = val_tsmpl.T
    tmp_df = tmp_df.dropna()
    tmp_df = tmp_df.loc[tmp_df['cond'] != 'CD']
    tmp_df['cond'] = tmp_df['cond'].astype('category').cat.reorder_categories([
        'OF','CF'
    ])
    mdf_aerr_OvC += [smf.mixedlm(
        "aerr ~ n2b * cpp * cond", 
        data = tmp_df,
        groups = tmp_df['sno']
    ).fit()]
# extract statistics
coefs_OvC, stder_OvC, zval_OvC, pval_OvC = np.swapaxes(np.stack([
    mdl.summary().tables[1][[
        'Coef.', 'Std.Err.', 'z', 'P>|z|'
    ]][2:-1].values.astype('float') 
    for mdl in mdf_aerr_OvC
], -1), 0, 1)
padj_OvC = multitest.fdrcorrection(
    pval_OvC.flatten()
)[1].reshape(*pval_OvC.shape)
zval_OvC[padj_OvC >= .05] = 0
efcts_OvC = mdf_aerr_OvC[0].summary().tables[1].index[2:-1].values
# Focused versus Divided Covert Attention
mdf_aerr_FvD = []
for idx_tsmpl, val_tsmpl in enumerate(
    np.stack([aggN2b,aggCPP]).T
):
    print(f'time sample {idx_tsmpl}')
    tmp_df = aggBHV.copy()
    (
        tmp_df['n2b'],
        tmp_df['cpp']
    ) = val_tsmpl.T
    tmp_df = tmp_df.dropna()
    tmp_df = tmp_df.loc[tmp_df['cond'] != 'OF']
    tmp_df['cond'] = tmp_df['cond'].astype('category').cat.reorder_categories([
        'CF','CD'
    ])
    mdf_aerr_FvD += [smf.mixedlm(
        "aerr ~ n2b * cpp * cond", 
        data = tmp_df,
        groups = tmp_df['sno']
    ).fit()]
# extract statistics
coefs_FvD, stder_FvD, zval_FvD, pval_FvD = np.swapaxes(np.stack([
    mdl.summary().tables[1][[
        'Coef.', 'Std.Err.', 'z', 'P>|z|'
    ]][2:-1].values.astype('float') 
    for mdl in mdf_aerr_FvD
], -1), 0, 1)
padj_FvD = multitest.fdrcorrection(
    pval_FvD.flatten()
)[1].reshape(*pval_FvD.shape)
zval_FvD[padj_FvD >= .05] = 0
efcts_FvD = mdf_aerr_FvD[0].summary().tables[1].index[2:-1].values
# %% set configuration
sbn.set_style('ticks')
# define color palettes
cmap = dict(
    centre = '#afa068',
    left = '#62a0b0',
    both = '#bd85e7',
    right = '#dd889a'
)
sbn.set_palette(cmap.values())

fsmall, fmed, flarge = [8, 10, 11]
# fsmall, fmed, flarge = [10, 11, 11]
plt.rc('font', size=fmed)          # controls default text sizes
# plt.rc('font', family='Deja Vu Sans')
plt.rc('axes', facecolor=(0, 0, 0, 0))
plt.rc('axes', titlesize=fsmall)     # fontsize of the axes title
plt.rc('axes', labelsize=fsmall)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('ytick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('legend', fontsize=fsmall)    # legend fontsize
plt.rc('figure', titlesize=fmed)
# %% plotting the models
fig = plt.figure(figsize = (4.4, 4.4))
axMLE_OvC = plt.subplot2grid(
    (30,32), 
    (0, 0),
    rowspan = 15,
    colspan = 30,
    fig = fig
)
im = axMLE_OvC.imshow(
    zval_OvC, 
    aspect = 'auto', cmap = 'coolwarm', 
    vmin = -5, vmax = 5
)
ylbls = [
    'N2b', 
    r'N2b$\times$OC',
    'CPP',
    r'CPP$\times$OC',
    r'N2b$\times$CPP',
    r'N2b$\times$CPP$\times$OC'
]
axMLE_OvC.set_yticks(range(len(ylbls)))
axMLE_OvC.set_yticklabels(ylbls)
axMLE_OvC.set_xticks(gav_erp['both'].time_as_index(np.linspace(-.2,.8,6)))
axMLE_OvC.set_xticklabels([''] * 6)
axMLE_OvC.set_xlim(0,255)
axMLE_OvC.tick_params(direction = 'in', length = 3)

axMLE_FvD = plt.subplot2grid(
    (30,32), 
    (15, 0),
    rowspan = 15,
    colspan = 30,
    fig = fig
)
im = axMLE_FvD.imshow(
    zval_FvD, 
    aspect = 'auto', cmap = 'coolwarm', 
    vmin = -5, vmax = 5
)
ylbls = [
    'N2b', 
    r'N2b$\times$FD',
    'CPP',
    r'CPP$\times$FD',
    r'N2b$\times$CPP',
    r'N2b$\times$CPP$\times$FD'
]
axMLE_FvD.set_yticks(range(len(ylbls)))
axMLE_FvD.set_yticklabels(ylbls)
axMLE_FvD.set_xticks(gav_erp['both'].time_as_index(np.linspace(-.2,.8,6)))
axMLE_FvD.set_xticklabels([
    f"{val_lbl:.1f}"
    if idx_lbl < 5
    else f"{val_lbl:.1f}" + " s"
    for idx_lbl, val_lbl in enumerate(np.linspace(-.2,.8,6))
])
axMLE_FvD.set_xlim(0,255)
axMLE_FvD.tick_params(direction = 'in', length = 3)

axCBar = plt.subplot2grid(
    (30,32), 
    (12, 31),
    rowspan = 6,
    colspan = 1,
    fig = fig
)
plt.colorbar(mappable = im, orientation = 'vertical', cax = axCBar, shrink = .05)
axCBar.tick_params('x', direction = 'inout', length = 5)
axCBar.set_yticks([-5,0,5])
axCBar.set_yticklabels(['-5', ' 0 $z$', ' 5'])
axCBar.tick_params(direction = 'out', length = 3)

fig.subplots_adjust(.2,.06,.92,.98, hspace = 1)
fig.savefig(ROOTPATH / '04_Export' / 'gavMLE_aerr_v00.png', dpi = 600)
#===============================================================================
# %% fitting CONF
#===============================================================================
# Overt versus Covert Focused Attention
mdf_conf_OvC = []
for idx_tsmpl, val_tsmpl in enumerate(
    np.stack([aggN2b,aggCPP]).T
):
    print(f'time sample {idx_tsmpl}')
    tmp_df = aggBHV.copy()
    (
        tmp_df['n2b'],
        tmp_df['cpp']
    ) = val_tsmpl.T
    tmp_df = tmp_df.dropna()
    tmp_df = tmp_df.loc[tmp_df['cond'] != 'CD']
    tmp_df['cond'] = tmp_df['cond'].astype('category').cat.reorder_categories([
        'OF','CF'
    ])
    mdf_conf_OvC += [smf.mixedlm(
        "conf ~ n2b * cpp * cond", 
        data = tmp_df,
        groups = tmp_df['sno']
    ).fit()]
# extract statistics
coefs_OvC, stder_OvC, zval_OvC, pval_OvC = np.swapaxes(np.stack([
    mdl.summary().tables[1][[
        'Coef.', 'Std.Err.', 'z', 'P>|z|'
    ]][2:-1].values.astype('float') 
    for mdl in mdf_conf_OvC
], -1), 0, 1)
padj_OvC = multitest.fdrcorrection(
    pval_OvC.flatten()
)[1].reshape(*pval_OvC.shape)
zval_OvC[padj_OvC >= .05] = 0
efcts_OvC = mdf_conf_OvC[0].summary().tables[1].index[2:-1].values
# Focused versus Divided Covert Attention
mdf_conf_FvD = []
for idx_tsmpl, val_tsmpl in enumerate(
    np.stack([aggN2b,aggCPP]).T
):
    print(f'time sample {idx_tsmpl}')
    tmp_df = aggBHV.copy()
    (
        tmp_df['n2b'],
        tmp_df['cpp']
    ) = val_tsmpl.T
    tmp_df = tmp_df.dropna()
    tmp_df = tmp_df.loc[tmp_df['cond'] != 'OF']
    tmp_df['cond'] = tmp_df['cond'].astype('category').cat.reorder_categories([
        'CF','CD'
    ])
    mdf_conf_FvD += [smf.mixedlm(
        "conf ~ n2b * cpp * cond", 
        data = tmp_df,
        groups = tmp_df['sno']
    ).fit()]
# extract statistics
coefs_FvD, stder_FvD, zval_FvD, pval_FvD = np.swapaxes(np.stack([
    mdl.summary().tables[1][[
        'Coef.', 'Std.Err.', 'z', 'P>|z|'
    ]][2:-1].values.astype('float') 
    for mdl in mdf_conf_FvD
], -1), 0, 1)
padj_FvD = multitest.fdrcorrection(
    pval_FvD.flatten()
)[1].reshape(*pval_FvD.shape)
zval_FvD[padj_FvD >= .05] = 0
efcts_FvD = mdf_conf_FvD[0].summary().tables[1].index[2:-1].values
# %% set configuration
sbn.set_style('ticks')
# define color palettes
cmap = dict(
    centre = '#afa068',
    left = '#62a0b0',
    both = '#bd85e7',
    right = '#dd889a'
)
sbn.set_palette(cmap.values())

fsmall, fmed, flarge = [8, 10, 11]
# fsmall, fmed, flarge = [10, 11, 11]
plt.rc('font', size=fmed)          # controls default text sizes
# plt.rc('font', family='Deja Vu Sans')
plt.rc('axes', facecolor=(0, 0, 0, 0))
plt.rc('axes', titlesize=fsmall)     # fontsize of the axes title
plt.rc('axes', labelsize=fsmall)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('ytick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('legend', fontsize=fsmall)    # legend fontsize
plt.rc('figure', titlesize=fmed)
# %% plotting the models
fig = plt.figure(figsize = (4.4, 4.4))
axMLE_OvC = plt.subplot2grid(
    (30,32), 
    (0, 0),
    rowspan = 15,
    colspan = 30,
    fig = fig
)
im = axMLE_OvC.imshow(
    zval_OvC, 
    aspect = 'auto', cmap = 'coolwarm', 
    vmin = -5, vmax = 5
)
ylbls = [
    'N2b', 
    r'N2b$\times$OC',
    'CPP',
    r'CPP$\times$OC',
    r'N2b$\times$CPP',
    r'N2b$\times$CPP$\times$OC'
]
axMLE_OvC.set_yticks(range(len(ylbls)))
axMLE_OvC.set_yticklabels(ylbls)
axMLE_OvC.set_xticks(gav_erp['both'].time_as_index(np.linspace(-.2,.8,6)))
axMLE_OvC.set_xticklabels([''] * 6)
axMLE_OvC.set_xlim(0,255)
axMLE_OvC.tick_params(direction = 'in', length = 3)

axMLE_FvD = plt.subplot2grid(
    (30,32), 
    (15, 0),
    rowspan = 15,
    colspan = 30,
    fig = fig
)
im = axMLE_FvD.imshow(
    zval_FvD, 
    aspect = 'auto', cmap = 'coolwarm', 
    vmin = -5, vmax = 5
)
ylbls = [
    'N2b', 
    r'N2b$\times$FD',
    'CPP',
    r'CPP$\times$FD',
    r'N2b$\times$CPP',
    r'N2b$\times$CPP$\times$FD'
]
axMLE_FvD.set_yticks(range(len(ylbls)))
axMLE_FvD.set_yticklabels(ylbls)
axMLE_FvD.set_xticks(gav_erp['both'].time_as_index(np.linspace(-.2,.8,6)))
axMLE_FvD.set_xticklabels([
    f"{val_lbl:.1f}"
    if idx_lbl < 5
    else f"{val_lbl:.1f}" + " s"
    for idx_lbl, val_lbl in enumerate(np.linspace(-.2,.8,6))
])
axMLE_FvD.set_xlim(0,255)
axMLE_FvD.tick_params(direction = 'in', length = 3)

axCBar = plt.subplot2grid(
    (30,32), 
    (12, 31),
    rowspan = 6,
    colspan = 1,
    fig = fig
)
plt.colorbar(mappable = im, orientation = 'vertical', cax = axCBar, shrink = .05)
axCBar.tick_params('x', direction = 'inout', length = 5)
axCBar.set_yticks([-5,0,5])
axCBar.set_yticklabels(['-5', ' 0 $z$', ' 5'])
axCBar.tick_params(direction = 'out', length = 3)

fig.subplots_adjust(.2,.06,.92,.98, hspace = 1)
fig.savefig(ROOTPATH / '04_Export' / 'gavMLE_conf_v00.png', dpi = 600)
# #===============================================================================
# # %% Tuning analyses
# #===============================================================================
# agg_tun = {}
# for attr in ['LEFT','RIGHT', 'AVRG', 'COLR']:
#     agg_tun[attr] = {}
#     for tpath in [t for t in tunFiles if attr in t.stem]:
#         # sub, _, _, _ = tpath.stem.split('_')
#         # per cue
#         sub, _, _, _, _ = tpath.stem.split('_')
#         tmp = mne.read_epochs(tpath)
#         # smooth channel responses
#         SD = int(tmp.info['sfreq'] * .016)
#         gwin = signal.windows.gaussian(
#             # the window width is 16 SD (-8 to +8). That should be enough.
#             16 * SD,
#             SD
#         )
#         padWidth = int(tmp.info['sfreq'] * .5)
#         smth_data = signal.convolve(
#             np.pad(
#                 tmp.get_data(), 
#                 pad_width = (
#                     (0, 0), 
#                     (0, 0), 
#                     (padWidth, padWidth)
#                 ),
#                 mode = 'reflect'
#             ), 
#             gwin[None, None], 
#             'same'
#         )[..., padWidth:-padWidth]
#         tmp._data = smth_data
#         agg_tun[attr][sub] = tmp.copy()
# # %%
# av_tun = dict([
#     (attr_key, [   
#         dict([
#             (
#                 task,
#                 sub_val[sub_val.metadata['cue'] == task].average(picks = 'misc')
#             )
#             for task in sub_val.metadata['cue'].unique()
            
#         ])
#         for sub_val in attr_val.values()
#     ])
#     for attr_key, attr_val in agg_tun.items()
# ])
# gav_tun = dict([
#     (
#         f'{attr_key}-{task}', 
#         mne.grand_average([
#             sub[task]
#             for sub in attr_val
#         ])
#     )
#     for attr_key, attr_val in av_tun.items()
#     for task in ['left', 'right', 'centre', 'both']
# ])
# ggav_tun = dict([
#     (
#         key, mne.grand_average([
#             this_val for this_key, this_val in gav_tun.items()
#             if key in this_key
#         ])
#     )
#     for key in ['LEFT', 'RIGHT', 'AVRG', 'COLR']
# ])
# # %%
# for tun_idx, (tun_key, tun_val) in enumerate(ggav_tun.items()):
#     if tun_idx % 4 == 0:
#         plt.figure()
#     # im = plt.imshow(
#     #     tun_val.data, 
#     #     aspect='auto', 
#     #     cmap = 'viridis', 
#     #     vmin = -.0035, 
#     #     vmax = .0035
#     # )
#     # title, task = tun_key.split('-')
#     feat = tun_key
#     title = 'tuning'
#     # plt.plot(
#     #     tun_val.times,
#     #     np.abs(
#     #         (tun_val.data 
#     #         * np.exp(
#     #             np.array(tun_val.ch_names).astype('float') * 1j
#     #         )[:, None]).sum(0)
#     #     ) * np.cos(np.angle(
#     #         (tun_val.data 
#     #         * np.exp(
#     #             np.array(tun_val.ch_names).astype('float') * 1j
#     #         )[:, None]).sum(0)
#     #     )),
#     #     label = task
#     # )
#     plt.plot(
#         tun_val.times,
#         (
#             tun_val.data 
#             * np.cos(np.array(tun_val.ch_names).astype('float'))[:, None]
#         ).sum(0),
#         # label = task
#         label = feat
#     )
#     if tun_idx % 4 == 3:
#         plt.gca().set_title(title)
#         plt.gca().legend(ncols = 4, frameon = False)
# # %%
# for tun_key, tun_val in ggav_tun.items():
#     plt.figure()
#     im = plt.imshow(
#         tun_val.data, 
#         aspect='auto', 
#         cmap = 'viridis', 
#         # vmin = -.0035, 
#         # vmax = .0035
#     )
#     plt.gca().set_title(tun_key)
# # %%
