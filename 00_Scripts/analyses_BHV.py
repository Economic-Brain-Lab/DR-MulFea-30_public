'''
Author: Dragan Rangelov (drangelov@swin.edu.au)
File Created: 2025-07-11
-----
Last Modified: 2025-07-14
Modified By: Dragan Rangelov (drangelov@swin.edu.au)
-----
Licence: Creative Commons Attribution 4.0 International
Copyright 2025-2025 Dragan Rangelov, Swinburne University of Technology
'''
#===============================================================================
# %% issue tracker
#===============================================================================
# NOTE: sub-002 interrupted recording
# NOTE: sub-010 restarted recording after two blocks and one trial in block 3
# NOTE: sub-041 restarted recording after one trial in block 1
# NOTE: sub-009, sub-012, and sub-029 could not do the task, incomplete data set
# NOTE: dropSubs = [sub-004, sub-010, sub-013, sub-034, sub-039]
# TODO: 2. Mixture distribution analyses with shifts, swaps and guesses 
#===============================================================================
# %% set plotting
#===============================================================================
import matplotlib as mpl
mpl.use('qt5agg')
import matplotlib.pyplot as plt
plt.ion()
import seaborn as sbn
#===============================================================================
# %% import libraries
#===============================================================================
import logging as log
import mmodel_new as mm
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats as sps
from statsmodels.stats.multitest import fdrcorrection
#===============================================================================
# %% set paths
#===============================================================================
ROOTPATH = Path().cwd().parent
#===============================================================================
# %% BEHAVIOURAL ANALYSES
#===============================================================================
bhv_files = sorted(ROOTPATH.rglob('**/02_Rawdata/**/*MAIN*bhv*'))
bhv_df = pd.concat([
    pd.read_csv(dfile, sep = '\t', na_values='n\a') 
    for dfile in bhv_files
])
# select only valid trials
bhv_df = bhv_df.loc[bhv_df['abort'] == 'NO']
# get demographics
bhv_df.groupby(['subID'])['subjectAgeYears'].apply(
    lambda x: x.unique()[0]
).reset_index()['subjectAgeYears'].std()
bhv_df.groupby(['subID'])['subjectGender'].apply(
    lambda x: x.unique()[0]
).reset_index().groupby(['subjectGender']).size()
bhv_df.groupby(['subID'])['subjectDominantHand'].apply(
    lambda x: x.unique()[0]
).reset_index().groupby(['subjectDominantHand']).size()
# # convert to proper data types
# bhv_df = bhv_df.astype(dict([
#     (idx, val) for idx, val in pd.read_csv([
#         f for f in bhv_files 
#         if 'sub-001' in f.stem
#     ][0], sep = '\t', na_values='n\a').dtypes.items()
# ]))
# bhv_df = bhv_df.loc[
#     ~bhv_df['subID'].isin([
#         f'sub-{str(sub).rjust(3,"0")}' 
#         for sub in [9, 12, 29] # incomplete data sets
#     ])
# ].copy()
# drop trials without a response
bhv_df = bhv_df.loc[~bhv_df['responseAngle'].isna()]
# compute different estimates of error magnitudes
bhv_df.loc[:,'rspErr'] = np.angle(
    np.exp(bhv_df.loc[:,'dirTarg'] * 1j) 
    / np.exp(bhv_df.loc[:,'responseAngle'] * 1j)
)
bhv_df['absErr'] = np.abs(bhv_df['rspErr'])
bhv_df['sgnErr'] = bhv_df['rspErr'].copy()
for cue in bhv_df['cue'].unique():
    if cue == 'centre':
        # skip colour task
        continue
    idx_cue = bhv_df['cue'] == cue
    if cue in ['both', 'left']:
        bhv_df.loc[idx_cue, 'sgnErr'] *= np.sign(np.angle(
            np.exp(bhv_df.loc[idx_cue, 'dirTarg'] * 1j)
            / np.exp(bhv_df.loc[idx_cue, 'dirRight'] * 1j)
        ).round(3))
    else:
        # swap sign if the target motion was on the right
        bhv_df.loc[idx_cue, 'sgnErr'] *= -np.sign(np.angle(
            np.exp(bhv_df.loc[idx_cue, 'dirTarg'] * 1j)
            / np.exp(bhv_df.loc[idx_cue, 'dirLeft'] * 1j)
        ).round(3))
# get log-transformed response times
bhv_df['logRT'] = np.log(
    # adding a milisecond for RTs = 0
    bhv_df['responseTime'] + .001
)
# standardise measures to remove participant-specific intercept
bhv_df['conf_z'] = bhv_df.groupby(['subID'])['responseConf'].transform(sps.zscore)
bhv_df['absErr_z'] = bhv_df.groupby(['subID'])['absErr'].transform(sps.zscore)
bhv_df['logRT_z'] = bhv_df.groupby(['subID'])['logRT'].transform(sps.zscore)
#===============================================================================
# %% outlier participants
# NOTE: decision threshold p > .01
#       sub-013 is guessing on both colour and motion 
#       sub-004, sub-010, sub-019, sub-034, sub-039 are guessing on motion
#===============================================================================
KS_p = bhv_df.loc[bhv_df['cue'] == 'centre'].groupby(['subID'])['rspErr'].apply(
    lambda x: sps.kstest(x, 'uniform', (-np.pi, 2 * np.pi))[-1].round(5)
).reset_index().rename(columns=dict(rspErr = 'rspErrCol')).merge(
    bhv_df.loc[bhv_df['cue'] != 'centre'].groupby(['subID'])['rspErr'].apply(
        lambda x: sps.kstest(x, 'uniform', (-np.pi, 2 * np.pi))[-1].round(5)
    ).reset_index().rename(columns=dict(rspErr = 'rspErrMot')),
    on = 'subID'
)
dropSubs = KS_p.loc[np.any(KS_p.loc[:,[
    'rspErrCol', 
    'rspErrMot'
]].values > .01, axis = 1), 'subID'].values
# #===============================================================================
# # %% plot individual data
# #===============================================================================
# # plot histograms of error magnitude per task and subject
# bins = np.linspace(-np.pi, np.pi, 12)
# for taskIDX, task in enumerate(np.concatenate([
#     bhv_df['cue'].unique(),
#     # combine all tasks
#     ['all']
# ])):
#     fig = plt.figure(figsize = [12,12])
#     for subIDX, subID in enumerate(bhv_df['subID'].unique()):
#         ax = fig.add_subplot(
#             6, 6, subIDX + 1
#         )
#         sub_ss = bhv_df['subID'] == subID
#         task_ss = bhv_df['cue'] == task
#         if task == 'all':
#             task_ss = ~task_ss
#         ax.hist(bhv_df.loc[
#             sub_ss & task_ss,
#             'responseError'
#         ], bins = bins)
#         ax.set_title(f'{subID}, {task}')
#         ax.set_xlim(-np.pi - .5, np.pi + .5)
#         ax.set_xticks([-np.pi, 0, np.pi])
#         ax.set_xticklabels([-1,0,1])
#         if task == 'all':
#             ax.set_ylim(-40, 720)
#             ax.set_yticks([0, 200, 400, 600])
#             ax.spines['left'].set_bounds(0,600)
#         else:
#             ax.set_ylim(-10, 180)
#             ax.set_yticks([0, 50, 100, 150])
#             ax.spines['left'].set_bounds(0,150)
#         ax.spines['bottom'].set_bounds(-np.pi, np.pi)
#         ax.spines['top'].set_visible(False)
#         ax.spines['right'].set_visible(False)
#         # remove x- and y-axis
#         colIDX = subIDX % 6
#         rowIDX = subIDX // 6
#         if rowIDX < 5:
#             ax.xaxis.set_visible(False)
#             ax.spines['bottom'].set_visible(False)
#         if colIDX > 0:
#             ax.yaxis.set_visible(False)
#             ax.spines['left'].set_visible(False)
#     fig.tight_layout()
#     EXPORTPATH = ROOTPATH / '04_Export'
#     EXPORTPATH.mkdir(exist_ok=True, parents=True)
#     fig.savefig(EXPORTPATH / f'responseErrors_{task}.png', dpi = 600)
#     plt.close('all')
# # plot histograms of confidence reports per task and subject
# bins = np.linspace(0, 1, 12)
# for taskIDX, task in enumerate(np.concatenate([
#     bhv_df['cue'].unique(),
#     # combine all tasks
#     ['all']
# ])):
#     fig = plt.figure(figsize = [12,12])
#     for subIDX, subID in enumerate(bhv_df['subID'].unique()):
#         ax = fig.add_subplot(
#             6, 6, subIDX + 1
#         )
#         sub_ss = bhv_df['subID'] == subID
#         task_ss = bhv_df['cue'] == task
#         if task == 'all':
#             task_ss = ~task_ss
#         ax.hist(bhv_df.loc[
#             sub_ss & task_ss,
#             'responseConf'
#         ], bins = bins)
#         ax.set_title(f'{subID}, {task}')
#         ax.set_xlim(0 - .08, 1 + .08)
#         ax.set_xticks([0, 1])
#         # ax.set_xticklabels([0,1])
#         if task == 'all':
#             ax.set_ylim(-40, 720)
#             ax.set_yticks([0, 200, 400, 600])
#             ax.spines['left'].set_bounds(0,600)
#         else:
#             ax.set_ylim(-10, 180)
#             ax.set_yticks([0, 50, 100, 150])
#             ax.spines['left'].set_bounds(0,150)
#         ax.spines['bottom'].set_bounds(0, 1)
#         ax.spines['top'].set_visible(False)
#         ax.spines['right'].set_visible(False)
#         # remove x- and y-axis
#         colIDX = subIDX % 6
#         rowIDX = subIDX // 6
#         if rowIDX < 5:
#             ax.xaxis.set_visible(False)
#             ax.spines['bottom'].set_visible(False)
#         if colIDX > 0:
#             ax.yaxis.set_visible(False)
#             ax.spines['left'].set_visible(False)
#     fig.tight_layout()
#     EXPORTPATH = ROOTPATH / '04_Export'
#     EXPORTPATH.mkdir(exist_ok=True, parents=True)
#     fig.savefig(EXPORTPATH / f'responseConfidence_{task}.png', dpi = 600)
#     plt.close('all')
# # plot histograms of response times per task and subject
# bins = np.linspace(0, 6, 12)
# for taskIDX, task in enumerate(np.concatenate([
#     bhv_df['cue'].unique(),
#     # combine all tasks
#     ['all']
# ])):
#     fig = plt.figure(figsize = [12,12])
#     for subIDX, subID in enumerate(bhv_df['subID'].unique()):
#         ax = fig.add_subplot(
#             6, 6, subIDX + 1
#         )
#         sub_ss = bhv_df['subID'] == subID
#         task_ss = bhv_df['cue'] == task
#         if task == 'all':
#             task_ss = ~task_ss
#         ax.hist(bhv_df.loc[
#             sub_ss & task_ss,
#             'responseTime'
#         ], bins = bins)
#         ax.set_title(f'{subID}, {task}')
#         ax.set_xlim(0 - .48, 6 + .48)
#         ax.set_xticks([0, 3, 6])
#         # ax.set_xticklabels([0,1])
#         if task == 'all':
#             ax.set_ylim(-40, 720)
#             ax.set_yticks([0, 200, 400, 600])
#             ax.spines['left'].set_bounds(0,600)
#         else:
#             ax.set_ylim(-10, 180)
#             ax.set_yticks([0, 50, 100, 150])
#             ax.spines['left'].set_bounds(0,150)
#         ax.spines['bottom'].set_bounds(0, 6)
#         ax.spines['top'].set_visible(False)
#         ax.spines['right'].set_visible(False)
#         # remove x- and y-axis
#         colIDX = subIDX % 6
#         rowIDX = subIDX // 6
#         if rowIDX < 5:
#             ax.xaxis.set_visible(False)
#             ax.spines['bottom'].set_visible(False)
#         if colIDX > 0:
#             ax.yaxis.set_visible(False)
#             ax.spines['left'].set_visible(False)
#     fig.tight_layout()
#     EXPORTPATH = ROOTPATH / '04_Export'
#     EXPORTPATH.mkdir(exist_ok=True, parents=True)
#     fig.savefig(EXPORTPATH / f'responseTime_{task}.png', dpi = 600)
#     plt.close('all')
#===============================================================================
# %% group level analyses
# NOTE: sub-002 is an EEG outlier
# NOTE: for error magnitudes we need absolute errors (for metacog project), and 
# signed errors (for attention project)
# NOTE: for confidence reports, plot z-scores
# NOTE: for response times, plot log-transformed data
# NOTE: shift locations of error histograms for .25 pirad for left and right mot.
#===============================================================================
# drop outlier participants
dropSubs = np.concatenate([dropSubs, ['sub-002']])
bhv_df = bhv_df.loc[~bhv_df['subID'].isin(dropSubs)]
# get final demographics
bhv_df.groupby(['subID'])['subjectAgeYears'].apply(
    lambda x: x.unique()[0]
).reset_index()['subjectAgeYears'].mean()
bhv_df.groupby(['subID'])['subjectGender'].apply(
    lambda x: x.unique()[0]
).reset_index().groupby(['subjectGender']).size()
bhv_df.groupby(['subID'])['subjectDominantHand'].apply(
    lambda x: x.unique()[0]
).reset_index().groupby(['subjectDominantHand']).size()
# %% group level histograms
# aggregate percentages per participant
bins_err = np.linspace(-np.pi, np.pi, 12)
mid_err = np.angle(np.exp(np.stack([
    bins_err[1:], 
    bins_err[:-1]
]) * 1j).sum(0)).round(3)
bhv_df['serr_bin'] = pd.cut(bhv_df['sgnErr'], bins_err).cat.codes
bins_z = np.linspace(-3, 3, 12)
mid_z = np.stack([bins_z[1:],bins_z[:-1]]).mean(0).round(3)
bhv_df['conf_bin'] = pd.cut(bhv_df['conf_z'], bins_z).cat.codes
bhv_df['aerr_bin'] = pd.cut(bhv_df['absErr_z'], bins_z).cat.codes
bhv_df['logrt_bin'] = pd.cut(bhv_df['logRT_z'], bins_z).cat.codes

bins_df = bhv_df.groupby(['subID', 'cue', 'serr_bin']).size().reset_index().rename(
    columns = {0:'serr_frq'}
).merge(
    bhv_df.groupby(['subID', 'cue', 'aerr_bin']).size().reset_index().rename(
        columns = {0:'aerr_frq'}
    )
).merge(
    bhv_df.groupby(['subID', 'cue', 'conf_bin']).size().reset_index().rename(
        columns = {0:'conf_frq'}
    )
).merge(
    bhv_df.groupby(['subID', 'cue', 'logrt_bin']).size().reset_index().rename(
        columns = {0:'logrt_frq'}
    )
).merge(
    bhv_df.groupby(['subID', 'cue']).size().reset_index().rename(
        columns = {0:'nTrls'}
    ),
    on = ['subID','cue']
)
for dv in ['serr','aerr','logrt', 'conf']:
    bins_df[f'{dv}_p'] = bins_df[f'{dv}_frq'] / bins_df['nTrls']

gav_bins = dict([
    (dv, bins_df.groupby(['cue', f'{dv}_bin'])[f'{dv}_p'].mean().reset_index())
    for dv in ['serr','aerr','logrt','conf']
])
#===============================================================================
# %% plotting grand average distributions across trials
#===============================================================================
# plotting configuration
sbn.set_style('ticks')
sbn.set_palette('husl', 75, desat = .60)
fsmall, fmed, flarge = [8, 10, 11]
# fsmall, fmed, flarge = [10, 11, 11]
plt.rc('font', size=fmed)          # controls default text sizes
plt.rc('font', family='Ubuntu')
plt.rc('axes', facecolor=(0, 0, 0, 0))
plt.rc('axes', titlesize=fsmall)     # fontsize of the axes title
plt.rc('axes', labelsize=fsmall)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('ytick', labelsize=fsmall)    # fontsize of the tick labels
plt.rc('legend', fontsize=fsmall)    # legend fontsize
plt.rc('figure', titlesize=fmed)
# define color palettes
cmap = dict(
    centre = '#afa068',
    left = '#62a0b0',
    both = '#bd85e7',
    right = '#dd889a'
)
#===============================================================================
# %% Signed response errors and response times
#===============================================================================
fig = plt.figure(figsize = (4.4, 2.2))
# plot signed errors
ax = fig.add_subplot(121)
for idx_cue, val_cue in enumerate(['centre','left', 'right', 'both']):
    # shft = [0, -.5, .5, 0][idx_cue] * np.pi
    shft = [0, -1.142, 1.142, 0][idx_cue]
    plt.bar(
        np.angle(np.exp(mid_err * 1j) * np.exp(shft * 1j)).round(3), 
        # np.angle(np.exp(mid_err * 1j)).round(3), 
        gav_bins['serr'].loc[gav_bins['serr']['cue'] == val_cue, 'serr_p'],
        alpha = .7, width = .5, fc = cmap[val_cue], ec = 'black', lw = .7,
        label = val_cue
    )
ax.set_ylim(0,1)
ax.set_yticks([0,.25,.5,.75,1.0])
ax.set_yticklabels(np.linspace(0,100,5).astype('int'))
ax.set_xticks([-np.pi, 0, np.pi])
ax.set_xticklabels([r'$-\pi$', r'$0$', r'$\pi$'])
ax.spines['bottom'].set_bounds(-np.pi, np.pi)
for spine in ['top','right']:
    ax.spines[spine].set_visible(False)
ax.tick_params('both', direction = 'in', length = 2)
ax.set_ylabel('Percentage of trials')
ax.set_xlabel('Response Error [rad]')
# plot logRTs (z-scored per participant)
ax = fig.add_subplot(122)
for idx_cue, val_cue in enumerate(['centre','left', 'right', 'both']):
    idx_bins = (
        (gav_bins['logrt']['cue'] == val_cue)
        &  (gav_bins['logrt']['logrt_bin'] != -1)
    )      
    these_bins = gav_bins['logrt'].loc[idx_bins, 'logrt_bin'].unique()
    shft = [0,0,0,0][idx_cue]
    plt.bar(
        mid_z[these_bins] + shft, 
        gav_bins['logrt'].loc[idx_bins, 'logrt_p'],
        alpha = .7, width = .5, fc = cmap[val_cue], ec = 'black', lw = .7,
        label = val_cue
    )
ax.set_ylim(0,.4)
ax.set_yticks(np.linspace(0,.4,5))
ax.set_yticklabels(np.linspace(0,40,5).astype('int'))
ax.spines['bottom'].set_bounds(-3,3)
for spine in ['top','right']:
    ax.spines[spine].set_visible(False)
ax.tick_params('both', direction = 'in', length = 2)
ax.set_ylabel('Percentage of trials')
ax.yaxis.label.set_visible(False)
ax.set_xticks([-3,0,3]) 
ax.set_xlabel('ln(RT) [z]')

fig.tight_layout(rect = [-.025,-.05,1,.9])

hndl, lbls = ax.get_legend_handles_labels()
ax.legend(
    [hndl[1],hndl[3],hndl[2], hndl[0]],
    ['Left motion', 'Average', 'Right', 'Colour'], 
    ncol = 4, frameon = False,
    loc = 'upper center', 
    bbox_to_anchor = (.5,1), bbox_transform = fig.transFigure,
    handlelength = 1, columnspacing = 1
)
fig.savefig(ROOTPATH / '04_Export' / 'gav_SErrRT.png', dpi = 600)
plt.close('all')
#===============================================================================
# %% Absolute response errors, confidence and response time
#===============================================================================
fig = plt.figure(figsize = (6.6,2.2))
# plot absolute errors (z-scored per participant)
ax = fig.add_subplot(131)
for idx_cue, val_cue in enumerate(['centre','left', 'right', 'both']):
    idx_bins = (
        (gav_bins['aerr']['cue'] == val_cue)
        &  (gav_bins['aerr']['aerr_bin'] != -1)
    )      
    these_bins = gav_bins['aerr'].loc[idx_bins, 'aerr_bin'].unique()
    shft = [0,-.3,.3,0][idx_cue]
    plt.bar(
        mid_z[these_bins] + shft, 
        gav_bins['aerr'].loc[idx_bins, 'aerr_p'],
        alpha = .7, width = .5, fc = cmap[val_cue], ec = 'black', lw = .7,
        label = val_cue
    )
ax.set_ylim(0,.65)
ax.set_yticks([0,.2,.4,.6])
ax.set_yticklabels(np.linspace(0,60,4).astype('int').astype('str'))
ax.spines['bottom'].set_bounds(
    mid_z[these_bins].min() - .3 - .25, 
    mid_z[these_bins].max() + .3 + .25
)
ax.spines['left'].set_bounds(0,.6)
for spine in ['top','right']:
    ax.spines[spine].set_visible(False)
ax.tick_params('both', direction = 'in', length = 2)
ax.set_ylabel('Percentage of trials')
ax.set_xticks([-1,0,1,2,3]) 
ax.set_xlabel('Absolute Error [z]')
# plot confidence reports (z-scored per participant)
ax = fig.add_subplot(132)
for idx_cue, val_cue in enumerate(['centre','left', 'right', 'both']):
    idx_bins = (
        (gav_bins['conf']['cue'] == val_cue)
        &  (gav_bins['conf']['conf_bin'] != -1)
    )      
    these_bins = gav_bins['conf'].loc[idx_bins, 'conf_bin'].unique()
    shft = [0,0,0,0][idx_cue]
    plt.bar(
        mid_z[these_bins] + shft, 
        gav_bins['conf'].loc[idx_bins, 'conf_p'],
        alpha = .7, width = .5, fc = cmap[val_cue], ec = 'black', lw = .7,
        label = val_cue
    )
ax.set_ylim(0,.325)
ax.set_yticks(np.linspace(0,.3,4))
ax.set_yticklabels(np.linspace(0,30,4).astype('int').astype('str'))
ax.spines['left'].set_bounds(0,.3)
ax.spines['bottom'].set_bounds(-3,3)
for spine in ['top','right']:
    ax.spines[spine].set_visible(False)
ax.tick_params('both', direction = 'in', length = 2)
ax.set_ylabel('Percentage of trials')
ax.yaxis.label.set_visible(False)
ax.set_xticks([-3,0,3]) 
ax.set_xlabel('Confidence [z]')
# plot logRTs (z-scored per participant)
ax = fig.add_subplot(133)
for idx_cue, val_cue in enumerate(['centre','left', 'right', 'both']):
    idx_bins = (
        (gav_bins['logrt']['cue'] == val_cue)
        &  (gav_bins['logrt']['logrt_bin'] != -1)
    )      
    these_bins = gav_bins['logrt'].loc[idx_bins, 'logrt_bin'].unique()
    shft = [0,0,0,0][idx_cue]
    plt.bar(
        mid_z[these_bins] + shft, 
        gav_bins['logrt'].loc[idx_bins, 'logrt_p'],
        alpha = .7, width = .5, fc = cmap[val_cue], ec = 'black', lw = .7,
        label = val_cue
    )
ax.set_ylim(0,.325)
ax.set_yticks(np.linspace(0,.3,4))
ax.set_yticklabels(np.linspace(0,30,4).astype('int').astype('str'))
ax.spines['left'].set_bounds(0,.3)
ax.spines['bottom'].set_bounds(-3,3)
for spine in ['top','right']:
    ax.spines[spine].set_visible(False)
ax.tick_params('both', direction = 'in', length = 2)
ax.set_ylabel('Percentage of trials')
ax.yaxis.label.set_visible(False)
ax.set_xticks([-3,0,3]) 
ax.set_xlabel('ln(RT) [z]')

fig.tight_layout(rect = [-.025,-.05,1,.95])

hndl, lbls = ax.get_legend_handles_labels()
ax.legend(
    [hndl[1],hndl[3],hndl[2], hndl[0]],
    ['Left motion', 'Average', 'Right', 'Colour'], 
    ncol = 4, frameon = False,
    loc = 'upper center', 
    bbox_to_anchor = (.5,1), bbox_transform = fig.transFigure,
    handlelength = 1, columnspacing = 1
)
fig.savefig(ROOTPATH / '04_Export' / 'gav_AErrConfRT.png', dpi = 600)
plt.close('all')
# %% plotting absolute error vs confidence
bhv_df['cue_cat'] = bhv_df['cue'].astype('category').cat.reorder_categories([
    'left','both','right', 'centre'
])
fig = plt.figure(figsize=[6.6,1.65])
for idx_cue, val_cue in enumerate(bhv_df['cue_cat'].cat.categories):
    ax = fig.add_subplot(1,4,idx_cue + 1)
    idx_ss = bhv_df['cue'] == val_cue
    plt.plot(
        bhv_df.loc[idx_ss, 'absErr_z'], 
        bhv_df.loc[idx_ss, 'conf_z'], 
        '.', color = cmap[val_cue], alpha = .7, mfc = 'none'
    )
for idx_ax, ax in enumerate(fig.axes):
    ax.set_ylabel('Confidence [z]')
    ax.set_xlabel('Abs. Err. [z]')
    for spine in ['top','right']:
        ax.spines[spine].set_visible(False)
    if idx_ax != 0:
        ax.spines['left'].set_visible(False)
        ax.yaxis.set_visible(False)
    ax.set_title(
        ['Left motion', 'Average', 'Right', 'Colour'][idx_ax], 
        fontsize = fmed
    )
    ax.tick_params('both', direction = 'in', length = 2)

    ax.set_ylim(-5,5)
    ax.set_yticks([-3,0,3])
    ax.spines['left'].set_bounds(-3,3)
    ax.set_xlim(-2, 6.5)
    ax.set_xticks([-1,0,3,6])
    ax.spines['bottom'].set_bounds(-1,6)
    ax.xaxis.label.set_visible(False)
fig.text(.5,.02,'Absolute Error [z]',fontsize = fmed)
fig.tight_layout(rect = [-.02,0,1,1.1])
fig.savefig(ROOTPATH / '04_Export' / 'agg_AErrConf.png', dpi = 600)
plt.close('all')
#===============================================================================
# %% compute metacognitive sensitivity
#===============================================================================
# define function
def computeGamma(featA, featB):
    '''
    computes measure of association between task performance and confidence 
    reports
    
    INPUT
    =====
    featA - 1D array with performance data per trial
    featB - 1D array with confidence reports per trials

    OUTPUT
    ======
    Gamma ratio - scalar value
    '''
    # get upper diagonal of a square matrix that combines pairs of trials
    fA_pairs = np.triu(np.meshgrid(featA,featA), k = 1).reshape(2, -1)
    fA_pairs = fA_pairs[:, ~np.any(fA_pairs == 0, axis = 0)]
    fB_pairs = np.triu(np.meshgrid(featB,featB), k = 1).reshape(2, -1)
    fB_pairs = fB_pairs[:, ~np.any(fB_pairs == 0, axis = 0)]
    # get direction of difference b/w ranks of pairs of trials
    fA_diffs = np.sign(fA_pairs[0] - fA_pairs[1])
    fB_diffs = np.sign(fB_pairs[0] - fB_pairs[1])
    # concatenate pairwise contrasts
    fAB_diff = np.stack([fA_diffs, fB_diffs])
    # drop ties for pairs of trials in either feature
    fAB_diff = fAB_diff[:,~np.any(fAB_diff == 0, axis = 0)]
    # rank difference concordance
    diff_ccrd = fAB_diff[0] * fAB_diff[1]
    # confirm that removing ties went ok
    assert np.unique(diff_ccrd).size == 2
    # compute frequencies
    Nc = (diff_ccrd == 1).sum()
    Nd = (diff_ccrd == -1).sum()
    G = (Nc - Nd) / (Nc + Nd)
    return G
bhv_df['aerr_rnk'] = bhv_df.groupby([
    'subID',
    'cue'
])['absErr_z'].rank(method = 'min')
bhv_df['conf_rnk'] = bhv_df.groupby([
    'subID',
    'cue'
])['conf_z'].rank(method = 'min')
#===============================================================================
# %% aggregate data and export
#===============================================================================
agg_df = bhv_df.groupby(['subID','cue'])['sgnErr'].apply(
    lambda x: mm.cmean(x)
).reset_index().rename(columns = dict(sgnErr = 'serr_M')).merge(
    bhv_df.groupby(['subID','cue'])['sgnErr'].apply(
        lambda x: mm.cstd(x)
    ).reset_index().rename(columns = dict(sgnErr = 'serr_SD')),
    on = ['subID','cue']
).merge(
    bhv_df.groupby(['subID','cue'])['absErr_z'].mean().reset_index().rename(
        columns = dict(absErr_z = 'aerr_M')
    ),
    on = ['subID', 'cue']
).merge(
    bhv_df.groupby(['subID','cue'])['absErr_z'].std().reset_index().rename(
        columns = dict(absErr_z = 'aerr_SD')
    ),
    on = ['subID', 'cue']
).merge(
    bhv_df.groupby(['subID','cue'])['conf_z'].mean().reset_index().rename(
        columns = dict(conf_z = 'conf_M')
    ),
    on = ['subID', 'cue']
).merge(
    bhv_df.groupby(['subID','cue'])['logRT_z'].mean().reset_index().rename(
        columns = dict(logRT_z = 'logrt_M')
    ),
    on = ['subID', 'cue']
).merge(
    bhv_df.groupby(['subID','cue'])[['absErr_z','conf_z']].apply(
        lambda x:
            computeGamma(x['absErr_z'], x['conf_z'])
    ).reset_index().rename(columns = {0: 'Gamma'}),
    on = ['subID', 'cue']
)
# #===============================================================================
# # %% Mixture-distribution modeling
# #===============================================================================
# # check if circular means indeed are shifted
# gav_SErrM = agg_df.groupby(['cue'])['serr_M'].mean().reset_index().merge(
#     agg_df.groupby(['cue'])['serr_M'].std().reset_index().rename(
#         columns = {'serr_M':'serr_SD'}
#     ),
#     on = ['cue']
# )
# gav_SErrM = gav_SErrM.assign(**dict([
#     (['tval', 'pval'][idx_val], val)
#     for idx_val, val in enumerate(zip(
#         *agg_df.groupby(['cue'])['serr_M'].apply(
#             sps.ttest_1samp, 0
#         ).reset_index()['serr_M'].values
#     ))
# ]))
# gav_SErrM['padj'] = fdrcorrection(gav_SErrM['pval'])[-1]
# # NOTE: only (unrecoded) colour reports exhibited clockwise bias
# allMM = []
# for cue in bhv_df['cue'].unique():
#     idx_cue = bhv_df['cue'] == cue
#     bhv_ss = bhv_df.loc[idx_cue]
#     if cue == 'centre':
#         # M is not fixed, no non-targets
#         tmp = bhv_ss.groupby(['subID'])[['dirCol','responseAngle']].apply(
#             lambda x:
#                 mm.mmfit_errors(
#                     # This will estimate mean shift
#                     Et = np.angle(
#                         np.exp(x['dirCol'] * 1j) 
#                         / np.exp(x['responseAngle'] * 1j)
#                     )
#                 )
#         )
#         cname = ('dirCol','responseAngle')
#     elif cue in ['left','right']:
#         # fixed M, the non-cued peripheral motion serves as non-target
#         ntar = list(set(['left','right']) - set([cue]))[0]
#         tmp = bhv_ss.groupby(['subID'])[[
#             'dirLeft',
#             'dirRight',
#             'responseAngle'
#         ]].apply(
#             lambda x:
#                 mm.mmfit_errors(
#                     # This will estimate mean shift
#                     Et = np.angle(
#                         np.exp(x[f'dir{cue.capitalize()}'] * 1j) 
#                         / np.exp(x['responseAngle'] * 1j)
#                     ),
#                     En = np.angle(
#                         np.exp(x[f'dir{ntar.capitalize()}'] * 1j) 
#                         / np.exp(x['responseAngle'] * 1j)
#                     ),
#                     fixM = True
#                 )
#         )

#         cname = ('dirLeft','dirRight','responseAngle')
#     else:
#         # fixed M, the two peripheral motions serve as non-targets
#         tmp = bhv_ss.groupby(['subID'])[[
#             'dirLeft',
#             'dirRight',
#             'dirAvrg',
#             'responseAngle'
#         ]].apply(
#             lambda x:
#                 mm.mmfit_errors(
#                     # This will estimate mean shift
#                     Et = np.angle(
#                         np.exp(x['dirAvrg'] * 1j) 
#                         / np.exp(x['responseAngle'] * 1j)
#                     ),
#                     En = np.stack([
#                         np.angle(
#                             np.exp(x[f'dir{c}'] * 1j) 
#                             / np.exp(x['responseAngle'] * 1j)
#                         )
#                         for c in ['Left','Right']
#                     ]).T,
#                     fixM = True
#                 )
#         )
#         cname = ('dirLeft','dirRight','dirAvrg','responseAngle')
#     # collate fitted parameters
#     K, M, Pt, Pn, Pu, LL = np.stack(tmp.reset_index()[cname].values).T
#     subID = tmp.reset_index()['subID']
#     allMM += [pd.DataFrame(dict(
#         subID = subID,
#         cue = cue,
#         K = K, M = M,
#         Pt = Pt, Pn = Pn, Pu = Pu,
#         LL = LL
#     ))]
# agg_mm = pd.concat(allMM)
# agg_df = agg_df.merge(
#     agg_mm, on = ['subID','cue']
# )
#===============================================================================
# %% Export aggregated data
#===============================================================================
EXPORTPATH = ROOTPATH / '04_Export'
# EXPORTPATH.mkdir(exist_ok = True, parents = True)
# agg_df.to_csv(
#     EXPORTPATH / 'agg_BHV.tsv.gz',
#     sep = '\t', na_rep = 'n/a', index = False
# )
agg_df = pd.read_csv(
    EXPORTPATH / 'agg_BHV.tsv.gz',
    sep = '\t', na_values = 'n/a'
)
agg_df['tar_SD'] = agg_df['K'].apply(mm.k2sd)
# %%
gav_df = agg_df.groupby(['cue'])[[
    'serr_M', 'serr_SD', 'tar_SD',
    'aerr_M', 
    'conf_M', 
    'logrt_M', 
    'Gamma',
    'K', 'M', 'Pt', 'Pn', 'Pu', 'LL'
]].mean().reset_index()
# NOTE: there is a strong underadditive effect for serr_SD
sps.ttest_rel(
    agg_df.loc[agg_df['cue'] == 'left', 'serr_SD'].values 
    + agg_df.loc[agg_df['cue'] == 'right', 'serr_SD'].values,
    agg_df.loc[agg_df['cue'] == 'both', 'serr_SD'].values 
)
# NOTE: there is an almost underadditive effect for tar_SD
sps.ttest_rel(
    agg_df.loc[agg_df['cue'] == 'left', 'tar_SD'].values 
    + agg_df.loc[agg_df['cue'] == 'right', 'tar_SD'].values,
    agg_df.loc[agg_df['cue'] == 'both', 'tar_SD'].values 
)
#===============================================================================
# %% Plotting mixture distribution parameters
#===============================================================================
agg_mm = agg_df[['subID','cue', 'K','Pn','Pu']].copy()
ocat = ['left','both','right','centre']
agg_mm['cue_cat'] = agg_mm['cue'].astype('category').cat.reorder_categories(
    ocat
)
fig = plt.figure(figsize = (6.6,2.2))
gs = fig.add_gridspec(4,3)
for idx_dv, dv in enumerate(['K','Pn','Pu']):
    for idx_cue, cue in enumerate(agg_mm['cue_cat'].cat.categories):
        if not idx_cue:
            ax = fig.add_subplot(gs[idx_cue,idx_dv])
        else: 
            ax = fig.add_subplot(
                gs[idx_cue, idx_dv],
                sharex = fig.axes[idx_dv * 4], sharey = fig.axes[idx_dv * 4]
            )
        sbn.kdeplot(
            data = agg_mm.loc[agg_mm['cue'] == cue], 
            x = dv, ax = ax, cut = 0, color = cmap[cue], fill = True
        )

for idx_ax, ax in enumerate(fig.axes):
    ax.yaxis.set_visible(False)
    if idx_ax % 4 != 3:
        ax.xaxis.set_visible(False)
        ax.spines['bottom'].set_visible(False)
    else:
        if idx_ax % 3 == 0:
            ax.spines['bottom'].set_bounds(0, 100)
        else:
            ax.spines['bottom'].set_bounds(0,1)
        ax.tick_params('both', direction = 'in', length = 2)
        ax.set_xlabel(
            [
                r'$\kappa$', 
                r'$p_{swap}$',
                r'$p_{guess}$' 
            ][idx_ax % 3],
            fontsize = fmed
        )
    for spine in ['left','top', 'right']:
        ax.spines[spine].set_visible(False)
fig.tight_layout(rect = [-.025,-.05,1,1])
fig.subplots_adjust(hspace=-.95)

fig.savefig(ROOTPATH / '04_Export' / 'agg_mmPar.png', dpi = 600)
plt.close('all')

# %%
