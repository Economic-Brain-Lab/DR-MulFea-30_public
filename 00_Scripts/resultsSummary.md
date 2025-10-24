# DR-MulFea-30 study  

This study investigated how different task demands and attentional requirements impact response precision and the precision of neural representations of different visual features (motion and colour). In every trial, two peripheral patches of moving dots were shown together with a central annulus for a fixed duration (0.8 s). Different motion directions were shown in the two peripheral patches and the central annulus had a different colour in every trial. In different trials, participants were instructed to pay attention at either the motion direction presented in the left or the right patch, both patches or the colour of the central annulus. At the end of the trial, a response display appeared, inviting participants to report the instructed visual feature. When both motion directions were task-relevant, participants were asked to report the average motion direction, e.g., if the left motion direction was to 11 o'clock and the right motion to 1 o'clock, the correct answer was 12 o'clock. Together with the perceptual judgment, participants also reported their confidence by adjusting the size of the response dial with larger dial indicating higher confidence. As participants performed the task, their brain activity was recorded using electroencephalography (EEG).

## Total N = 36

## Dropped subjects, N = 7
'sub-004', 'sub-010',  
'sub-013', 'sub-019',  
'sub-034', 'sub-039',  
'sub-002'

## Remaining subjects, N = 29
Age M / SD = 24 y.o. / 7  
Female = 23, Male = 6  
Right-handed = 26, Left = 2, Both = 1 

## Signed error analyses
![Grand average signed errors](../04_Export/gav_SErrRT.png)  
The histograms for left and right motion are shifted left and right to increase visibility
The figure shows recoded signed errors such that positive errors denote shifts toward the motion signal on the right and negative errors denote shifts toward motion signal on the left. For colour reports, no recoding was done.

### Testing circular means agains zero
| cue    | serr_M |	serr_SD | tval	| pval	| padj  |  
|--------|--------|---------|-------|-------|-------|  
| both   | 0.195  |	0.708   | 1.479	| 0.150	| 0.214 |  
| centre |-0.026  |	0.032	|-4.507	| 0.000	| 0.000 |  
| left   | 0.151  |	0.563	| 1.441	| 0.161	| 0.214 |  
| right  | 0.064  |	0.749	| 0.461	| 0.648	| 0.648 |  

### Grand averages per cue condition over all dependent variables
| cue	    | serr_M	| serr_SD	| tar_SD	| aerr_M	| conf_M	| logrt_M	| Gamma	| K	    | M	    | Pt	| Pn	| Pu	| LL        |  
|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-------|-------|-------|-------|-------|-------|-----------|  
| both	    | 0.195	    | 1.158	    | 0.653	    | 0.431	    |-0.578	    | 0.102	    |-0.135	| 4.570	| 0.000	| 0.619	| 0.052	| 0.328	| 247.469   |  
| centre	|-0.026	    | 0.268	    | 0.206	    |-0.568	    | 0.722	    | 0.624	    |-0.084	|28.553	|-0.026	| 0.975	| 0.000	| 0.025	| -13.973   |  
| left	    | 0.151	    | 0.943	    | 0.499	    | 0.076	    |-0.064	    |-0.364	    |-0.114	| 9.084	| 0.000	| 0.730	| 0.047	| 0.223	| 177.438   |  
| right	    | 0.064	    | 0.943	    | 0.353	    | 0.060	    |-0.080	    |-0.363	    |-0.104	|12.978	| 0.000	| 0.719	| 0.011	| 0.270	| 175.183   |  

## Confidence analyses
![Grand average absolute errors](../04_Export/gav_AErrConfRT.png)  
Absolute unrecoded errors per participant were z-scored and gran averages were computed across bins of errors.
Similary, confidence and ln(RT) were z-scored per participant. 

![Confidence and absolute errros scatterplot](../04_Export/agg_AErrConf.png)  
Scatterplots show heteroscedastic relationship b/w absolute error and confidence: For higher response precision, the variance in confidence was high and decreased as the response precision decreased. Put differently, the probability of high confidence responses decreases as response precision decreased. This was not the with probability of low confidence responses which is unaffected by response precision.
