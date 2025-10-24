@Author: Dragan Rangelov <uqdrange>
@Date:   07-3-2019
@Email:  d.rangelov@uq.edu.au
@Last modified by:   uqdrange
@Last modified time: 03-04-2024
@License: CC-BY-4.0

This folder contains code for running DR-MulFea-30 experiment.

There are several folders in the root experiment folder.

BHV subfolder
=============
This folder will contain behavioural data. It is populated automatically.

EEG subfolder
=============
This folder should be used to save EEG data. Please save the EEG data using the following filename format:
sub-<subjectNumber, padded to three figures>_ses-MAIN_eeg

EYE subfolder
=============
This folder will contain eye movements data. It is populated automatically, so the experimenter should not have to do anything.

LOG subfolder
=============
This folder contains logging data. It is populated automatically.

RUN subfolder
=============
The main scripts to run are in the RUN subfolder.

__Main scripts__
There are two scripts: run_DEMO.py, and run_MAIN.py to be run, in that order.
run_DEMO.py contains code for the familiarisation/training session. 
There are several different parts in this session, each presented as a separate block of trials:
1. Training how to report motion on the LEFT.
2. Training how to report motion on the RIGHT.
3. Training how to report the AVERAGE of the motion on the LEFT and the RIGHT.
4. Training how to report the COLOUR of the fixation circle.
5. Training how to report ALL different attributes in random order across trials.
6. Training how to report within a certain response deadline.
7. Training how to maintain fixation.

run_MAIN.py contains code for the main testing session. 

__Helper scripts__

exp_information.json contains list of information to be collected whenever the experiment is run.
This information will have to be provided by filling in fields in a form that appears when the run_* file is run.
The questions are fairly self-explanatory. These are some of the things to be mindful of:
  a) Full screen - Should the display be shown in full screen mode. Leave as it is.
  b) Monitor name - Please give a meaningful name here.
                    I usually use the brand of the display monitor, which is usually written directly on the monitor (e.g., DELL).
                    When you run the script with a give monitor name for the first time, you will be asked to fill in some details about the monitor:
                    the size, the resolution, the distance so that we can compute stimulus size in degrees of visual angle.
                    You only need to do this once, and this information will be saved on display computer. When you run the script next time with the same
                    monitor name (e.g., DELL) that information will be loaded automatically.
  c) Monitor number - this is only necessary if the display computer has two (or more monitors). A typical scenario is that one monitor is in the experimental cabin
                      and the second monitor is in the control room used by the experimenter. In such a scenario, different monitors will be identified with different numbers,
                      e.g., 0 and 1. You will need to run the script once or twice using different monitor numbers, until you find the monitor number for the monitor in the experimental cabin.
                      N.B., this only applies if your multiple monitors are independent, i.e., they have different things presented on them. In case you have several monitors, but all monitors
                      show the same thing, then leave this number as it is, 0.
  d) Monitor refresh rate - Make sure that you enter the true refresh rate of the monitor. You can check this in monitor settings of your OS.
  e) Present feedback - whether or not we want to present feedback. This is checked by default, leave as it is.
  f) Recording EEG -  check this only for the MAIN session. 
  g) Recording eye movements - check this in both DEMO and MAIN sessions.
  h) Response motion -  there are two ways to respond - using circular motion or linear (up-down) motion. Make sure you select "circular".
  i) Simulate - this checkmark is for development purpose only. Do not change its state.
  j-n) Information about participant - fill in as appropriate.
  o) If you selected to record EEG -  there will be a follow-up form asking for the address of the parallel port.
                                      Please enter "0xD050" (i.e., the number that is written as an example), without quotations.

exp_parameters.json contains list of experimental parameters that can be adjusted to your liking.
Each parameter has a "description" field, so it should be easy to understand their meaning.
If you choose to adjust the duration of central motion signal, please remember to also adjust the duration of response deadline.
The duration of the central motion signal should be adjusted in steps of 1 s (e.g., 2 s). I would not go for longer than 2 s because,
if participants could not see motion during 2 s, they probably never will.

exp_instructions.json contains the instruction text shown to participants where each line is a separate string.
If you want to have a blank line in the final instruction text, insert an empty string.
Feel free to adapt the text to your liking. Importantly, please keep the last string ("When you are ready, press SPACE key to start.") intact and as the last entry.

__Other files__
Other files (auxfunctions.py, etc.) contain code necessary for running the experiment, but it should not be modified directly.

If any changes are introduced to any file, please document them in the CHANGES.txt file by listing the date of change and providing a brief description of the change itself.

How to run the experiment
=========================
Double click on the run_*.py file to run it. If you get an notification, just click "OK", "Cancel"
The script should start in a few moments, and, provided all goes well, should finish on its own.
If things do not go well, please record the context of the error (when and how it happened).
Notify me about any issues on d.rangelov@uq.edu.au

How to control the eye tracker
==============================
The initial calibration should be straightforward if you follow the instructions on the screen.
If you switch to camera view, you can use left/right arrow keys on the presentation computer
to switch between different camera views. Use the regular up/down arrow and page up/down keys to adjust pupil and corneal reflex thresholds.

There is a drift correction display at the beginning of every block comprising a single fixation circle at the screen centre.
To accept the fixation, just press <enter> or <space> keys.If all is okay, the trials will start.
If you think that the drift is too large, and you would like to re-calibrate the tracker, press <escape> key during drift correction.
This will switch eye tracker to the setup mode and from there you can re-run calibration.
Once you have calibrated/validated the tracker, press <escape> keys until the trials start again.


Have fun running the experiment!
