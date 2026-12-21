# Gaze prediction

Run `mm-evalkit evaluate gaze` on local observations and timestamped predictions from one or more policies. The evaluation compares the **combined gaze direction** in head coordinates. It measures agreement with the tracker output. A headset that constructs two rays at a fixed depth cannot establish physiological vergence.

## Reproducible example

Install this checkout with `python -m pip install -e .`. Run the following example in an empty directory. It creates one synthetic recording and one policy that always looks forward.

```python
import numpy as np
import pandas as pd

time = np.arange(150) / 75
side = (time >= 1).astype(float)
pd.DataFrame(
    {
        "participant": "example",
        "session": "one",
        "trial": side.astype(int),
        "time_s": time,
        "valid": 1,
        "target_x": 1,
        "target_y": 0,
        "target_z": 0.2 * side,
        "gaze_x": 1,
        "gaze_y": 0,
        "gaze_z": 0.2 * (time >= 1.2),
    }
).to_csv("observations.csv", index=False)
```

```bash
mm-evalkit evaluate gaze --input observations.csv --export-stimulus stimulus.npz
```

```python
import numpy as np

with np.load("stimulus.npz", allow_pickle=False) as data:
    keys = {key: data[key] for key in ("episode", "time_s", "stimulus_id")}
    predicted = np.tile([1.0, 0.0, 0.0], (len(data["time_s"]), 1))
np.savez("forward.npz", **keys, predicted_head=predicted)
```

```bash
mm-evalkit evaluate gaze --input observations.csv --trajectory-path forward.npz --plots-dir results
```

For multiple policies, replace `--trajectory-path` with `--policy-config-file policies.yaml`. Use the standard [policy format](README.md#define-policies). Each entry supplies a unique ID, label and path to one NPZ. Paths resolve from the working directory. The single rollout uses the ID `external`. Reserve `current`, `delayed` and `rotated` for the analytical controls. Choose the paired reference with `--reference` (default `delayed`).

## Compare with simpler controllers

Choose the comparison and delay settings before examining test errors. Run all policies and controls together. For example, this command uses the synthetic recording and policy from the example above.

```bash
mm-evalkit evaluate gaze --input observations.csv --trajectory-path forward.npz --reference external --control lag100 current 100 0 --control smooth delayed 0 40 --plots-dir comparisons
```

Each `--control ID SOURCE LAG_MS TAU_MS` adds a named comparison. The source can be any external policy ID, `current`, `delayed`, `rotated` when poses are present, or `translated` with `--translate`. Generated controls cannot depend on one another. Each ID must be unique. `LAG_MS` adds a pure delay to the source. The evaluator selects the latest available source frame at or before that query time. A delay shorter than the sampling interval can therefore select the previous frame. `TAU_MS` specifies an exponential filter time constant. Zero disables filtering.

For a paired comparison of a controller and its ideal command, export the commanded directions in the same prediction format as the realized directions. Assign them the external IDs `command` and `response` in a policy YAML file. Use `--reference response --control lag20 command 20 0 --control smooth30 command 0 30`. The output includes the direct command, both variants and the response. Align command and response timestamps to the same event in each control interval. Controllers should derive all commands from stimuli alone.

The filter starts at the first available unit direction in each episode. Each subsequent update blends the previous vector and the current unit direction. The previous vector receives weight `exp(−dt / tau)` for the actual elapsed frame time. The resulting direction is normalized for scoring. A zero vector has undefined direction and stops the comparison. Target changes, unscored history and missing tracker observations preserve filter state. All policies share the intersection of available source histories and eligible observations. Longer delays can reduce coverage. `protocol.json` records control sources, delays and time constants in seconds. `--select-policy` still selects among external policies only.

Add `--translate` at scoring time for a stationary world target control. It requires metric targets, head rotations and world positions at every frame. The `translated` prediction reconstructs the target in world coordinates at the visual delay. It subtracts the eye midpoint at the pose delay and rotates the result into that head frame. Compare against `rotated` on the same trials to assess the effect of head displacement. Motion of the target in world coordinates can also affect this difference.

Python callers can pass `controls=[Control("lag100", "current", delay_s=0.1), Control("smooth", "delayed", tau_s=0.04)]` to `compare_gaze`. Import both names from `mm_evalkit.workflows.gaze`. Set `translate=True` to include the stationary world target control.

## Recording formats

Provide one or more files of the same format with `--input`. Use the same files in both commands. Each session needs a unique participant and session pair. Each episode needs a continuous frame clock. Each target presentation needs a unique trial ID within its episode. Give separate recordings different session labels.

### Device independent CSV

The default `--format csv` accepts one row per application frame. These fields also define the DataFrame accepted by `mm_evalkit.workflows.gaze.Study.prepare`. A new device reader can return this table and reuse the entire workflow.

| Fields | Meaning |
| --- | --- |
| `participant`, `session`, `trial` | Nonempty identifiers. Use pseudonyms. |
| `time_s` | Strictly increasing application time in seconds. Prefer relative seconds. |
| `sample_time_s` | Optional device time in seconds. Repeated values identify cached observations. Defaults to application time. |
| `target_x`, `target_y`, `target_z` | Target displacement in metres from the eye midpoint. Axes are forward, up and right. Require positive forward distance. |
| `gaze_x`, `gaze_y`, `gaze_z`, `valid` | Combined head relative direction and tracker validity (0 or 1). Directions are normalized. Zero and missing directions are invalid. |
| `head_qx`, `head_qy`, `head_qz`, `head_qw` | Optional rotation from head to world, both in the same axis convention. Supply all four fields for every frame. |
| `head_position_x`, `head_position_y`, `head_position_z` | Optional eye midpoint in world coordinates in metres. Supply all three coordinates and the head quaternion on every frame, including invalid gaze frames. |
| `episode`, `condition`, `task` | Defaults are `0`, `all` and `step`. Tasks include `step`, `fixation`, `pursuit`, `vor` and `unknown`. |
| `role` | `test` by default. Use `exclude` to preserve unscored history or `calibration` for independent fixation windows. |
| `fresh` | Optional 0 or 1. A reader can mark an update cached before a block began. Repeated sample timestamps always count once. |
| `initiating`, `outcome` | Optional trial labels for `--exclude-initiating` and `--outcome`. |

### OpenXR view space

Use `--format openxr` for a CSV with one row per distinct capture and one session per file. Replace the clock columns with integer `gaze_time_ns`. The reader subtracts the origin before converting to seconds. Use native view axes (right, up, back) for targets and gaze. Head orientation uses the same basis in both spaces. Supply optional eye midpoint positions in world coordinates using the same right, up and back axes. Provide either the combined gaze fields above or `left_x,left_y,left_z,left_valid,right_x,right_y,right_z,right_valid`. For two rays the reader requires both eyes and takes the normalized bisector. Use the device independent format for separately timed display frames.

### Unity world recordings

Use `--format unity --session visit1` for the supported ZIP layout. The reader needs one `unity/` directory with matching `frames_*.csv`, `gaze_*.csv`, `trials_*.csv` and `events_*.jsonl` members. It checks a supplied SHA256SUMS manifest for the files it reads. [The synthetic archive](tests/test_unity_gaze.py) illustrates the column names and events. Other Unity loggers can use the device independent format.

Frame and gaze tables must agree on frame ID, application realtime and paired tracker time. The reader reconstructs a moving board from its centre and the latest placement yaw. The target comes from board offsets in metres. The inverse head rotation maps the combined ray and the displacement from the eye midpoint into the head frame. For translation, pass `--include-position` during both stimulus export and scoring. The Unity reader then retains the world midpoint of the two eye origins. Both eye validity flags and confidence of at least 0.5 are required. First arrivals are identified before cutting active trials. Inactivity starts a new episode.

For an accepted fixation check, add `--calibration CHECK ATTEMPT` in both commands. The reader matches `gazecheck_*.csv` windows to simulation time. Check windows must already exclude settling. The reader keeps them separate from task episodes. Select task conditions for scoring with `--condition` and the recorded stage or stage/design labels.

### GazeBaseVR

Use `--format gazebasevr` for the original random saccade (RAN) and smooth pursuit (PUR) CSV files from [GazeBaseVR v2](https://doi.org/10.6084/m9.figshare.21308391.v2) under CC BY 4.0. Cite [Lohr et al. (2023)](https://doi.org/10.1038/s41597-023-02075-5). The reader inverts the published angular transform and scales target rays to forward depth. Each RAN target is a trial. Each PUR recording is a single trial. These recordings supply no head rotation to the workflow.

## Model exchange

The exported NPZ contains `episode` (zero based consecutive integer runs), `time_s` (seconds from each episode start), `target_head` (N × 3 metres), optional `head_to_world` (N × 3 × 3 proper rotations), optional `head_position_world` (N × 3 metres) and `stimulus_id` (a scalar SHA256 hex string). The digest covers the prefix `mm_evalkit.gaze.v1`, followed by each array name and its row major bytes in the order above, with little endian int64 episode IDs and float64 measurements. For position data, the exporter subtracts the first eye midpoint of each episode from all positions in that episode. The displacements retain world axes. The model receives no gaze directions, subject identifiers or outcomes. Head motion and timing can still be sensitive. Keep files local and observe the data provider's access conditions.

Reset each policy at every new episode. The exporter splits application gaps above 250 ms. A causal predictor uses the current and past inputs at each frame. Return an NPZ with the original `episode`, `time_s` and `stimulus_id` plus finite nonzero `predicted_head` directions (N × 3) in forward, up and right coordinates. The scorer rejects altered frame order, mismatched stimuli and incomplete predictions. The digest checks input identity. Causal policy behaviour requires a separate check by the policy author.

## Scoring protocol

The default uses the first frame that receives each tracker update. The optional `--clock offset` aligns tracker time to frame time using a median offset per participant and session. The optional `--shift-ms` perturbs the prediction query. The scorer selects the latest available prediction within the same trial. Check clock residuals and sample counts before interpreting timing sensitivity. This procedure cannot identify absolute sensor latency.

The scorer excludes the first 400 ms of each episode (`--warmup-ms`) and frames without enough stimulus history. Maintain a continuous lead in for target onset analyses. `current` uses the current target. `delayed` uses the most recent target at the visual delay (`--delay-ms`, default 152). With head poses, `rotated` expresses the delayed target in the more recent head frame (`--pose-delay-ms`, default 8). These settings affect analytical controls. External policies supply their own dynamics. All policies share the same eligible observations.

Calibration requires separate, earlier fixation episodes in each participant session. At least five usable fixation windows must contribute at least three valid updates each. Three directions must exceed 5° pairwise separation for both expected and measured rays. SciPy fits a rotation using time matched unit vectors with equal total weight per fixation. The scorer reports both corrected and raw agreement.

The [movement classifier](src/mm_evalkit/workflows/gaze/events.py) labels candidate intervals from the observed gaze. It uses world directions if poses are available. Otherwise it uses head directions. The defaults require 100°/s for a saccade candidate. Fixation candidates require gaze speed below 20°/s and a target moving at most 2°/s. Pursuit and head compensation require explicit tasks and directional velocity evidence. Tracker noise dominates the speed between consecutive samples at high sampling rates. All speeds except those of saccades therefore describe the displacement over a window of 100 ms around each interval. Gaps and saccades bound this window. Target jumps bound it in all tasks except pursuit. Slower motion next to an event can move the border by up to 100 ms and hide an event shorter than 200 ms. Steps below the saccade threshold count as slow motion. The saccade rule still compares consecutive samples. Gaussian noise of `s` degrees (RMS between samples, equal in both axes) at `r` samples per second produces about `r * exp(-(100 / (r * s))**2)` false saccade candidates per second. At 250 Hz, 0.15° gives 0.2 and 0.2° gives 4.6. Sustained events require two intervals spanning 100 ms. Trial changes, invalid observations and gaps over 100 ms interrupt detection. Validate thresholds against labelled recordings for each device and protocol. These labels cannot establish physiological reflex gain.

## Local reports

`trials.csv` reports great circle errors in degrees. `coverage.csv` records counts and timing residuals. `participants.csv` and `summary.csv` show equal trial and sample weighting within each participant. Each participant contributes equally to cohort means. Paired differences use the selected reference. The 95% percentile intervals resample participants 2,000 times with seed zero. A single participant receives no interval. `event.csv` and `condition.csv` report conditional agreement and coverage.

`--select-policy` chooses the external policy with the lowest average trial error on all other participants and records each held out result in `held_out.csv`. Supply at least two policies and two participants. Use policies trained independently of the evaluation participants. This command evaluates policy selection. It cannot detect prior training leakage.

Each run needs a new output directory. `protocol.json` records the settings. Calibration adds `calibration.csv` and `raw_summary.csv`. The default figures show policy errors, paired differences and the mean time course with observation support. `--save-samples` adds individual samples and a first trial plot. `--no-plots` disables figures. Protect the entire output directory as participant data.

## Fit parameters on separate practice trials

`fit_gaze_parameters` estimates a participant's parameters from a finite grid of precomputed policies. It also evaluates a shared setting for each held out participant. The shared fit excludes every session of that participant. Both methods score the same test trials.

Define the grid and the practice and test conditions before comparing errors. Evaluate all candidates in one run so that each policy uses the same observations. Preserve the trial identifiers when combining sessions. The example uses two sessions from different participants, two candidate update rates and synthetic angular errors.

```python
import pandas as pd

from mm_evalkit.workflows.gaze.fitting import fit_gaze_parameters

grid = pd.DataFrame({"policy": ["low", "high"], "rate_hz": [2, 5]})
trials = pd.DataFrame(
    {
        "participant": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "session": 1,
        "episode": [1, 1, 2, 2] * 2,
        "trial": 1,
        "split": ["practice", "practice", "test", "test"] * 2,
        "policy": ["low", "high"] * 4,
        "samples": 40,
        "mae_deg": [1, 3, 2, 4, 4, 1, 3, 2],
    }
)
fits = fit_gaze_parameters(trials, grid)
print(fits[["participant", "method", "rate_hz", "test_mae_deg"]])
```

For recorded data, filter `trials.csv` to the grid policies and the two prespecified conditions. Pass `split="condition", fit="practice", test="evaluation"` if these are the labels in the table. Each participant session needs both partitions. A trial can occur in only one partition. Each policy must cover every trial with the same sample count. Trial summaries cannot verify the identity of individual frames or detect prior training leakage.

The `personalized` fit minimizes mean trial error in one session. The `held_out` fit first averages practice errors across trials within each remaining participant. Each participant then has equal weight. Ties use the first policy ID in alphabetical order. The output reports the selected parameters, the practice objective (`fit_mae_deg`), mean test error (`test_mae_deg`) and supporting counts. Estimates are restricted to the supplied grid.

## Which parameters change the predicted trajectory?

Use `--sensitivity-grid` to compare a reference policy with symmetric perturbations of each positive numeric parameter. The CSV below describes two gain perturbations and two time constant perturbations. Each ID needs its own prediction in the policy configuration. Additional comparison policies are allowed. Keep the stimulus, initial state, random seed and all other settings fixed.

```csv
policy,gain,time_s
nominal,1,0.1
lower_gain,0.95,0.1
higher_gain,1.05,0.1
shorter,1,0.095
longer,1,0.105
```

```bash
mm-evalkit evaluate gaze --input observations.csv --policy-config-file policies.yml --reference nominal --sensitivity-grid parameters.csv --plots-dir sensitivity
```

The scorer matches the participant, session, episode, trial and frame of each prediction. Each participant has equal weight. Trials receive equal weights within participants. Each frame has equal weight within its trial. The calculation maps each predicted ray to its angular displacement in the plane tangent to the reference ray. This preserves the direction of change across the yaw wrap. Antipodal predictions have an ambiguous direction of displacement.

For each parameter with fractional step `h`, the sensitivity column is the difference between the positive and negative angular displacements divided by `2h`. The singular value decomposition uses all three spatial components of each tangent vector with square root observation weights. This [local sensitivity approach](https://doi.org/10.1038/s41598-021-96293-9) tests whether different parameter changes produce distinguishable patterns in the predicted output.

| File | Interpretation |
| --- | --- |
| `sensitivity_parameters.csv` | `rms_deg` is the root mean square displacement across both perturbations. `sensitivity_deg` is the norm of the derivative with respect to a fractional change. Multiply by 0.01 for a local estimate at 1%. |
| `sensitivity_design.csv` | Observation count, parameter count, relative tolerance, numerical rank and condition number. Rank counts singular values above the largest singular value times the tolerance (default 0.000001). Rank deficiency yields an infinite condition number. |
| `sensitivity_spectrum.csv` | Singular values in decreasing order. Small values indicate weak responses to a parameter combination. |
| `sensitivity_loadings.csv` | Right singular vector coefficients for each mode. Their overall sign is arbitrary. Repeated singular values permit several equivalent bases. |

The asymmetry measure divides the norm of the sum of the two displacement vectors by the sum of their norms. Zero indicates equal and opposite changes. A value near one can indicate a nonlinear response. The value is undefined if both responses vanish. Repeat the sweep at a smaller step to check stability.

The rank describes a local approximation for the tested stimuli and measured directions. Small responses can be difficult to estimate in noisy data even at full numerical rank. Estimate parameter recovery separately using repeated observations or synthetic noise with a justified measurement model. Changing the set of eligible frames changes the sensitivity calculation.

Python callers can pass the parameter table as `sensitivity_grid` to `compare_gaze`. For a subset of trials, call `gaze_sensitivity(samples, grid, reference="nominal")` from `mm_evalkit.workflows.gaze.sensitivity` with the matched sample table. Use `rtol` to test the effect of a different numerical rank tolerance. The CLI records the grid in `protocol.json`. Saving individual samples is optional.
