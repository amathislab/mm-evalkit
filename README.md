# MM-EvalKit (MuscleMimic Evaluation Kit)

<p align="center">
  <a href="https://pypi.org/project/mm-evalkit/"><img src="https://img.shields.io/pypi/v/mm-evalkit.svg" alt="PyPI version"></a>
  <a href="https://github.com/amathislab/mm-evalkit/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-76B900.svg" alt="License"></a>
  <a href="https://arxiv.org/abs/2603.25544"><img src="https://img.shields.io/badge/Preprint-arXiv-b31b1b" alt="Preprint"></a>
  <a href="https://huggingface.co/collections/amathislab/musclemimic"><img src="https://img.shields.io/badge/-HF%20Assets-FFD21E?logo=huggingface&amp;logoColor=000" alt="HF Assets"></a>
</p>

`mm-evalkit` is the evaluation benchmark for MuscleMimic policies. It compares
rollout NPZ files with recorded human data at three physiological levels:

- kinematics: joint-angle RMSE and waveform correlation;
- kinetics: joint-moment and vertical-GRF RMSE and waveform correlation; and
- neuromuscular behavior: muscle-activation correlation and muscle RSA against
  human EMG.

The gait workflows add motor-control metrics: agonist-antagonist co-contraction,
muscle-synergy structure, joint-space movement smoothness, muscle on/off timing,
and optional 3CC-r fatigue. They also add RSA noise ceilings, equivalence tests,
cluster-based curve tests, and distribution tests. The ULTRA-MoCap workflow adds
smoothness and elbow co-contraction.

The benchmark produces population and subject-matched metrics, human reference
baselines, statistical reports, figures, and exclusion audits.

## Dataset list

MM-EvalKit does not redistribute human recordings. Download each dataset from
its original archive and cite its accompanying paper using the entries in
[Citation and dataset credit](#citation-and-dataset-credit).

| Dataset | Official resources | Evaluation | Analysis unit |
|---|---|---|---|
| Gait120 | [Data](https://doi.org/10.6084/m9.figshare.27677016) · [Paper](https://doi.org/10.1038/s41597-025-05391-0) | Joint angles, joint moments, vertical GRF, muscle activation, and EMG | Subject and gait cycle |
| Wang | [Data](https://doi.org/10.5281/zenodo.6457662) · [Paper](https://doi.org/10.1017/wtc.2023.7) | Joint angles, muscle activation, and EMG | Population gait profile |
| ULTRA-MoCap | [Data](https://doi.org/10.6084/m9.figshare.28751156.v1) · [Paper](https://doi.org/10.1038/s41597-026-06687-5) | Arm kinematics, muscle activation, and EMG | Subject, movement, and trial |

Gait120 provides all three evaluation levels over one retained subject cohort.

## Install

The PyPI distribution is named `mm-evalkit`; it provides the `mm_evalkit` Python
package and the `mm-evalkit` command-line interface. Install it with Python 3.11 or
newer:

```bash
python -m pip install mm-evalkit
```

Synchronized visualization requires the `render` extra:

```bash
python -m pip install 'mm-evalkit[render]'
```

## Configure data paths

```bash
mm-evalkit paths set gait120 /absolute/path/to/Gait120
mm-evalkit paths set wang /absolute/path/to/Wang
mm-evalkit paths set ultra-mocap /absolute/path/to/ULTRA-MoCap
mm-evalkit paths show
```

An explicit `--dataset_dir` on an evaluation command overrides the saved path.

## Define policies

Evaluation commands accept a YAML file containing one or more rollout exports:

```yaml
policies:
  - id: policy-a
    label: "Policy A"
    trajectory_data_path: trajectory_data/policy-a/episodes.npz
    color: "#2a78d6"
    linestyle: "-"
```

The rollout `motion_group` and `traj_id` values determine subject and trial
identity. Compared policies must use the same ordered references.

## Evaluate

### Gait120

```bash
mm-evalkit evaluate gait120 \
  --motion_group GAIT120_TESTING \
  --policy_config_file policies.yaml \
  --plots_dir results/gait120 \
  --kinetics_reference_dir /path/to/gait120-kinetics
```

`--kinetics_reference_dir` enables the kinetics layer. The rollout NPZ provides
policy joint-force and foot-contact-force signals. Human joint moments come
from inverse dynamics; human GRF comes from corrected Gait120 force-plate
measurements.

MuscleMimic exports these signals with `fullbody.eval --use_mujoco
--export_trajectory --export_kinetics`. Activation is sampled before each control
step. GRF is saved in world coordinates at both control and physics frequency.
Gait120 compares the control-rate vertical GRF, normalized by body weight.

### Wang

```bash
mm-evalkit evaluate wang \
  --policy_config_file policies.yaml \
  --plots_dir results/wang
```

### ULTRA-MoCap

```bash
mm-evalkit evaluate ultra-mocap \
  --motion_group ULTRA_MOCAP_BIMANUAL_TESTING_SUBJECTS \
  --policy_config_file policies.yaml \
  --plots_dir results/ultramocap
```

Each run requires an empty output directory. Dataset-specific options are
available through:

```bash
mm-evalkit evaluate --list-datasets
mm-evalkit evaluate gait120 --help
mm-evalkit evaluate wang --help
mm-evalkit evaluate ultra-mocap --help
```

## Outputs

Evaluation outputs include:

- population and subject-matched metric tables;
- waveform and summary figures;
- paired Wilcoxon reports with Holm correction;
- retained-subject and exclusion audits; and
- run manifests where the workflow provides them.

Gait120 kinetics writes `kinetics_profiles.svg`, `kinetics_metrics.svg`,
`kinetics_metrics.csv`, and `kinetics_input_omissions.csv`.

### Motor-control metrics

Waveform RMSE, Pearson correlation, and RSA miss three failure modes of
muscle-driven policies. Correlation and RSA ignore the amplitude of each
channel, so they cannot detect antagonists that fire together. Averaging cycles
cancels jitter that differs between repetitions. Per-muscle scores do not
describe how many independent activation patterns the controller uses. The Gait120
and Wang workflows therefore write `motor_control_metrics.csv` for every gait
selection.

| Metric | Computation | Library | Why it matters |
|---|---|---|---|
| `cocontraction_index` | Shared area of two peak-normalized profiles, `200 * sum(min(a, b)) / sum(a + b)` in percent (Falconer & Winter, 1985), for tibialis anterior with soleus and medial gastrocnemius, the lateral and medial quadriceps-hamstring pairs, and the lateral and medial quadriceps-gastrocnemius pairs (Lewek et al., 2004). A pair with one silent muscle scores 0. | NumPy | Co-contraction stiffens joints and costs energy. Effort-minimizing static optimization avoids it (Crowninshield & Brand, 1981), so the index separates stiffening policies from effort-minimizing ones. Effort and fatigue estimates computed from policy activations rise with co-contraction. |
| `coactivation` | Mean of `min(a, b)` over the cycle on the physical scale: policy activation, and Gait120 EMG relative to maximal voluntary contraction (Boo et al., 2025) | NumPy | The index removes amplitude, and this value keeps it. EMG maps nonlinearly to activation (Buchanan et al., 2004), so policy and human values are reported side by side without a test. |
| `synergy_vaf`, `synergy_count_vaf90` | Variance accounted for by 1 to 6 NMF synergies of the peak-normalized subject-mean profile, and the smallest count with VAF of at least 0.90 (Lee & Seung, 1999; Tresch et al., 2006). A profile that stays below 0.90 with 6 synergies gets the censored count 7. | scikit-learn `NMF` | Four to five synergies account for healthy walking (Ivanenko et al., 2004; Clark et al., 2010). Fewer synergies indicate merged control, as after stroke and in cerebral palsy (Clark et al., 2010; Steele, Rozumalski & Schwartz, 2015). |
| `synergy_similarity` | Mean cosine similarity of matched synergy weights at the median human synergy count. Human-human similarities of disjoint subject pairs form the reference. | scikit-learn `NMF`, SciPy `linear_sum_assignment` | Tests whether the policy groups the same muscles as the matched human. |
| `smoothness_sparc`, `smoothness_ldlj` | Spectral arc length (SPARC) of the joint-space speed and log dimensionless jerk (LDLJ) of the angular-velocity vector per gait cycle (Balasubramanian et al., 2012, 2015; Hogan & Sternad, 2009). Each episode is low-pass filtered at 10 Hz and differentiated as a whole, and the velocity is then cut into cycles. The reference is the trajectory the policy tracked over the same frames. | `monalysa`, SciPy | Human movement is smooth (Flash & Hogan, 1985). Learned controllers can converge to bang-bang control (Seyde et al., 2021), and HCI user models penalize jerk for this reason (Fischer et al., 2021; Miazga et al., 2026). |

Co-contraction and synergies use the subject-mean profiles that the human data
provide. Policy muscles whose peak activation stays below 1 % count as silent,
because peak normalization would otherwise scale their noise to the range of an
active muscle. Smoothness uses raw time series because the linear interpolation
of phase-normalized cycles adds high-frequency content. Values closer to zero
are smoother for both smoothness measures. Subject-based runs also write
`motor_control_tests.csv`: paired Wilcoxon signed-rank tests of each policy
against the matched human or tracked reference, Holm-corrected over all tests of
one policy. With fewer than six non-zero paired differences, no two-sided p can
fall below 0.05. Such rows get `p` NaN, stay descriptive, and leave the Holm
family. Synergy structure depends on the recorded muscles and the task (Steele,
Tresch & Perreault, 2015), so compare synergy metrics only across policies
evaluated on the same muscle set. Full references are in the docstrings of
`mm_evalkit.stats.muscle_coordination`, `mm_evalkit.stats.smoothness`, and
`mm_evalkit.workflows.gait.motor_control`.

Subject-based runs add equivalence tests to `motor_control_tests.csv`. A
non-significant difference test cannot show that a policy matches humans
(Lakens, Scheel & Isager, 2018). The columns `p_tost`, `p_tost_holm`, and
`equivalent` hold two one-sided Wilcoxon signed-rank tests (Schuirmann, 1987) of
the pseudomedian difference. `hl_diff` holds its Hodges-Lehmann estimate. The
margin of interest is 0.5 times the population SD of the reference values. This
fraction is a convention, and a different fraction can change the conclusion. A
bound of half the sample SD declared equivalence in 27 % to 37 % of simulated
datasets whose true difference equaled the margin. The bound is therefore half
of a one-sided BCa lower confidence limit of the SD at level `1 - 0.025 / m` for
the `m` tests of one policy. A row is `equivalent` when `p_tost_holm < 0.025`.
The probability of any false equivalence claim per policy then stays below 0.05.
In the same simulations, this procedure declared equivalence in at most 1.6 % of
datasets. Without a true difference and with paired noise of 0.5 SD, it
declared equivalence in 46 % to 70 % of datasets with 20 subjects and in all
datasets with 120 subjects.
`scripts/simulations/tost_bound.py` reproduces these numbers.

### Inference, timing, and fatigue metrics

The gait workflows write five further result files for every gait selection.

| File | Computation | Library | Why it matters |
|---|---|---|---|
| `rsa_inference.csv` | Lower and upper noise ceiling of the human muscle RDMs (Nili et al., 2014). Policy RSA against the subject RDMs with a t-interval over subjects. In subject-based runs the policy RSM is built from the mean of matched subjects, so a joint bootstrap resamples matched subjects and rebuilds the policy RSM (from 10 matched subjects). A policy RSM with undefined muscle pairs gets a ceiling over its own pairs. | `rsatoolbox`, SciPy | An RSA value can only be judged against the ceiling that between-subject variability allows (Schütt et al., 2023). |
| `curve_clusters.csv`, `curve_summary.csv` | Cluster-based sign-flip permutation tests of per-subject policy-human difference curves over the 100 cycle points, with periodic adjacency and 1000 permutations (Maris & Oostenveld, 2007). The channel p value is the smallest cluster p value, Holm-corrected over the channels of one policy and signal. Muscle curves are tested in subject-matched runs only. | MNE-Python | RMSE and correlation cannot locate where in the gait cycle a policy departs from humans. Clusters give descriptive phase ranges (Pataky, Vanrenterghem & Robinson, 2015). |
| `distribution_tests.csv` | Paired energy-distance permutation test of policy against human per-subject profiles, with the labels swapped within subjects (Székely & Rizzo, 2013). Channels are scaled by their pooled SD. Ratio of mean pairwise distances per signal and channel, with a paired subject bootstrap interval from 10 subjects. | SciPy | Tests whether a subject-matched policy keeps the differences between individuals. A dispersion ratio below 1 means compressed inter-individual variability. |
| `activation_timing_metrics.csv`, `activation_timing_tests.csv` | Active phases above 10, 20, and 30 % of the channel peak, with gaps and bursts shorter than 5 % of the cycle removed. Duty cycle, peak activation, and Jaccard overlap of the active phases. Tests use 20 %, and human-human overlaps of disjoint subject pairs form the reference. | NeuroKit2 `signal_binarize` and `events_find`, scikit-learn | Clinical gait analysis reads EMG as onset and cessation times (Bogey, Barnes & Perry, 1992). A policy can correlate with EMG and still fire in the wrong phase. |
| `fatigue_metrics.csv` | 3CC-r fatigue of every muscle over each rollout, driven by the recorded activations (Xia & Frey Law, 2008; Looft et al., 2018) with functional muscle-group parameters (Frey-Law et al., 2012; Rakshit et al., 2021). The primary value is the lower-limb `mf_rate`, the final fatigued fraction per second. | `myo-sim` (optional extra `fatigue`) | Links policy effort to the fatigue model that MyoSuite and HCI ergonomics studies use (Cheema et al., 2020). |

Curve tests skip channels with fewer than 6 subjects, where the exact sign-flip
test cannot reach p < 0.05. A Holm family of `m` channels can reach
`p_holm < 0.05` only if `m` times the smallest attainable p is below 0.05. This
allows 1, 3, 6, 12, 25, and 49 channels for 6, 7, 8, 9, 10, and 11 or more
subjects. The noise ceiling is reported as a band without an interval. A
bootstrap interval would rerun the ceiling on every resample, which takes
several seconds per resample for 120 subjects. Distribution tests need 7 subjects. Swapping every pair leaves
the energy statistic unchanged, so the smallest p is `2 ** -(n - 1)`.
Activation timing uses profiles averaged over cycles. Bogey, Barnes & Perry (1992)
found that timing read from a plain ensemble average differs from
stride-by-stride timing, and that an intensity-filtered average did not. The
threshold and the minimum duration act as that filter. The rollouts store the
activation state, which lags the neural command that EMG reflects. Policy
muscles whose peak activation stays below 1 % count as silent.
Population-only datasets skip the subject-matched parts. NeuroKit2's
`emg_activation` is avoided in version 0.3.0: it compares a numeric
`duration_min` with run lengths in samples, and it drops the activity that
follows a short pause.

Fatigue metrics need `pip install "mm-evalkit[fatigue]"`. The `myo-sim` package
requires `mujoco<4`, so this extra installs MuJoCo 3. Without it, the stage
prints a note and writes no file. The archive stores the activation state, which
already passed the activation dynamics of the model. The fatigue tracker
therefore passes it through without a second activation filter. In simulated
episodes of 1 to 3 s, the final fatigued fraction of each muscle was within
0.9 % of its fatigue rate F times its activation integral. The deviation grew to
2.8 % at 10 s and 7.9 % at 30 s. For episodes of seconds, the lower-limb
`mf_rate` thus ranks policies like a mean activation weighted by the fatigue
rate of each muscle group. `scripts/simulations/fatigue_linearity.py`
reproduces these numbers. Gait120 EMG is normalized to maximal voluntary
contraction (Boo et al., 2025). The cohort stores mean profiles per step, and
3CC-r integrates the load of a whole episode, so no human fatigue reference
exists. The values rank policies and muscles and do not predict endurance.

The ULTRA-MoCap workflow writes `bimanual_motor_control_metrics.csv` and
`bimanual_motor_control_tests.csv`. They hold SPARC and LDLJ of the primary-joint
trajectory of every repetition and the biceps-triceps co-contraction index
(Gribble et al., 2003), with paired Wilcoxon tests over subjects. Each
co-contraction channel is scaled to the range of the subject's trial-mean
profiles, so the noise floor of a quiet sEMG envelope does not count as
co-contraction (Burden, 2010). The default test split has three subjects, so its
tests are descriptive.

Each dataset command documents its complete configuration through `--help`.
Input archives are validated before analysis starts.

## Synchronized visualization

Renderers synchronize policy motion with human and artificial muscle signals:

```bash
mm-evalkit render gait120 --help
mm-evalkit render ultra-mocap --help
```

## Demos

### Overhead reach (`P11_OverheadReach_180`) · [ULTRA-MoCap dataset](https://doi.org/10.6084/m9.figshare.28751156.v1)

![ULTRA-MoCap overhead-reach demo](https://raw.githubusercontent.com/amathislab/mm-evalkit/main/assets/demos/P11_OverheadReach_180_demo.gif)

### Shoulder rotation (`P12_ShoulderRotation_Normal`) · [ULTRA-MoCap dataset](https://doi.org/10.6084/m9.figshare.28751156.v1)

![ULTRA-MoCap shoulder-rotation demo](https://raw.githubusercontent.com/amathislab/mm-evalkit/main/assets/demos/P12_ShoulderRotation_Normal_demo.gif)

### Gait step (`S052_step01`) · [Gait120 dataset](https://doi.org/10.6084/m9.figshare.27677016)

![Gait120 step demo](https://raw.githubusercontent.com/amathislab/mm-evalkit/main/assets/demos/S052_step01_demo.gif)

## Add a dataset

Dataset adapters declare their source contract, workflow, CLI entrypoint, and
tests. Keep dataset files outside the repository and document their license and
access requirements.

External packages register adapters in `pyproject.toml`:

```toml
[project.entry-points."mm_evalkit.datasets"]
example = "example_package.cli:main"

[project.entry-points."mm_evalkit.renderers"]
example = "example_package.render:prepare_clip"
```

Validation should cover a minimal valid dataset, malformed inputs, alignment,
normalization, metrics, registry discovery, and an end-to-end run. The
[architecture guide](https://github.com/amathislab/mm-evalkit/blob/main/ARCHITECTURE.md)
defines the extension boundaries.

## Development

```bash
git clone https://github.com/amathislab/mm-evalkit.git
cd mm-evalkit
make install-dev
make format
make lint
make test
make precommit
```

Ruff and pre-commit cover every Python file in the repository.

See [Architecture](https://github.com/amathislab/mm-evalkit/blob/main/ARCHITECTURE.md)
for data flow, module ownership, input contracts, and public extension points.

## Citation and dataset credit

If you use MM-EvalKit, cite the MuscleMimic paper:

```bibtex
@article{Li2026MuscleMimic,
  title={Towards Embodied AI with MuscleMimic:
    Unlocking full-body musculoskeletal motor learning at scale},
  author={Li, Chengkun and Wang, Cheryl and Ziliotto, Bianca and
    Simos, Merkourios and Kovecses, Jozsef and Durandau, Guillaume and
    Mathis, Alexander},
  journal={arXiv preprint arXiv:2603.25544},
  year={2026}
}
```

Please also cite every human dataset used in your evaluation:

```bibtex
@article{boo2025comprehensive,
  title={Comprehensive human locomotion and electromyography dataset: Gait120},
  author={Boo, Junyo and Seo, Dongwook and Kim, Minseung and Koo, Seungbum},
  journal={Scientific data},
  volume={12},
  number={1},
  pages={1023},
  year={2025},
  publisher={Nature Publishing Group UK London}
}

@article{wang2023wearable,
  title={A wearable real-time kinetic measurement sensor setup for human locomotion},
  author={Wang, Huawei and Basu, Akash and Durandau, Guillaume and Sartori, Massimo},
  journal={Wearable technologies},
  volume={4},
  pages={e11},
  year={2023},
  publisher={Cambridge University Press}
}

@article{fritsche2026ultra,
  title={ULTRA-MoCap: A multimodal IMU and sEMG dataset for upper body joint kinematics analysis},
  author={Fritsche, Oliver and Camacho, Steven and Hossain, Md Sanzid Bin and Halfpenny, Tyler and Arciniegas, Carlos and Dranetz, Joseph and Hadley, Dexter and Guo, Zhishan and Choi, Hwan},
  journal={Scientific Data},
  volume={13},
  number={1},
  pages={622},
  year={2026},
  publisher={Nature Publishing Group UK London}
}
```
