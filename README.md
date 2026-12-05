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

### Gait120 inputs

The Gait120 loader does **not** read the original figshare archive directly. It
expects the cleaned redistribution, which carries the per-subject layout the
readers resolve (`Gait120_###_to_###/S###/EMG/ConvertedData.mat` and
`JointAngle/LevelWalking/Trial##/step##.mot`):

```bash
hf download amathislab/Gait120-EMG --repo-type dataset --local-dir /path/to/Gait120
```

The kinetics layer needs a second archive. Human joint moments come from
OpenSim inverse dynamics and human GRF from corrected force-plate recordings;
neither is part of the Gait120 release, and both are published separately as
per-subject, per-trial NPZ files (`S###/S###_Trial##_Step01_Step02.npz`):

```bash
hf download amathislab/Boo_LevelWalking --repo-type dataset --local-dir /path/to/gait120-kinetics
```

Both are redistributions of the original datasets under their own licenses.
Cite the original authors listed in
[Citation and dataset credit](#citation-and-dataset-credit), not the mirrors.
The `hf` command ships with `huggingface_hub`; install it with
`python -m pip install huggingface_hub` if it is not already available.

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
measurements. Both directories come from the archives in
[Gait120 inputs](#gait120-inputs); the dataset path is the cleaned
redistribution rather than the original figshare download.

Supplying `--kinetics_reference_dir` restricts every layer to the subjects that
have an inverse-dynamics trial, because one cohort is shared across layers. A
kinematics-and-EMG run without it therefore reports a larger subject count.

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

Each dataset command documents its complete configuration through `--help`.
Input archives are validated before analysis starts.

## Gait120 comparison figure

`figures/` reproduces one figure: the Gait120 physiological comparison of
MyoFullBody policies across all three levels, right leg only (Gait120 records
EMG on the right side).

- **a** every right-leg joint angle against the MyoFullBody-retargeted Gait120
  reference;
- **b** the matching joint moments and the vertical GRF against Gait120 inverse
  dynamics and force plates;
- **c** policy muscle excitation against MVC-normalized EMG for all eleven
  Gait120 muscles;
- **d** rollout completion and subject-matched agreement: Pearson *r* and RMSE
  per layer, muscle RSA, and muscle peak-height RMSE, next to the Gait120
  between-subject reference.

Each waveform column sits under phase-aligned lateral poses of one rollout,
rendered with Blender.

| File | Role |
|---|---|
| `figures/plot_gait120_comparison.py` | Runs the analysis, caches it, and draws the figure |
| `figures/render_gait120_sequence.py` | Renders the pose strips above the waveform columns |
| `figures/policies.gait120_ppo_init_std.yaml` | Policies of the manuscript figure, and the template for new ones |
| `figures/extract_action_std.py` | Optional: final learned action std per policy and muscle |
| `figures/align_rollout.py` | Only for rollouts whose reference trajectory is unaligned (see below) |

The environment is managed with [uv](https://docs.astral.sh/uv/): `uv run`
creates `.venv` from `pyproject.toml` and `uv.lock` on first use, so no separate
install step is needed. `--dataset_dir` and `--kinetics_reference_dir` are the
two archives from [Gait120 inputs](#gait120-inputs).

### Reproduce the figure

```bash
G=/path/to/Gait120
K=/path/to/gait120-kinetics
OUT=results/gait120-comparison

# 1. Analysis. The first run takes several minutes, writes
#    $OUT/gait120_comparison_cache.pkl and stops, because the poses are missing.
uv run python figures/plot_gait120_comparison.py \
  --dataset_dir $G --kinetics_reference_dir $K \
  --policy_config_file figures/policies.gait120_ppo_init_std.yaml \
  --output_dir $OUT --sequence_dir $OUT/sequence

# 2. Poses: one right stride of one rollout episode, with Gait120 mean GRF and
#    EMG drawn on them. The rollout's exported .mjb model loads only with the
#    MuJoCo version that wrote it (3.7.0 here); Blender 4.5 renders the images.
uv run --with mujoco==3.7.0 python figures/render_gait120_sequence.py \
  --blender /path/to/blender \
  --rollout trajectory_data/mm-kinesis-ppo-init-std-grid/std0p1/seed101/rollout2/myofullbody_episodes_mujoco_GAIT120_TESTING.npz \
  --episode 1 \
  --analysis_cache $OUT/gait120_comparison_cache.pkl \
  --kinetics_reference_dir $K \
  --output_dir $OUT/sequence

# 3. Figure, reusing the cached analysis. --action_std_csv is optional.
uv run python figures/plot_gait120_comparison.py \
  --dataset_dir $G --kinetics_reference_dir $K \
  --policy_config_file figures/policies.gait120_ppo_init_std.yaml \
  --output_dir $OUT --sequence_dir $OUT/sequence \
  --action_std_csv $OUT/action_std.csv
```

Step 3 writes `gait120_comparison.{png,svg,pdf}` and
`gait120_comparison_metrics.csv`, which holds every bar of panel d with its
per-subject values. Colours, labels and line styles are re-read from the policy
YAML on every run. Pass `--refresh` after changing the rollouts or the data.

**Optional action std.** `--action_std_csv` adds a narrow log-scale strip beside
every muscle panel, with one dot per policy at its final learned action std for
that muscle (mean over the group's seeds, with a line spanning them). Without the
flag the figure is otherwise identical. The CSV is read from each rollout's
training checkpoint (`checkpoint_path` in the archive, relative to the
repository root). Reading it needs `orbax-checkpoint` and JAX, which mm-evalkit
does not depend on, so uv adds them for this one command:

```bash
uv run --no-project --python 3.11 --with orbax-checkpoint --with jax --with pyyaml \
  python figures/extract_action_std.py \
  --policy_config_file figures/policies.gait120_ppo_init_std.yaml \
  --output $OUT/action_std.csv
```

### Run it on new policies

Copy `figures/policies.gait120_ppo_init_std.yaml` and list the new rollouts:

```yaml
policies:
  - id: my-policy-seed101          # -seed<N> or -seed<N>-r<M> suffixes are pooled
    label: "My policy (seed 101)"  # a trailing "(seed ...)" tag is dropped from the legend
    trajectory_data_path: trajectory_data/my-policy/seed101/myofullbody_episodes_mujoco_GAIT120_TESTING.npz
    color: "#2a78d6"
    linestyle: "-"                 # a dashed policy also gets dashed-outline bars
```

Policies whose ids differ only by the seed suffix become one trace: profiles
are averaged over seeds with a ±1 SD band, and each bar is the mean ± SD over
seeds, with one dot per subject (whisker: its SD over seeds). Seeds of one
group must share colour, line style and label. A policy without a seed suffix
is drawn on its own.

The 15 retained subjects depend only on which Gait120 subjects have a Trial05
inverse-dynamics reference, not on the policies (S051, S055, S056, S060 and S118
have none). A new comparison therefore reuses the existing pose sequence, and
steps 1 and 3 collapse into one command:

```bash
uv run python figures/plot_gait120_comparison.py \
  --dataset_dir $G --kinetics_reference_dir $K \
  --policy_config_file my_policies.yaml \
  --output_dir results/gait120-comparison-mine \
  --sequence_dir results/gait120-comparison/sequence
```

Each rollout must be a MuscleMimic export of the `GAIT120_TESTING` motion group
(`fullbody.eval --use_mujoco --export_trajectory --export_kinetics`), with
muscle commands, touch observations and embedded kinetics. All compared
rollouts must contain the same ordered motions with identical reference
trajectories; the analysis checks this before it starts. The poses and their
overlays depend only on the rollout used for the poses and on the retained
Gait120 subjects (the `retained subjects` line the script prints).

Some exports carry an unaligned `episode_N_traj_qpos`, the reference
trajectory the policy tracks, in which the coupled knee's dependent degrees of
freedom have not been recomputed. Such an archive fails the
identical-reference check. Copy an aligned reference into it first:

```bash
uv run python figures/align_rollout.py \
  --source rollouts/new_policy.npz \
  --reference rollouts/aligned_policy.npz \
  --output rollouts/new_policy_aligned.npz
```

Only `traj_qpos` is rewritten, and only after both archives are checked to
agree on episode count, joint names, motion names, and the trajectory each
episode refers to.

### Analysis choices

The figure has one fixed analysis recipe, recorded in the cache. A cache built
any other way is refused.

- **Cohort.** Every layer uses one subject cohort: the Gait120 Trial05 subjects
  with an inverse-dynamics trial that every policy covers. The PPO init-std
  figure retains 15 subjects.
- **Stride clock.** Every simulated signal (angles, moments, GRF and
  excitation) is cut on the same simulated right stride: the touch-sensor
  stride that overlaps the trial's Gait120 force-plate right stride. That
  stride is resampled to 0–100 % against the matching human stride. A stride
  must be fully covered by state and kinetics samples, so episodes that end
  early, or whose stride is not covered, are left out and counted.
- **Kinematic reference.** Joint angles are compared with the
  MyoFullBody-retargeted Gait120 motion that the policies tracked, cut on the
  same force-plate stride, rather than with OpenSim IK.
- **Muscle signal.** Policy muscle traces are excitation,
  `clip(muscle_commands, 0, 1)`. Excitation and normalized EMG share no
  common scale, so muscles are scored by correlation and RSA. The peak-height
  RMSE compares MVC-normalized EMG peaks with excitation peaks over the phases
  both cover.

## Synchronized visualization

Renderers synchronize policy motion with human and artificial muscle signals:

```bash
mm-evalkit render gait120 --help
mm-evalkit render ultra-mocap --help
```

Gait120 video comparisons also default to excitation. Use
`mm-evalkit render gait120 ... --muscle_signal activation` for activation.
The selected signal controls both the policy EMG comparison and tendon styling;
the video legend and metadata record its identity. Analysis and rendering share
the same signal decoder and state timeline. Missing commands raise an error
instead of falling back to activation. ULTRA-MoCap retains its activation protocol.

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
