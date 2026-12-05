"""Blender lateral gait poses for the pose strips of ``plot_gait120_comparison.py``.

Four strips are rendered over one right stride of one exported MyoFullBody
rollout episode, at 0, 20, ..., 100 % of the stride:

* ``joints`` -- bones with hip, knee, ankle, subtalar and MTP landmarks;
* ``kinetics_gait120`` -- bones with the Gait120 mean vertical GRF as an arrow;
* ``muscles-thigh_gait120`` and ``muscles-shank_gait120`` -- bones with the
  muscle paths of each ``MUSCLE_GROUPS`` entry coloured by Gait120 mean
  MVC-normalized EMG on a 0--1 scale.

The stride is the simulated right stride matched to the episode's Gait120
force-plate stride, the clock of the comparison figure's analysis. Poses are
one policy rollout, because there is no human skeleton to render; the overlays
are Gait120 averages read from the figure's analysis cache (``--analysis_cache``),
so one rendering serves any set of compared policies. Stance bars mark where
mean Gait120 vertical GRF exceeds 0.05 BW. Root translation is removed for an
in-place sequence; articulated joint positions are preserved. The manifest
records each pose's hip projection, so the figure can place every pose exactly
on its phase tick.

Needs Blender (``--blender``). The rollout's exported ``.mjb`` model loads only
with the MuJoCo version that wrote it, so run with that version, e.g.
``uv run --with mujoco==3.7.0 python figures/render_gait120_sequence.py ...``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle
import re
import subprocess
import sys
from pathlib import Path

PHASES = [0, 20, 40, 60, 80, 100]
# Every Gait120 EMG muscle, one muscle strip per group, so each strip shows a
# readable handful of paths.
MUSCLE_GROUPS = {
    "thigh": ["vaslat_r", "vasmed_r", "recfem_r", "bflh_r", "semiten_r"],
    "shank": ["tibant_r", "gasmed_r", "gaslat_r", "soleus_r", "perlong_r", "perbrev_r"],
}
JOINTS = ["hip_flexion_r", "knee_angle_r", "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r"]
# Landmark radius [m]: the foot joints sit a few centimetres apart.
JOINT_RADIUS = {
    "hip_flexion_r": 0.018,
    "knee_angle_r": 0.018,
    "ankle_angle_r": 0.015,
    "subtalar_angle_r": 0.012,
    "mtp_angle_r": 0.012,
}
HIGHLIGHTS = [name for group in MUSCLE_GROUPS.values() for name in group]
FOOT_BODIES = {"calcn_r", "toes_r"}
# Where each label points, as a fraction of the path from origin to insertion:
# the muscle belly rather than a tendon.
BELLY = {
    "vaslat_r": 0.45,
    "bflh_r": 0.5,
    "tibant_r": 0.3,
    "gasmed_r": 0.25,
    "vasmed_r": 0.62,
    "recfem_r": 0.4,
    "semiten_r": 0.45,
    "gaslat_r": 0.3,
    "soleus_r": 0.45,
    "perlong_r": 0.35,
    "perbrev_r": 0.5,
}
# Muscle colour ramp, endpoints in sRGB. The figure draws its colour bar from
# the same two values. The low end stays a clear salmon so a silent muscle
# still separates from the cool grey bone.
EXCITATION_LOW = (0.98, 0.80, 0.68)
EXCITATION_HIGH = (0.62, 0.06, 0.04)
GRF_METRES_PER_BW = 0.32
STANCE_THRESHOLD_BW = 0.05
RESOLUTION = (900, 1100)
ORTHO_SCALE = 1.25


def _grf_profile(grf, *, cyclic: bool):
    """Phase and finite GRF samples; a stride is closed with its 0 % value."""
    import numpy as np

    phase = np.linspace(0, 100, 100)
    finite = np.isfinite(grf)
    phase_grf, values = phase[finite], grf[finite]
    # A stride's mean GRF is undefined at its very end (references end early,
    # rollouts earlier still). 100 % is the next heel strike, so it takes the
    # 0 % value; a fixed time window has no such closure.
    if cyclic and phase_grf[-1] < 100.0:
        phase_grf, values = np.r_[phase_grf, 100.0], np.r_[values, grf[0]]
    return phase_grf, values, phase[finite][-1]


def _stance(grf, *, cyclic: bool) -> list:
    """Contact per 1 % of the window, None where GRF was never measured."""
    import numpy as np

    phase_grf, values, last = _grf_profile(grf, cyclic=cyclic)
    grid = np.linspace(0, 100, 101)
    contact = np.interp(grid, phase_grf, values) > STANCE_THRESHOLD_BW
    return [bool(c) if g <= last + 1e-9 else None for c, g in zip(contact, grid, strict=True)]


def _overlay(grf, muscle, muscle_names, *, label, colour_label, cyclic) -> dict:
    """GRF, muscle colour and stance of one averaged profile, at each pose phase."""
    import numpy as np

    phase = np.linspace(0, 100, 100)
    phase_grf, grf_values, _ = _grf_profile(grf, cyclic=cyclic)
    colour = {name: muscle[muscle_names.index(name)] for name in HIGHLIGHTS}
    return {
        "label": label,
        "colour_label": colour_label,
        "grf_bw": {str(p): float(np.interp(p, phase_grf, grf_values)) for p in PHASES},
        "muscle_colour": {str(p): {n: float(np.interp(p, phase, c)) for n, c in colour.items()} for p in PHASES},
        "stance": _stance(grf, cyclic=cyclic),
    }


def load_analysis(analysis_cache: Path) -> dict:
    # Written by plot_gait120_comparison.py; a local, trusted file.
    return pickle.loads(analysis_cache.read_bytes())


def cycle_stance(data: dict, reference_dir: Path) -> list:
    """Mean right-stride stance of the cohort, from its force-plate references."""
    import numpy as np

    from mm_evalkit.datasets.gait120_kinetics import load_gait120_kinetics_trial

    strides = []
    for subject in data["subjects"]:
        path = reference_dir / f"S{subject:03d}" / f"S{subject:03d}_Trial05_Step01_Step02.npz"
        trial = load_gait120_kinetics_trial(path, window="right_stride")
        strides.append(trial.grf_cycles[0, trial.grf_names.index("right")])
    return _stance(np.nanmean(strides, axis=0), cyclic=True)


def overlays(data: dict) -> dict:
    """The Gait120 overlay drawn on the poses: mean vertical GRF and mean MVC-normalized EMG."""
    import numpy as np

    right = data["grf_names"].index("right")
    human_grf = np.nanmean(data["human_grf"][:, right], axis=0)
    human_emg = np.nanmean(data["human_muscle"], axis=0)
    return {
        "gait120": _overlay(
            human_grf,
            human_emg,
            data["muscle_names"],
            label=f"Gait120 mean (n = {len(data['subjects'])})",
            colour_label="MVC-norm. EMG",
            cyclic=True,
        )
    }


def export_sequence(rollout: Path, output: Path, episode: int, analysis_cache: Path, reference_dir: Path) -> Path:
    import mujoco
    import numpy as np
    from musclemimic_models import get_xml_path

    from mm_evalkit.datasets.gait120_kinetics import load_gait120_kinetics_trial
    from mm_evalkit.workflows.gait.constants import MOTION_SETS
    from mm_evalkit.workflows.gait.kinetics_data import _rollout_reference, match_rollout_right_stride

    analysis = load_analysis(analysis_cache)
    if not analysis.get("shared_simulated_stride") or analysis.get("kinetics_window") != "right_stride":
        raise SystemExit(f"{analysis_cache} is not an analysis cache of the current plot_gait120_comparison.py")
    phases = PHASES

    exported_model = rollout.with_suffix(".mjb")
    if exported_model.is_file():
        try:
            model = mujoco.MjModel.from_binary_path(str(exported_model))
        except ValueError as exc:
            raise ValueError("Render shared-stride poses with the MuJoCo version used for the rollout.") from exc
    else:
        model = mujoco.MjModel.from_xml_path(str(get_xml_path("myofullbody")))
    data = mujoco.MjData(model)
    with np.load(rollout, allow_pickle=True) as archive:
        prefix = f"episode_{episode}"
        qpos = archive[f"{prefix}_joint_positions"]
        names = archive["joint_names"].tolist()
        trajectory_id = int(archive[f"{prefix}_traj_id"])
        motion = str(archive["motion_names"][trajectory_id])
        subject = re.search(r"/(S\d{3})/", motion)
        subject = subject.group(1) if subject else motion
        # The simulated right stride matched to the human force-plate stride, as in the analysis.
        motion_list = MOTION_SETS[str(archive["motion_group"])]
        _, reference = _rollout_reference(trajectory_id, motion_list, reference_dir)
        steps = archive[f"{prefix}_reference_steps"]
        kinetics_steps = archive[f"{prefix}_kinetics_reference_steps"]
        human_window = load_gait120_kinetics_trial(reference, window="right_stride").gait_windows[0]
        window = match_rollout_right_stride(
            archive[f"{prefix}_touch_observations"], steps, human_window, int(archive[f"{prefix}_traj_length"])
        )
        if window is None:
            raise ValueError("The selected episode has no simulated stride matching the human force-plate stride.")
        start, end = window
        targets = np.rint(start + (end - 1 - start) * np.asarray(phases) / 100).astype(int)
        available = np.intersect1d(steps, kinetics_steps)
        if not np.isin(np.arange(start, end), available).all():
            raise ValueError("The selected episode lacks simultaneous state and kinetics samples for the stride.")
        covered = np.isin(targets, available)
        phases = np.asarray(phases)[covered].tolist()
        if len(phases) < 2 or phases[0] != 0:
            raise ValueError("The selected episode lacks pose samples from heel strike.")
        cycle_frames = np.searchsorted(steps, targets[covered])
        kinetics_frames = cycle_frames

        # Resolve the exported joint ordering against the complete installed model.
        addresses = []
        offset = 0
        for name in names:
            joint = model.joint(name)
            width = 7 if model.jnt_type[joint.id] == mujoco.mjtJoint.mjJNT_FREE else 1
            addresses.append((int(joint.qposadr[0]), offset, width))
            offset += width
        if offset != qpos.shape[1]:
            raise ValueError("Unsupported rollout joint layout.")

        bones = []
        for i in range(model.ngeom):
            name = model.geom(i).name
            body = model.body(model.geom_bodyid[i]).name
            if (
                model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
                and (name.startswith("r_") or name.endswith("_r"))
                and body in {"pelvis", "femur_r", "tibia_r", "talus_r", "calcn_r", "toes_r", "patella_r"}
                and model.geom_group[i] == 0
            ):
                mesh = int(model.geom_dataid[i])
                va, vn = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                fa, fn = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
                bones.append(
                    {
                        "id": i,
                        "name": name,
                        "foot": body in FOOT_BODIES,
                        "vertices": model.mesh_vert[va : va + vn].tolist(),
                        "faces": model.mesh_face[fa : fa + fn].tolist(),
                    }
                )
        frames = {}
        for frame in sorted(set(cycle_frames.tolist()) | set(kinetics_frames.tolist())):
            data.qpos[:] = model.qpos0
            for address, source, width in addresses:
                data.qpos[address : address + width] = qpos[frame, source : source + width]
            # Keep root height and orientation; remove forward/lateral drift.
            data.qpos[:2] = 0
            mujoco.mj_forward(model, data)
            geometry = []
            foot = []
            for bone in bones:
                index = bone["id"]
                vertices = np.asarray(bone["vertices"]) @ data.geom_xmat[index].reshape(3, 3).T
                vertices += data.geom_xpos[index]
                geometry.append({"name": bone["name"], "vertices": vertices.tolist(), "faces": bone["faces"]})
                if bone["foot"]:
                    foot.append(vertices)
            foot = np.concatenate(foot)
            # The export has no centre of pressure; the foot vertices within
            # 1.5 cm of the lowest one stand in for the contact patch.
            patch = foot[foot[:, 2] < foot[:, 2].min() + 0.015]
            paths = {}
            for depth, name in enumerate(HIGHLIGHTS):
                tendon = model.tendon(f"{name}_tendon").id
                a, n = int(data.ten_wrapadr[tendon]), int(data.ten_wrapnum[tendon])
                points = data.wrap_xpos.reshape(-1, 3)[a : a + n].copy()
                # Bring medial paths to the lateral display plane so all four
                # are visible. Their sagittal (y,z) coordinates are unchanged.
                # A small per-muscle depth step keeps overlapping paths from z-fighting.
                points[:, 0] = -0.21 - 0.004 * depth
                paths[name] = points.tolist()
            joints = {}
            for name in JOINTS:
                point = data.xanchor[model.joint(name).id].copy()
                point[0] = -0.23
                joints[name] = point.tolist()
            origin = patch.mean(axis=0)
            origin[0] = -0.25
            frames[str(frame)] = {
                "bones": geometry,
                "paths": paths,
                "joints": joints,
                "grf_origin": origin.tolist(),
            }
    payload = {
        "rollout": str(rollout.resolve()),
        "episode": episode,
        "subject": subject,
        "cycle_frames": cycle_frames.tolist(),
        "cycle_window": [start, end],
        "kinetics_frames": kinetics_frames.tolist(),
        "kinetics_window": "right_stride",
        "shared_simulated_stride": True,
        "phases": phases,
        "frames": frames,
        "overlays": overlays(analysis),
        "muscle_groups": MUSCLE_GROUPS,
        "cycle_stance": cycle_stance(analysis, reference_dir),
        "muscle_colour_ramp": [EXCITATION_LOW, EXCITATION_HIGH],
        "analysis_cache": str(analysis_cache.resolve()),
        "grf_metres_per_bw": GRF_METRES_PER_BW,
        "resolution": list(RESOLUTION),
        "ortho_scale": ORTHO_SCALE,
        "note": "Actual policy poses, root translation removed. Highlighted muscle paths are projected "
        "onto the lateral plane for visibility; path thickness is illustrative. Overlays are averaged "
        "profiles (see overlays): vertical GRF arrows from the lowest foot vertices, muscle colour, and "
        "stance where mean vertical GRF > 0.05 BW.",
    }
    path = output / "sequence_geometry.json"
    path.write_text(json.dumps(payload))
    return path


def render_sequence(path: Path) -> None:
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector

    payload = json.loads(path.read_text())
    output = path.parent
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = payload["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGBA"
    scene.world.color = (0.8, 0.8, 0.8)
    scene.view_settings.view_transform = "Standard"

    def linear(rgb):
        return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)

    def material(name, rgb, roughness=0.65):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*linear(rgb), 1)
        shader.inputs["Roughness"].default_value = roughness
        return mat

    bone_mat = material("Grey bone", (0.85, 0.85, 0.84))
    joint_mat = material("Joint landmarks", (0.11, 0.11, 0.10))
    grf_mat = material("Ground reaction force", (0.11, 0.11, 0.10), roughness=0.4)
    low, high = payload["muscle_colour_ramp"]
    ramp = [
        material(f"Excitation {i}", [a + (b - a) * i / 20 for a, b in zip(low, high, strict=True)]) for i in range(21)
    ]
    for name, location, energy, size in [
        ("Key", (-3, -4, 4), 380, 4),
        ("Fill", (-2, 4, 3), 230, 3),
    ]:
        light = bpy.data.lights.new(name, "AREA")
        light.energy, light.size = energy, size
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = location
        obj.rotation_euler = (Vector((0, 0, 0.5)) - obj.location).to_track_quat("-Z", "Y").to_euler()
    # Freestyle outlines: dark on muscles, so overlapping paths in the shared
    # display plane read as separate strands, and faint on bones and landmarks.
    collections = {}
    for name in ("Bones", "Muscles"):
        collections[name] = bpy.data.collections.new(name)
        scene.collection.children.link(collections[name])
    scene.render.use_freestyle = True
    scene.render.line_thickness_mode = "ABSOLUTE"
    view_layer = scene.view_layers[0]
    view_layer.use_freestyle = True
    settings = view_layer.freestyle_settings
    for lineset in settings.linesets:
        lineset.show_render = False
    for name, rgb, alpha, thickness in [
        ("Bones", (0.45, 0.45, 0.44), 0.7, 1.1),
        ("Muscles", (0.18, 0.03, 0.02), 1.0, 2.2),
    ]:
        lineset = settings.linesets.new(name)
        lineset.select_by_collection = True
        lineset.collection = collections[name]
        lineset.select_silhouette, lineset.select_border = True, True
        lineset.select_crease = False
        lineset.linestyle.color = linear(rgb)
        lineset.linestyle.alpha = alpha
        lineset.linestyle.thickness = thickness
    camera_data = bpy.data.cameras.new("True lateral · orthographic")
    camera = bpy.data.objects.new("True lateral · orthographic", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.location = (-4, 0, 0.55)
    camera.rotation_euler = (Vector((0, 0, 0.55)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = payload["ortho_scale"]
    generated = []

    def link(obj, mat, collection="Bones"):
        collections[collection].objects.link(obj)
        obj.data.materials.append(mat)
        generated.append(obj)

    def tube(name, points, radius, mat):
        curve = bpy.data.curves.new(name, "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = radius
        curve.bevel_resolution = 3
        spline = curve.splines.new("POLY")
        coords = []
        for a, b in itertools.pairwise(points):
            for i in range(10):
                coords.append([x + (y - x) * i / 10 for x, y in zip(a, b, strict=True)])
        coords.append(points[-1])
        spline.points.add(len(coords) - 1)
        for i, (point, xyz) in enumerate(zip(spline.points, coords, strict=True)):
            point.co = (*xyz, 1)
            point.radius = 0.22 + 0.78 * math.sin(math.pi * i / (len(coords) - 1)) ** 0.7
        link(bpy.data.objects.new(name, curve), mat, "Muscles")

    def arrow(origin, force_bw):
        vector = Vector(force_bw) * payload["grf_metres_per_bw"]
        if vector.length < 0.02:
            return
        head = min(0.05, 0.45 * vector.length)
        direction = vector.normalized()
        rotation = direction.to_track_quat("Z", "Y").to_euler()
        shaft = vector.length - head
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.008, depth=shaft, vertices=24, location=Vector(origin) + direction * shaft / 2, rotation=rotation
        )
        bpy.context.object.data.materials.append(grf_mat)
        generated.append(bpy.context.object)
        bpy.ops.mesh.primitive_cone_add(
            radius1=0.022,
            radius2=0,
            depth=head,
            vertices=24,
            location=Vector(origin) + direction * (shaft + head / 2),
            rotation=rotation,
        )
        bpy.context.object.data.materials.append(grf_mat)
        generated.append(bpy.context.object)

    def along_path(points, fraction):
        """Point at ``fraction`` of a path's length from its origin."""
        lengths = [(Vector(b) - Vector(a)).length for a, b in itertools.pairwise(points)]
        remaining = fraction * sum(lengths)
        for a, b, length in zip(points[:-1], points[1:], lengths, strict=True):
            if remaining <= length:
                return Vector(a).lerp(Vector(b), remaining / length if length else 0.0)
            remaining -= length
        return Vector(points[-1])

    def project(xyz):
        point = world_to_camera_view(scene, camera, Vector(xyz))
        return [point.x, point.y]

    projections = {}
    overlay = payload["overlays"]["gait120"]
    strips = [("joints", "joints", None, None), ("kinetics_gait120", "kinetics", overlay, None)]
    strips += [
        (f"muscles-{group}_gait120", "muscles", overlay, names) for group, names in payload["muscle_groups"].items()
    ]
    for strip, category, overlay, shown in strips:
        projections[strip] = []
        frames = payload["kinetics_frames"] if category == "kinetics" else payload["cycle_frames"]
        for phase, frame in zip(payload["phases"], frames, strict=True):
            for obj in generated:
                bpy.data.objects.remove(obj, do_unlink=True)
            generated.clear()
            data = payload["frames"][str(frame)]
            for bone in data["bones"]:
                mesh = bpy.data.meshes.new(bone["name"])
                mesh.from_pydata(bone["vertices"], [], bone["faces"])
                mesh.update()
                for poly in mesh.polygons:
                    poly.use_smooth = True
                link(bpy.data.objects.new(bone["name"], mesh), bone_mat)
            if category == "muscles":
                for name, points in data["paths"].items():
                    if shown is not None and name not in shown:
                        continue
                    level = overlay["muscle_colour"][str(phase)][name]
                    tube(name, points, 0.010, ramp[round(20 * min(max(level, 0.0), 1.0))])
            else:
                for name, point in data["joints"].items():
                    bpy.ops.mesh.primitive_uv_sphere_add(
                        segments=20, ring_count=12, radius=JOINT_RADIUS[name], location=point
                    )
                    obj = bpy.context.object
                    obj.name = name
                    obj.data.materials.append(joint_mat)
                    generated.append(obj)
            if category == "kinetics":
                arrow(data["grf_origin"], (0.0, 0.0, overlay["grf_bw"][str(phase)]))
            bpy.context.view_layer.update()
            projected = {"hip": project(data["joints"]["hip_flexion_r"])}
            for name, point in data["joints"].items():
                projected[name] = project(point)
            for name, points in data["paths"].items():
                projected[name] = project(along_path(points, BELLY[name]))
            projections[strip].append(projected)
            scene.render.filepath = str(output / f"{strip}_{phase:03d}.png")
            bpy.ops.render.render(write_still=True)
    manifest = {k: v for k, v in payload.items() if k != "frames"}
    manifest["projections"] = projections
    (output / "sequence.json").write_text(json.dumps(manifest, indent=2) + "\n")
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "gait120_sequence.blend"))


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blender", default="blender", help="Blender executable (tested with 4.5).")
    parser.add_argument("--rollout", type=Path, help="Rollout archive whose episode supplies the poses.")
    parser.add_argument("--episode", type=int, default=1)
    parser.add_argument(
        "--analysis_cache",
        type=Path,
        help="gait120_comparison_cache.pkl holding the Gait120 averages for the overlays.",
    )
    parser.add_argument(
        "--kinetics_reference_dir",
        type=Path,
        help="Gait120 kinetics references: the episode's force-plate stride and the cohort's stance.",
    )
    parser.add_argument("--output_dir", type=Path, help="Directory for the pose PNGs and sequence.json.")
    parser.add_argument("--blender-scene", type=Path, help=argparse.SUPPRESS)  # internal: the Blender pass
    args = parser.parse_args(argv)
    if args.blender_scene:
        render_sequence(args.blender_scene)
        return
    if None in (args.rollout, args.analysis_cache, args.kinetics_reference_dir, args.output_dir):
        parser.error("--rollout, --analysis_cache, --kinetics_reference_dir and --output_dir are required")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = export_sequence(
        args.rollout,
        output,
        args.episode,
        args.analysis_cache,
        args.kinetics_reference_dir.resolve(),
    )
    subprocess.run(
        [
            args.blender,
            "--background",
            "--threads",
            "8",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--blender-scene",
            str(path),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
