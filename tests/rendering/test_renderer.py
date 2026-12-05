"""A failed render must leave existing output alone and close what it opened."""

import numpy as np
import pytest

from mm_evalkit.rendering.models import CameraConfig, RenderClip, SignalComparison

pytest.importorskip("imageio_ffmpeg", reason="encoding needs imageio-ffmpeg")

from mm_evalkit.rendering.encoder import FFmpegEncoder
from mm_evalkit.rendering.renderer import VideoRenderer


def _clip() -> RenderClip:
    signal = np.linspace(0.0, 1.0, 10)
    return RenderClip(
        qpos=np.zeros((10, 2)),
        activations=np.zeros((10, 3)),
        sample_hz=100.0,
        x=np.linspace(0.0, 100.0, 10),
        x_label="gait cycle (%)",
        comparisons=(SignalComparison("channel", signal, signal[::-1], "#4c9aff"),),
        model_name="test",
        camera=CameraConfig(("body",), 1.0, 90.0, 0.0),
        title="title",
        subtitle="subtitle",
    )


class _Part:
    """Scene or panel stand-in that records close() and can fail on a given frame or on close()."""

    def __init__(self, fail_on_frame: int | None = None, fail_on_close: bool = False) -> None:
        self.fail_on_frame = fail_on_frame
        self.fail_on_close = fail_on_close
        self.frames = 0
        self.closed = False

    def render(self, *args) -> np.ndarray:
        self.frames += 1
        if self.frames == self.fail_on_frame:
            raise RuntimeError("scene failed")
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def close(self) -> None:
        self.closed = True
        if self.fail_on_close:
            raise RuntimeError("close failed")


def _layout(clip, motion, signals, *, sample_position) -> np.ndarray:
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _renderer(scene, panel_factory) -> VideoRenderer:
    return VideoRenderer(fps=100, scene_factory=lambda clip: scene, panel_factory=panel_factory, layout=_layout)


def test_a_render_that_fails_midway_keeps_the_existing_video(tmp_path):
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"previous video")
    scene, panel = _Part(fail_on_frame=4), _Part()

    with pytest.raises(RuntimeError, match="scene failed"):
        _renderer(scene, lambda clip: panel).render(_clip(), output)

    assert output.read_bytes() == b"previous video"
    assert [path.name for path in tmp_path.iterdir()] == ["clip.mp4"]
    assert scene.closed and panel.closed


def test_a_failing_panel_factory_still_closes_the_scene(tmp_path):
    scene = _Part()

    def broken_panel(clip):
        raise RuntimeError("panel failed")

    with pytest.raises(RuntimeError, match="panel failed"):
        _renderer(scene, broken_panel).render(_clip(), tmp_path / "clip.mp4")

    assert scene.closed
    assert list(tmp_path.iterdir()) == []


def test_a_successful_render_replaces_the_video(tmp_path):
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"previous video")
    scene, panel = _Part(), _Part()

    _renderer(scene, lambda clip: panel).render(_clip(), output)

    assert output.read_bytes()[4:8] == b"ftyp"
    assert [path.name for path in tmp_path.iterdir()] == ["clip.mp4"]
    assert scene.closed and panel.closed


def test_a_failing_close_does_not_skip_the_other_closes(tmp_path):
    scene, panel = _Part(fail_on_close=True), _Part(fail_on_close=True)

    with pytest.raises(RuntimeError, match="close failed"):
        _renderer(scene, lambda clip: panel).render(_clip(), tmp_path / "clip.mp4")

    assert scene.closed and panel.closed


def test_a_finished_video_that_cannot_replace_the_output_is_kept(tmp_path):
    output = tmp_path / "clip.mp4"
    output.mkdir()  # os.replace cannot overwrite a directory on any platform

    with pytest.raises(OSError) as error:
        _renderer(_Part(), lambda clip: _Part()).render(_clip(), output)

    assert (tmp_path / "clip.partial.mp4").read_bytes()[4:8] == b"ftyp"
    assert "clip.partial.mp4" in " ".join(error.value.__notes__)


def test_a_failed_encode_leaves_the_existing_file_alone(tmp_path):
    output = tmp_path / "clip.unknown"  # FFmpeg cannot choose a container for this suffix
    output.write_bytes(b"previous video")
    encoder = FFmpegEncoder(output, width=16, height=16, fps=10)

    with pytest.raises(RuntimeError, match="FFmpeg exited"):
        encoder.close()

    assert output.read_bytes() == b"previous video"
    assert [path.name for path in tmp_path.iterdir()] == ["clip.unknown"]
