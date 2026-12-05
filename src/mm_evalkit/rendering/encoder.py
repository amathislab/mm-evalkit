"""Streaming FFmpeg encoder for RGB frames."""

from __future__ import annotations

import contextlib
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np


class FFmpegEncoder:
    """Encode fixed-size RGB arrays without accumulating video in memory.

    Frames go to a partial file next to the output. :meth:`close` moves it to
    the output path only after FFmpeg succeeds and :meth:`abort` deletes it, so
    a failed render never replaces an existing video.
    """

    def __init__(self, output: str | Path, *, width: int, height: int, fps: int) -> None:
        self.output = Path(output)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        # FFmpeg picks the container from the suffix, so the partial file keeps it.
        self._partial = self.output.with_name(f"{self.output.stem}.partial{self.output.suffix}")
        self.width = width
        self.height = height
        self.fps = fps
        self._finished = False
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self._partial),
        ]
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE)
        if self._process.stdin is None:
            raise RuntimeError("Could not open the FFmpeg input pipe.")

    def write(self, frame: np.ndarray) -> None:
        image = np.asarray(frame, dtype=np.uint8)
        if image.shape != (self.height, self.width, 3):
            raise ValueError(f"Encoder expected {(self.height, self.width, 3)}, got {image.shape}.")
        assert self._process.stdin is not None
        self._process.stdin.write(image.tobytes())

    def close(self) -> None:
        """Finish the video and move it to the output path."""
        if self._finished:
            return
        self._finished = True
        try:
            if self._process.stdin is not None and not self._process.stdin.closed:
                self._process.stdin.close()
            return_code = self._process.wait()
        except BaseException:
            self._discard()
            raise
        if return_code:
            self._discard()
            raise RuntimeError(f"FFmpeg exited with status {return_code}.")
        try:
            os.replace(self._partial, self.output)
        except OSError as error:
            # The encode succeeded (the output may be open in a player), so keep the result.
            error.add_note(f"The finished video was kept at {self._partial}.")
            raise

    def abort(self) -> None:
        """Stop FFmpeg and delete the partial file; an existing video is left as it was."""
        if self._finished:
            return
        self._finished = True
        self._discard()

    def _discard(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
        # The pipe is broken once FFmpeg has stopped; flushing it may fail.
        with contextlib.suppress(OSError):
            if self._process.stdin is not None:
                self._process.stdin.close()
        self._process.wait()
        self._partial.unlink(missing_ok=True)
