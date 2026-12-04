"""Le2i ships raw BGR24 AVIs with a broken MP3 audio track, which crashes OpenCV's decoder.
Convert them once to H.264 MP4 (no audio, same frame rate and frame count) next to the originals:

    .venv\\Scripts\\python.exe scripts\\convert_le2i.py
<raw>/Le2i/**/Videos/video (N).avi  ->  <raw>/Le2i/**/Videos_mp4/video (N).mp4
The Le2i adapter uses the MP4 when it exists.
"""
from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor

import imageio_ffmpeg

from actv2.utils.common import load_config, resolve


def main() -> None:
    cfg = load_config(resolve("configs/data.yaml"))
    root = resolve(cfg["paths"]["raw"]) / "Le2i"
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    todo = []
    for avi in sorted(root.rglob("*.avi")):
        if avi.parent.name != "Videos":
            continue
        mp4 = avi.parent.parent / "Videos_mp4" / (avi.stem + ".mp4")
        if not mp4.exists():
            todo.append((avi, mp4))

    def one(job):
        avi, mp4 = job
        mp4.parent.mkdir(parents=True, exist_ok=True)
        tmp = mp4.with_suffix(".tmp.mp4")
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(avi), "-an", "-c:v", "libx264", "-crf", "16",
                            "-preset", "fast", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", str(tmp)],
                           capture_output=True, text=True)
        if r.returncode:
            return f"FAILED {avi}: {r.stderr[-300:]}"
        tmp.replace(mp4)
        return None

    with ThreadPoolExecutor(6) as ex:
        errors = [e for e in ex.map(one, todo) if e]
    print(f"converted {len(todo) - len(errors)} / {len(todo)} videos")
    for e in errors:
        print(e)


if __name__ == "__main__":
    main()
