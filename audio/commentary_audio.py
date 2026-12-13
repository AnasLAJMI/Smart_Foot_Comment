import json
import subprocess

import imageio_ffmpeg
from gtts import gTTS

VIDEO_PATH = "test.mp4"
SHOT_TIME = 7.96


def add_voice(video, audio, output, start):
    delay = int(start * 1000)
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-i", video, "-i", audio,
        "-filter_complex",
        f"[0:v]tpad=stop_mode=clone:stop_duration=10[v];"
        f"[1:a]adelay={delay}:all=1[a]",
        "-map", "[v]", "-map", "[a]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-shortest", output,
    ], check=True)


with open("commentary.json", encoding="utf-8") as file:
    commentary = json.load(file)

for lang in ("ar", "fr"):
    audio = f"commentary_{lang}.mp3"
    gTTS(commentary[lang], lang=lang).save(audio)
    add_voice(VIDEO_PATH, audio, f"commentary_{lang}.mp4", SHOT_TIME)
    print("Created:", f"commentary_{lang}.mp4")
