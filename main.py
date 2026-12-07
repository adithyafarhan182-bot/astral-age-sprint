#!/usr/bin/env python3
"""Hand in the keyframe sheet for ASTRAL AGE.

make.fun's judge sees one image: keyframes.jpg, the sheet of 8 stills
sampled from video.mp4. This entrypoint copies that sheet to
$MAKEFUN_OUTPUT_DIR/entry.png (default /output/entry.png) and prints
the path. Standard library only.
"""

import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sheet = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(sheet):
        raise SystemExit(f"keyframes.jpg not found beside main.py: {sheet}")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(sheet, out)
    print(out)


if __name__ == "__main__":
    main()
