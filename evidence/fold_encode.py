"""Stream the four-condition comparison through the same 30 Hz verified encoder."""

from pathlib import Path
import argparse
import json

from evidence.simweaver4090 import write_video


class Frames:
    shape = (681, 1000, 1600, 3)

    def __init__(self, folder):
        self.files = sorted(folder.glob("*.jpg"))
        if self.files != [folder / f"{i:04d}.jpg" for i in range(len(self))]:
            raise ValueError("missing or reordered frames")

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        import cv2

        for path in self.files:
            bgr = cv2.imread(str(path))
            if bgr is None or bgr.shape != self.shape[1:]:
                raise ValueError("bad comparison frame " + path.name)
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frames = Frames(args.folder)
    checksum = write_video(args.out, frames)
    print(
        json.dumps(
            dict(
                sha256=checksum,
                frames=len(frames),
                width=frames.shape[2],
                height=frames.shape[1],
                verified_pts=30,
            )
        )
    )
