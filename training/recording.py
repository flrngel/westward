"""Stream episode transitions to a new directory without buffering a dataset in RAM."""
import json
from pathlib import Path


class Recording:
    def __init__(self, directory):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=False)
        self.log = (self.path / "transitions.jsonl").open("x", encoding="utf-8")
        self.episode = None
        self.previous = None

    def append(self, row, action=None):
        if self.episode is None:
            if row.frame != 0 or action is not None:
                raise ValueError("Record the reset observation first")
            self.episode = row.episode_id
        elif row.episode_id != self.episode or row.frame <= self.previous or action is None:
            raise ValueError("Each action must lead to a later frame of this episode")
        frame = self.path / str(row.frame)
        frame.mkdir()
        images = {}
        for name, jpeg in row.observation.items():
            target = frame / (name + ".jpg")
            target.write_bytes(jpeg)
            images[name] = str(target.relative_to(self.path))
        record = dict(episodeId=row.episode_id, previousFrame=self.previous, frame=row.frame,
                      time=row.time, action=action, cameras=images, reward=row.reward,
                      terminated=row.terminated, truncated=row.truncated, info=row.info)
        self.log.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.log.flush()
        self.previous = row.frame

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.log.close()
