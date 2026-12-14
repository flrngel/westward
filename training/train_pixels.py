# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.24", "Pillow>=10"]
# ///
"""Train a small CPU actor-critic from camera pixels across independent simulator workers."""
import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from westward import Experiment, load_workers


ACTIONS = [
    {"steer": steer, "throttle": throttle, "brake": brake}
    for steer, throttle, brake in [(0, 0.25, 0), (0, 0.45, 0), (-0.15, 0.22, 0),
                                   (0.15, 0.22, 0), (0, 0, 0.65)]
]
FEATURES = 12 * 8 * 3 + 1


def encode(cameras):
    with Image.open(io.BytesIO(cameras["front-main"])) as image:
        pixels = image.convert("RGB").resize((12, 8), Image.Resampling.BOX)
    # A unit-scale vector keeps the gradient scale independent of the source camera resolution.
    features = np.asarray(pixels, dtype=np.float32).ravel() / 127.5 - 1
    features /= np.sqrt(features.size)
    return np.append(features, np.float32(1))


def train(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new checkpoint path: {args.output}")
    workers = load_workers(args.manifest)
    if args.workers is not None:
        if not 1 <= args.workers <= len(workers):
            raise ValueError("Requested worker count exceeds available workers or is less than one")
        workers = workers[:args.workers]
    if args.updates < 1 or args.ticks not in range(1, 601) or args.horizon not in range(1, 216001):
        raise ValueError("Choose positive updates, 1–600 ticks per action and 1–216000 ticks per episode")
    if args.seed not in range(2**32):
        raise ValueError("Seed must fit in an unsigned 32-bit integer")
    generator = np.random.default_rng(args.seed)
    actor = generator.normal(0, 0.01, (FEATURES, len(ACTIONS)))
    critic = generator.normal(0, 0.01, FEATURES)
    if args.init:
        with np.load(args.init, allow_pickle=False) as checkpoint:
            if checkpoint["actor"].shape != actor.shape or checkpoint["critic"].shape != critic.shape:
                raise ValueError("Checkpoint input or action dimensions do not match this policy")
            actor[:] = checkpoint["actor"]
            critic[:] = checkpoint["critic"]
    original = actor.copy()
    envs = [Experiment(worker) for worker in workers]
    seeds = [(args.seed + i) % 2**32 for i in range(len(envs))]

    def reset(i):
        row = envs[i].reset(seed=seeds[i], origin=args.origin, destination=args.destination,
                            width=160, maxTicks=args.horizon, quality="atlas")
        seeds[i] = (seeds[i] + len(envs)) % 2**32
        return encode(row.observation)

    def step(item):
        i, action_index = item
        row = envs[i].step(ACTIONS[action_index], ticks=args.ticks)
        return row, encode(row.observation)

    episodes = 0
    total = 0.0
    count = len(envs)
    with ThreadPoolExecutor(max_workers=count) as pool:
        state = np.stack(list(pool.map(reset, range(count))))
        for update in range(args.updates):
            logits = state @ actor
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            chosen = [generator.choice(len(ACTIONS), p=p) for p in prob]
            batch = list(pool.map(step, enumerate(chosen)))
            rewards = np.array([row.reward for row, _ in batch])
            total += rewards.sum()
            next_state = np.stack([x for _, x in batch])
            # A time limit truncates sampling. Bootstrap its final observation before resetting.
            bootstrap = np.array([0 if row.terminated else 0.99 ** (row.info["ticks"] / 6)
                                  for row, _ in batch])
            advantage = rewards + bootstrap * (next_state @ critic) - state @ critic
            # Clip the update to keep this deliberately small baseline numerically stable.
            advantage = np.clip(advantage, -10, 10)
            score = -prob
            score[np.arange(count), chosen] += 1
            actor += 0.03 * (state.T @ (advantage[:, None] * score)) / count
            critic += 0.08 * (state.T @ advantage) / count
            ended = [i for i, (row, _) in enumerate(batch) if row.terminated or row.truncated]
            episodes += len(ended)
            state = next_state
            if ended and update + 1 < args.updates:
                for index, fresh in zip(ended, pool.map(reset, ended)):
                    state[index] = fresh
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez_compressed(out, actor=actor, critic=critic)
    change = np.linalg.norm(actor - original)
    print(f"{args.updates} updates | {count} workers | {count * args.updates} transitions | "
          f"{episodes} completed episodes | reward sum {total:.3f} | actor L2 change {change:.6g}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New .npz checkpoint path")
    parser.add_argument("--init", type=Path, help="Initialize the policy and critic from a previous checkpoint")
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--workers", type=int, help="Use the first N workers in the manifest (default all)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--ticks", type=int, default=6, help="Physics ticks between decisions")
    parser.add_argument("--horizon", type=int, default=600, help="Episode time limit in physics ticks")
    parser.add_argument("--origin", default="burnside")
    parser.add_argument("--destination", default="nike")
    train(parser.parse_args())
