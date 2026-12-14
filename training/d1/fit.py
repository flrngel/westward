"""Post-train the original D1 checkpoint on its native, per-observation choice sets in Halo."""

import argparse
import gc
import importlib
import json
import math
import shutil
from pathlib import Path

import torch
from datasets import Dataset
from PIL import Image
from transformers import AutoModel, TrainerCallback, set_seed

from halo.configs.classification import ClassificationConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.reward.classification import ClassificationTrainer


def load(source):
    model = AutoModel.from_pretrained(source, trust_remote_code=True, dtype=torch.float32).cuda()
    # The inference optimization fuses (and renames) trainable projections.
    model.fuse_projections = lambda: None
    return model


def image(root, row):
    with Image.open(root / row["image"]) as src:
        return src.convert("RGB")


def scores(model, root, row):
    engine = model.engine
    (head,) = engine.named(row["query"]).values()
    seqs = engine._sequences([(row["state"], [head], [image(root, row)])])
    (end,) = seqs[0][5][0]
    logits, _ = engine._slot_logits(seqs, [0], [(0, (0, 0), head, end)], None)
    prompt = importlib.import_module(type(engine).__module__.rsplit(".", 1)[0] + ".prompt")
    groups = prompt.readout_ids(engine.tokenizer, head)
    temperature = engine.calibration.temperature(head) if engine.calibration else 1.0
    return list(head.criteria), torch.stack([logits[0, ids].max() for ids in groups]).float() / temperature


def save(model, source, out):
    out.mkdir(parents=True)
    for p in source.iterdir():
        if p.name == "LICENSE" or (
            p.suffix in {".json", ".py", ".jinja", ".txt"} and not p.name.endswith(".index.json")
        ):
            shutil.copyfile(p, out / p.name)
    model.save_pretrained(out, safe_serialization=True)
    shutil.copyfile(source / "config.json", out / "config.json")


class MidpointCheckpoint(TrainerCallback):
    """Keep a second candidate for physical evaluation within the same full fit."""

    def __init__(self, source, output):
        self.source = source
        self.output = output
        self.step = None

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if (state.is_world_process_zero and state.max_steps > 1
                and state.global_step == (state.max_steps + 1) // 2 and self.step is None):
            save(model, self.source, self.output)
            self.step = state.global_step
        return control


class Trainer(ClassificationTrainer):
    def __init__(self, *args, root, rows, **kwargs):
        super().__init__(*args, **kwargs)
        self.root, self.rows = root, rows
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        row = self.rows[inputs["index"][0]]
        names, logits = scores(model, self.root, row)
        if "targetDistribution" in row:
            target = logits.new_tensor([row["targetDistribution"][k] for k in names])
        else:
            soft = logits.new_tensor([row["teacherDistribution"][k] for k in names])
            anchor = row.get("teacherMix", 0.0 if row["source"] == "binding_constraint" else 0.65)
            target = soft * anchor
            target[names.index(row["label"])] += 1 - anchor
        loss = -(target * logits.log_softmax(0)).sum() * row.get("sampleWeight", 1.0)
        return (loss, {"logits": logits}) if return_outputs else loss


@torch.no_grad()
def probe(model, root, row):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        names, logits = scores(model, root, row)
        (head,) = row["query"]
        answer = model.system_one(row["state"], row["query"], media=[image(root, row)])["answers"][head]
    predicted = names[logits.argmax().item()]
    if predicted != answer["choice"]:
        raise ValueError("Training readout disagrees with D1.system_one")
    return logits.cpu(), predicted


def train(source, root, output, smoke):
    set_seed(8421)
    output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
    model = load(source)
    examples_by_head = {}
    for row in rows:
        (head,) = row["query"]
        examples_by_head.setdefault(head, row)
    examples = list(examples_by_head.values())
    before = [probe(model, root, r)[0] for r in examples]
    name, parameter = next((k, v) for k, v in model.named_parameters() if "layers.23." in k and v.ndim == 2)
    initial = parameter.detach().flatten()[:8192].clone()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cfg = ClassificationConfig(
        output_dir=str(output / "trainer"),
        max_length=4096,
        remove_unused_columns=False,
        learning_rate=2e-5 if smoke else 3e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1 if smoke else 4,
        max_steps=1 if smoke else -1,
        num_train_epochs=1,
        # A one-step warmup would consume the smoke check's only update at LR zero.
        warmup_steps=0 if smoke else math.ceil(math.ceil(len(rows) / 4) * 0.03),
        optim="adamw_torch",
        bf16=True,
        fp16=False,
        gradient_checkpointing=False,
        report_to="none",
        save_strategy="no",
        logging_steps=20,
        disable_tqdm=True,
        seed=8421,
        dataloader_num_workers=0,
    )
    dataset = Dataset.from_list([dict(index=i, text=r["state"]["task"], label=0) for i, r in enumerate(rows)])
    midpoint = MidpointCheckpoint(source, output / "midpoint")
    trainer = Trainer(
        model=model,
        args=cfg,
        processing_class=model.engine.tokenizer,
        train_dataset=dataset,
        data_collator=lambda batch: {"index": [r["index"] for r in batch]},
        is_binary=False,
        parallelism_config=ParallelismConfig(),
        callbacks=[] if smoke else [midpoint],
        root=root,
        rows=rows,
    )
    trained = trainer.train()
    after = [probe(model, root, r)[0] for r in examples]
    change = (parameter.detach().flatten()[:8192] - initial).abs().max().item()
    shift = max((a - b).abs().max().item() for a, b in zip(before, after, strict=True))
    if not change or not shift or not math.isfinite(trained.training_loss):
        raise RuntimeError("Expected a finite loss and an observable model update")
    receipt = dict(
        examples=len(rows),
        learningRate=cfg.learning_rate,
        warmupSteps=cfg.warmup_steps,
        steps=trainer.state.global_step,
        midpointStep=midpoint.step,
        trainableParameters=trainable,
        loss=trained.training_loss,
        updatedParameter=name,
        weightChange=change,
        probeLogitChange=shift,
    )
    save(model, source, output / "checkpoint")
    del trainer, model, parameter, initial
    gc.collect()
    torch.cuda.empty_cache()
    model = load(output / "checkpoint")
    reloaded = [probe(model, root, r)[0] for r in examples]
    error = max((a - b).abs().max().item() for a, b in zip(after, reloaded, strict=True))
    if error > 0.001:
        raise RuntimeError(f"Reload changed the native logits by {error}")
    receipt["reloadMaxError"] = error
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "train", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    train(args.source, args.train, args.output, args.smoke)
