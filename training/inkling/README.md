# Inkling 2 Mini driving dataset

Train the maneuver decision in the existing camera-and-instrument driver. Halo performs multimodal supervised fine-tuning on one Modal H200. The Mac runs the quantized base and the exported adapter. The path generator, steering controller and camera perception stack are shared between drivers.

## First build

The 18,496-decision recording yielded 1,130 training examples, 263 validation examples and 256 sealed test examples. Of 31 paired interventions, five met the physics margin. Seventeen other examples met the independent clear-road check. All 22 agreed with D1. This version teaches D1 behavior. It contains one training example of a right lane change and zero labeled reverse maneuvers. A stronger recovery policy needs additional drives. The actual training input passed the official Halo row processor and Inkling collator on CPU, with 198 image patches and only the answer letter and message delimiters supervised.

## Build the private bundle

Install the simulator's Node dependencies with `npm ci`. Supply the original JSONL, its matching `.inputs.zip` and `.result.json` from the unbranched simulator 0.13.139 Burnside Bridge to Nike recording (moderate traffic, seed 8421, route 2).

```sh
uv run training/inkling/build.py /path/to/d1-nike-complete-0.13.139.jsonl \
  ~/.cache/self-drive/datasets/inkling-driving-v1
```

Each example has the eight-camera contact sheet and camera-based road reconstruction, the current vehicle instruments, onboard turn guidance, and the offered maneuvers with target speeds and predicted endpoints. The assistant labels one maneuver with a single letter. The shared prompt assigns letters by a hash of the pre-action pixels and maneuver name, so a fixed letter does not identify a maneuver. Both the original JPEG and the decoded RGB composite must match the recording's SHA-256 hashes.

The builder keeps multi-choice decisions where the D1 answer matches the executed maneuver. Within each 100 m block, it caps common maneuvers and spaces observations of the same action and label source at least two simulation seconds apart. Exact duplicate images are removed globally. Two contiguous stretches each are reserved for validation and for test, with a 65 m exclusion on both sides of each boundary. These splits measure transfer to other sections of the same recorded drive. Other traffic seeds and recovery from the learner's own errors require closed-loop evaluation.

Two offline checks supplement the demonstrations.

- For clear, straight road, the recorder's two independent scene snapshots establish whether the offered forward path fits the pavement and clears recorded road users and nearby stop lines. This check can abstain.
- For selected two-choice decisions in the first six simulated minutes, the headless traffic simulation replays the original prefix, changes one 200 ms control, then runs the same remaining controls to the three-second mark. The original branch must reproduce endpoint speed and odometer within 0.002 m/s and 0.002 m. The label requires road motion, zero observed contacts and red crossings, a minimum 1.5 m of actor clearance, and at least 0.55 m of additional route progress over each safe alternative. A faster departure does not replace a safe demonstration near a mapped control. This evaluates a short intervention, with road and traffic physics; tree rendering and the graphics city's tree collider are omitted from the headless replay.

The `halo/` directory contains embedded image bytes and only the train and validation splits. `sealed/test.parquet` stays local for final scoring. `manifest.json` records counts, action frequencies, filters, revisions and file hashes. Frame identifiers, simulator measurements, D1 answers, and comparison outcomes are in separate audit files. The Modal launcher uploads only `halo/`.

## Run Halo

The setup below uses Halo 1.3.0 and the Mini release pinned in `sft.yaml`. A smoke run saves a rank-16 attention adapter after one optimizer step. The launcher checks the local dataset hashes first. Full training runs one epoch with validation and writes a separate checkpoint. Each invocation starts a billable GPU job; use the credited Modal workspace.

```sh
uvx modal run training/inkling/modal_train.py --bundle ~/.cache/self-drive/datasets/inkling-driving-v1
uvx modal run training/inkling/modal_train.py --bundle ~/.cache/self-drive/datasets/inkling-driving-v1 --full
```

With Halo's Python environment and the pinned tokenizer and image processor available locally, check the train batch without loading the model weights.

```sh
python training/inkling/check_batch.py ~/.cache/self-drive/datasets/inkling-driving-v1/halo /path/to/processor
```

## Decide whether to ship the adapter

Compare base Mini and tuned Mini on the same held-out decisions, including accuracy by maneuver and performance against the most common action. Then compare them with D1 on the same closed-loop traffic seeds and control cadence. Record completion, injury and contact counts, red-light crossings, route progress, time stopped with an open path, and local decision latency. A sample with one lane change provides little evidence about lane-change reliability.

If Mini enters states missing from the expert drive, record its actual onboard observations, branch feasible actions on training seeds, and add independently justified corrections to the next training set. Reserve fresh traffic seeds for final evaluation. This follows dataset aggregation in imitation learning. [Ross, Gordon and Bagnell (2011)](https://proceedings.mlr.press/v15/ross11a.html)

Export from a copy of the trained adapter for the local GGUF runtime. At the tested llama.cpp converter revision, the Inkling relative-position module needs the export alias `self_attn.r_proj.linear` for `self_attn.relative_position_bias.linear`. Compare candidate scores on matched frames across the GPU checkpoint and local quantized model before judging the local driving result. [Inkling converter](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/conversion/inkling2.py)
