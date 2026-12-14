"""Check a packaged split with Halo's real local loader, row map and Inkling collator."""

import argparse
import json
from pathlib import Path

from halo.data.collators.vlm import VLMDataCollator
from halo.data.pipeline.vlm_rows import build_vlm_row_processor, vlm_map_features
from halo.data.sources.loading import load_dataset_from_source
from transformers import AutoConfig, AutoProcessor, GenerationConfig


def check_batch(path, processor_path):
    dataset = load_dataset_from_source(str(path.resolve()))
    assert set(dataset) == {"train", "validation"}
    assert set(dataset["train"].column_names) == {
        "messages",
        "images",
        "reasoning_effort",
    }
    p = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
    p.tokenizer.pad_token = "<|endoftext|>"
    collate = VLMDataCollator(
        p,
        p.tokenizer,
        4096,
        train_on_completions_only=True,
        response_prompt_template="<|message_model|>",
        model_config=AutoConfig.from_pretrained(processor_path),
        generation_config=GenerationConfig.from_pretrained(processor_path),
    )
    manifest = json.loads((path.parent / "manifest.json").read_text())
    joint = manifest.get("contract") == "rgb-bus-navigation-joint-v2"
    dimensions = (864, 540 if joint else 360)
    indices = [0, len(dataset["train"]) - 1] if joint else [0]
    checks = [
        check_row(dataset["train"].select([i]), p, collate, dimensions) for i in indices
    ]
    if joint:
        assert len(checks[0]["answer"]) == 2 and len(checks[1]["answer"]) == 1
    return {"splitSizes": {k: len(v) for k, v in dataset.items()}, "checks": checks}


def check_row(raw, p, collate, dimensions):
    example = raw.map(
        build_vlm_row_processor(
            "messages", images_field="images", reasoning_effort_field="reasoning_effort"
        ),
        remove_columns=raw.column_names,
        features=vlm_map_features(),
        keep_in_memory=True,
    )
    batch = collate([example[0]])
    answer = raw[0]["messages"][1]["content"]
    labels = batch["labels"][0]
    supervised = labels[labels != -100].tolist()
    tokens = [
        p.tokenizer.decode([token], skip_special_tokens=False) for token in supervised
    ]
    content = "".join(
        text for text in tokens if not (text.startswith("<|") and text.endswith("|>"))
    )
    assert content == answer, (answer, tokens)
    assert len(supervised) < 8 and int((labels == -100).sum()) > 100
    assert len(batch["pixel_values"]) and raw[0]["images"][0].size == dimensions
    return {
        "imagePixels": list(dimensions),
        "sequenceTokens": len(labels),
        "pixelValuesShape": list(batch["pixel_values"].shape),
        "supervisedTokens": tokens,
        "answer": answer,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("halo_dataset", type=Path)
    parser.add_argument("processor", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_batch(args.halo_dataset, args.processor), indent=2))
