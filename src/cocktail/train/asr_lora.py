"""Fine-tune PhoWhisper with LoRA on speaker turns cut from ViMix *mixtures*.

Why mixtures: in the pipeline, ASR receives one speaker's turn cut from the recording,
which still contains noise, reverb and the other speaker talking over the edges. VIVOS
sentences alone are clean read speech (and very likely already seen by PhoWhisper), so we
train on exactly what the pipeline feeds the model: the mixture audio between a turn's
start and end, with that speaker's words as the target.

Only LoRA adapters on the attention projections are trained (well under 1% of the
weights), which fits a single 16 GB T4. At the end the adapters are merged into the base
model and saved as a normal Hugging Face checkpoint, so `cocktail run --asr-model <dir>`
uses it without any extra code.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from cocktail import SAMPLE_RATE as SR
from cocktail.eval.evaluate import _edits, normalize


# ----------------------------------------------------------------------------- data
def collect_turns(data_dir: str | Path, split: str, min_dur=1.0, max_dur=28.0, pad=0.1) -> list[dict]:
    data = Path(data_dir)
    metas = [json.loads(x) for x in (data / "meta" / f"{split}.jsonl").read_text().splitlines() if x.strip()]
    items = []
    for m in metas:
        segs = json.loads((data / "seglst" / f"{m['uri']}.json").read_text(encoding="utf-8"))
        for s in segs:
            text = normalize(s.get("words", ""))
            start, end = max(0.0, s["start_time"] - pad), min(m["duration"], s["end_time"] + pad)
            if text and min_dur <= end - start <= max_dur:
                items.append({"wav": str(data / "wav" / f"{m['uri']}.wav"), "start": start, "end": end, "text": text})
    return items


class TurnDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x, sr = sf.read(it["wav"], start=int(it["start"] * SR), stop=int(it["end"] * SR), dtype="float32", always_2d=True)
        return x.mean(axis=1), it["text"]


class Collator:
    def __init__(self, processor):
        self.fe = processor.feature_extractor
        self.tok = processor.tokenizer
        self.start_id = getattr(self.tok, "decoder_start_token_id", None) or self.tok.convert_tokens_to_ids("<|startoftranscript|>")

    def __call__(self, batch):
        audio, texts = zip(*batch)
        feats = self.fe(list(audio), sampling_rate=SR, return_tensors="pt").input_features
        enc = self.tok(list(texts), padding=True, return_tensors="pt")
        labels = enc.input_ids.masked_fill(enc.attention_mask.eq(0), -100)
        if (labels[:, 0] == self.start_id).all():  # the model prepends it itself
            labels = labels[:, 1:]
        return feats, labels


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def wer_on(model, processor, items, device, batch_size=8, language="vi") -> float:
    model.eval()
    coll = Collator(processor)
    errors = words = 0
    for i in range(0, len(items), batch_size):
        chunk = items[i : i + batch_size]
        feats, _ = coll([TurnDataset(chunk)[j] for j in range(len(chunk))])
        dtype = next(model.parameters()).dtype
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            kwargs = {"max_new_tokens": min(200, model.config.max_target_positions - 8)}
            if language:
                kwargs.update(language=language, task="transcribe")
            out = model.generate(input_features=feats.to(device, dtype=dtype), **kwargs)
        hyps = processor.tokenizer.batch_decode(out, skip_special_tokens=True)
        for it, h in zip(chunk, hyps):
            ref, hyp = it["text"].split(), normalize(h).split()
            errors += _edits(ref, hyp)
            words += len(ref)
    return 100.0 * errors / max(words, 1)


# ----------------------------------------------------------------------------- train
def train_asr_lora(
    data: str,
    out_dir: str = "runs/asr_lora",
    base: str = "vinai/PhoWhisper-large",
    max_train: int = 8000,
    max_dev: int = 300,
    epochs: int = 1,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 5e-4,
    lora_r: int = 32,
    num_workers: int = 2,
    device: str | None = None,
    language: str | None = "vi",
    seed: int = 0,
    _model=None,
    _processor=None,
) -> str:
    from peft import LoraConfig, get_peft_model

    random.seed(seed)
    torch.manual_seed(seed)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_items = collect_turns(data, "train")
    dev_items = collect_turns(data, "dev")
    random.shuffle(train_items)
    random.shuffle(dev_items)
    train_items, dev_items = train_items[:max_train], dev_items[:max_dev]
    hours = sum(i["end"] - i["start"] for i in train_items) / 3600
    print(f"train turns: {len(train_items)} ({hours:.1f} h of mixture audio), dev turns: {len(dev_items)}")

    if _model is None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(base)
        model = WhisperForConditionalGeneration.from_pretrained(base, torch_dtype=torch.float32)
    else:  # tests
        model, processor = _model, _processor
    if language and hasattr(processor.tokenizer, "set_prefix_tokens"):
        processor.tokenizer.set_prefix_tokens(language="vietnamese" if language == "vi" else language, task="transcribe")
    model.config.use_cache = False
    model.to(device)

    report = {"base": base, "train_turns": len(train_items), "train_hours": round(hours, 2)}
    t0 = time.time()
    report["dev_wer_before"] = round(wer_on(model, processor, dev_items, device, language=language), 2)
    print(f"dev WER before: {report['dev_wer_before']:.2f}%  ({time.time() - t0:.0f} s)")

    model = get_peft_model(
        model,
        LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                   target_modules=["q_proj", "k_proj", "v_proj", "out_proj"], bias="none"),
    )
    model.print_trainable_parameters()
    try:  # gradient checkpointing needs grads to flow into the frozen input layer
        model.base_model.model.model.encoder.conv1.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
        model.base_model.model.gradient_checkpointing_enable()
    except AttributeError:
        pass

    loader = torch.utils.data.DataLoader(TurnDataset(train_items), batch_size=batch_size, shuffle=True,
                                         num_workers=num_workers, collate_fn=Collator(processor), drop_last=True)
    steps = max(1, math.ceil(len(loader) * epochs / grad_accum))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    step, t0, log = 0, time.time(), []
    for ep in range(epochs):
        for i, (feats, labels) in enumerate(loader):
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(input_features=feats.to(device), labels=labels.to(device)).loss / grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 10 == 0 or step == steps:
                    l = loss.item() * grad_accum
                    log.append({"step": step, "loss": round(l, 4)})
                    print(f"step {step}/{steps}  loss {l:.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f} s", flush=True)

    model.save_pretrained(str(out / "lora"))
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    report["dev_wer_after"] = round(wer_on(merged, processor, dev_items, device, language=language), 2)
    print(f"dev WER after: {report['dev_wer_after']:.2f}%")

    final = out / "merged"
    merged.to(torch.float16).save_pretrained(str(final), safe_serialization=True)
    processor.save_pretrained(str(final))
    report["log"] = log
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"merged model saved to {final}")
    return str(final)
