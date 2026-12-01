"""Fine-tune the pyannote segmentation model (VAD + OSD + local speaker activity).

pyannote/segmentation-3.0 is a small PyanNet (SincNet -> 4x BiLSTM -> linear) trained with
a *powerset* loss: on each 10 s chunk it predicts, frame by frame, one class among
{silence, spk1, spk2, spk3, spk1+2, spk1+3, spk2+3}. That single output gives
    VAD  = any class except silence
    OSD  = any two-speaker class
    local diarization = which of the 3 local speakers are active
so fine-tuning it on ViMix improves all three at once.

Kaggle sessions are time-limited, so checkpoints are written every epoch and
`--resume` continues exactly where the previous session stopped.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint, RichProgressBar
from lightning.pytorch.loggers import CSVLogger


def _load_model(init: str, token: str | None):
    from pyannote.audio import Model
    from pyannote.audio.models.segmentation import PyanNet

    if init == "scratch":  # mainly for smoke tests / ablations
        return PyanNet(sincnet={"stride": 10})
    if Path(init).suffix == ".ckpt":
        return Model.from_pretrained(init)
    model = Model.from_pretrained(init, token=token)
    if model is None:
        raise SystemExit(
            f"Could not load '{init}'. Accept the model's conditions on huggingface.co and pass "
            "--hf-token or set HF_TOKEN."
        )
    return model


def train_segmentation(
    database: str,
    protocol: str = "ViMix.SpeakerDiarization.default",
    init: str = "pyannote/segmentation-3.0",
    out_dir: str = "runs/seg",
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-4,
    num_workers: int | None = None,
    duration: float | None = None,
    max_speakers_per_chunk: int | None = None,
    max_speakers_per_frame: int = 2,
    freeze_sincnet: bool = False,
    augment: bool = True,
    precision: str | None = None,
    patience: int = 5,
    resume: str | None = None,
    limit_train_batches: float | int = 1.0,
    limit_val_batches: float | int = 1.0,
    wandb_project: str | None = None,
    hf_token: str | None = None,
    seed: int = 42,
) -> str:
    from pyannote.audio.tasks import SpeakerDiarization
    from pyannote.database import FileFinder, registry

    seed_everything(seed, workers=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    registry.load_database(database)
    proto = registry.get_protocol(protocol, preprocessors={"audio": FileFinder()})

    token = hf_token or os.environ.get("HF_TOKEN")
    model = _load_model(init, token)

    # keep the task identical to how the pretrained model was built, so every
    # pretrained weight (including the final powerset layer) is reused
    try:
        specs = model.specifications  # pretrained model: task already defined
    except Exception:  # fresh model (scratch): no task yet
        specs = None
    if duration is None:
        duration = specs.duration if specs is not None else 10.0
    if max_speakers_per_chunk is None:
        max_speakers_per_chunk = len(specs.classes) if specs is not None else 3
    if specs is not None and getattr(specs, "powerset_max_classes", None):
        max_speakers_per_frame = specs.powerset_max_classes

    augmentation = None
    if augment:
        from torch_audiomentations import AddColoredNoise, Compose, Gain

        augmentation = Compose(
            [
                Gain(min_gain_in_db=-6.0, max_gain_in_db=6.0, p=0.5, output_type="dict"),
                AddColoredNoise(min_snr_in_db=10.0, max_snr_in_db=30.0, p=0.3, output_type="dict"),
            ],
            output_type="dict",
        )

    task = SpeakerDiarization(
        proto,
        cache=str(out / "task_cache"),
        duration=duration,
        max_speakers_per_chunk=max_speakers_per_chunk,
        max_speakers_per_frame=max_speakers_per_frame,
        batch_size=batch_size,
        num_workers=num_workers if num_workers is not None else min(4, os.cpu_count() or 1),
        pin_memory=torch.cuda.is_available(),
        augmentation=augmentation,
    )
    model.task = task
    model.prepare_data()
    model.setup()

    def configure_optimizers():
        opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)
        return {"optimizer": opt, "lr_scheduler": sched}

    model.configure_optimizers = configure_optimizers

    if freeze_sincnet and hasattr(model, "sincnet"):
        for p in model.sincnet.parameters():
            p.requires_grad = False

    monitor, mode = task.val_monitor
    callbacks = [
        ModelCheckpoint(
            dirpath=out / "checkpoints",
            filename="best-{epoch:02d}",
            monitor=monitor,
            mode=mode,
            save_top_k=1,
            save_last=True,
        ),
        EarlyStopping(monitor=monitor, mode=mode, patience=patience),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    try:
        import rich  # noqa: F401

        callbacks.append(RichProgressBar())
    except ImportError:
        pass

    loggers = [CSVLogger(save_dir=str(out), name="logs")]
    if wandb_project:
        from lightning.pytorch.loggers import WandbLogger

        loggers.append(WandbLogger(project=wandb_project, save_dir=str(out)))

    if precision is None:
        precision = "16-mixed" if torch.cuda.is_available() else "32-true"

    trainer = Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=epochs,
        precision=precision,
        callbacks=callbacks,
        logger=loggers,
        default_root_dir=str(out),
        gradient_clip_val=0.5,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        log_every_n_steps=10,
    )
    # our own checkpoints hold pyannote objects (task specs), so full unpickling is needed
    trainer.fit(model, ckpt_path=resume, weights_only=False if resume else None)

    best = callbacks[0].best_model_path or str(out / "checkpoints" / "last.ckpt")
    print(f"\nBest checkpoint: {best}  ({monitor} = {callbacks[0].best_model_score})")
    return best
