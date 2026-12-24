"""Command-line entry point:  cocktail <command> [options]   (or  python -m cocktail.cli ...)"""

from __future__ import annotations

import argparse
import json
import sys


def _range(text: str) -> tuple[float, float]:
    """'0.3' -> (0.3, 0.3);  '0.1:0.5' -> (0.1, 0.5)"""
    a, _, b = text.partition(":")
    lo = float(a)
    hi = float(b) if b else lo
    if hi < lo:
        raise argparse.ArgumentTypeError(f"invalid range {text!r}")
    return lo, hi


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(","))


def _counts(text: str) -> dict[str, int]:
    """'train:2000,dev:200,test:200'"""
    out = {}
    for part in text.split(","):
        k, _, v = part.partition(":")
        if k not in {"train", "dev", "test"}:
            raise argparse.ArgumentTypeError(f"unknown split {k!r}")
        out[k] = int(v)
    return out


def _ratios(text: str) -> tuple[float, float, float]:
    r = tuple(float(x) for x in text.split(","))
    if len(r) != 3 or abs(sum(r) - 1) > 1e-6:
        raise argparse.ArgumentTypeError("need three ratios summing to 1, e.g. 0.8,0.1,0.1")
    return r


def cmd_prepare(a):
    from cocktail.data.manifest import build_manifest

    stats = build_manifest(a.format, a.source, a.out, a.min_duration, a.max_duration, a.workers)
    print(json.dumps(stats, indent=2))


def cmd_simulate(a):
    from cocktail.data.simulate import SimConfig, simulate

    cfg = SimConfig(
        duration=a.duration,
        speakers=a.speakers,
        overlap_prob=a.overlap_prob,
        overlap=a.overlap,
        pause=a.pause,
        max_concurrent=a.max_concurrent,
        level_db=a.level_db,
        rir_prob=a.rir_prob,
        rt60=a.rt60,
        noise_prob=a.noise_prob,
        snr=a.snr,
        babble_prob=a.babble_prob,
        save_sources=a.save_sources,
    )
    report = simulate(a.manifest, a.out, a.counts, cfg, a.speaker_split, a.noise_dir, a.workers, a.seed)
    print(json.dumps(report, indent=2))


def cmd_export(a):
    from cocktail.data.export_pyannote import export_pyannote

    yml = export_pyannote(a.data, a.name, a.subset)
    print(f"Wrote {yml}\nProtocol: {a.name}.SpeakerDiarization.{a.subset}")


def cmd_import_real(a):
    from cocktail.data.export_pyannote import export_pyannote
    from cocktail.data.import_real import import_real

    report = import_real(a.audio_dir, a.out, a.srt_dir, a.prefix)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["files"]:
        export_pyannote(a.out, name="RealTest")
        print(f"Test set ready: {a.out}  (cocktail run --data {a.out} --split test)")


def cmd_demo(a):
    from cocktail.app import main as demo_main

    demo_main(a)


def cmd_serve(a):
    from cocktail.api import main as serve_main

    serve_main(a)


def cmd_summarize(a):
    from pathlib import Path

    from cocktail.summarize import DummyLLM, LocalLLM, summarize, to_markdown

    llm = DummyLLM() if a.llm == "dummy" else LocalLLM(a.llm, device=a.device, load_4bit=not a.no_4bit)
    for f in a.seglst:  # several transcripts share one loaded model
        seglst = json.loads(Path(f).read_text(encoding="utf-8"))
        if a.redact:
            from cocktail.privacy import redact_segments

            seglst, masked = redact_segments(seglst)
            print(f"{f}: masked {masked}")
        s = summarize(seglst, llm)
        out = Path(a.out_dir) / (Path(f).stem + ".summary.json") if a.out_dir else Path(f).with_suffix(".summary.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        out.with_suffix(".md").write_text(to_markdown(s), encoding="utf-8")
        print(f"===== {f}\n{to_markdown(s)}-> {out} (+ .md)\n")


def cmd_train_asr(a):
    from cocktail.train.asr_lora import train_asr_lora

    train_asr_lora(a.data, a.out, a.base, a.max_train, a.max_dev, a.epochs, a.batch_size, a.grad_accum,
                   a.lr, a.lora_r, a.num_workers, a.device, a.language or None)


def cmd_train_seg(a):
    from cocktail.train.segmentation import train_segmentation

    train_segmentation(
        database=a.database,
        protocol=a.protocol,
        init=a.init,
        out_dir=a.out,
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        num_workers=a.num_workers,
        freeze_sincnet=a.freeze_sincnet,
        augment=not a.no_augment,
        precision=a.precision,
        patience=a.patience,
        resume=a.resume,
        limit_train_batches=a.limit_train_batches,
        limit_val_batches=a.limit_val_batches,
        wandb_project=a.wandb,
        hf_token=a.hf_token,
        seed=a.seed,
    )


def cmd_run(a):
    from pathlib import Path

    from cocktail.pipeline.asr import build_asr
    from cocktail.pipeline.diarize import OracleDiarizer, PyannoteDiarizer
    from cocktail.pipeline.run import run
    from cocktail.pipeline.separate import build_separator

    if a.audio:
        inputs = [(p, Path(p).stem, a.num_speakers) for p in a.audio]
    elif a.data:
        metas = [json.loads(x) for x in (Path(a.data) / "meta" / f"{a.split}.jsonl").read_text().splitlines() if x.strip()]
        metas = metas[: a.limit] if a.limit else metas
        inputs = [
            (str(Path(a.data) / "wav" / f"{m['uri']}.wav"), m["uri"],
             m["num_speakers"] if a.oracle_num_speakers else a.num_speakers)
            for m in metas
        ]
    else:
        raise SystemExit("give --audio files or --data <vimix dir> --split test")

    if a.diarizer == "oracle":
        if not a.data:
            raise SystemExit("--diarizer oracle needs --data")
        diarizer = OracleDiarizer(a.data)
    else:
        diarizer = PyannoteDiarizer(a.pipeline, a.segmentation, a.device, a.hf_token)

    separator = None if a.separation == "none" else build_separator(a.separator, a.sep_model, a.device)
    asr_device = a.asr_device
    if asr_device is None and a.device is None:
        try:
            import torch

            if torch.cuda.device_count() > 1:  # e.g. Kaggle T4 x2: keep ASR off the diarization GPU
                asr_device = "cuda:1"
        except ImportError:
            pass
    asr = build_asr(a.asr, a.asr_model, asr_device or a.device, a.batch_size, a.language)
    nonspeech = None
    if a.guard in ("text", "full"):
        from cocktail.pipeline.guard import GuardedASR

        asr = GuardedASR(asr)
    if a.guard == "full":
        from cocktail.pipeline.guard import NonSpeechFilter

        nonspeech = NonSpeechFilter(device=asr_device or a.device)
    settings = {k: v for k, v in vars(a).items() if k not in {"func", "hf_token", "audio"}}
    summary = run(inputs, a.out, diarizer, separator, asr, a.separation, settings, context=a.context,
                  save_sep=a.save_sep, min_turn=a.min_turn, nonspeech=nonspeech)
    print(json.dumps({k: summary[k] for k in ("files", "audio_hours", "rtf")}, indent=2))
    if a.guard != "none":
        g = {"asr_guard": getattr(asr, "stats", None), "nonspeech": getattr(nonspeech, "stats", None)}
        (Path(a.out) / "guard.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
        print(json.dumps(g))
    print(f"Outputs in {a.out}/ (txt/, srt/, rttm/, seglst/)")


def cmd_eval(a):
    from cocktail.eval.evaluate import evaluate, to_markdown

    edges = [float(x) for x in a.buckets.split(",")]
    report = evaluate(a.data, a.split, a.hyp, a.collar, edges)
    print(to_markdown(report))


def cmd_compare(a):
    from cocktail.eval.evaluate import compare

    print(compare(a.evals))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cocktail", description="Cocktail-party speech-to-text toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("prepare-manifest", help="index a single-speaker corpus into a JSONL manifest")
    s.add_argument("--format", choices=["vivos", "folder", "tsv"], required=True)
    s.add_argument("--source", required=True, help="corpus root (or .tsv file)")
    s.add_argument("--out", required=True, help="output manifest .jsonl")
    s.add_argument("--min-duration", type=float, default=1.0)
    s.add_argument("--max-duration", type=float, default=20.0)
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("simulate", help="generate ViMix multi-speaker conversations")
    s.add_argument("--manifest", required=True, nargs="+", help="one or more manifests (merged)")
    s.add_argument("--out", required=True)
    s.add_argument("--counts", type=_counts, default="train:2000,dev:200,test:200")
    s.add_argument("--speaker-split", type=_ratios, default="0.8,0.1,0.1", help="train,dev,test speaker ratios")
    s.add_argument("--duration", type=_range, default="30:90", help="conversation length range (s)")
    s.add_argument("--speakers", type=_ints, default="2,3", help="allowed speaker counts")
    s.add_argument("--overlap-prob", type=_range, default="0.1:0.5", help="P(turn overlaps), sampled per conversation")
    s.add_argument("--overlap", type=_range, default="0.3:3.0", help="overlap length range (s)")
    s.add_argument("--pause", type=_range, default="0.1:1.5", help="pause between turns (s)")
    s.add_argument("--max-concurrent", type=int, default=2)
    s.add_argument("--level-db", type=float, default=-25.0, help="mean speech level in dBFS (+/-5 dB per speaker)")
    s.add_argument("--rir-prob", type=float, default=0.7)
    s.add_argument("--rt60", type=_range, default="0.2:0.7")
    s.add_argument("--noise-dir", nargs="*", default=[], help="folders of noise wav/flac (e.g. MUSAN noise)")
    s.add_argument("--noise-prob", type=float, default=1.0)
    s.add_argument("--snr", type=_range, default="5:25")
    s.add_argument("--babble-prob", type=float, default=0.0, help="add unlabeled background talkers")
    s.add_argument("--save-sources", action="store_true", help="also save per-speaker tracks (for SI-SDR)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=1234)
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("export-pyannote", help="write pyannote database.yml for a ViMix folder")
    s.add_argument("--data", required=True)
    s.add_argument("--name", default="ViMix")
    s.add_argument("--subset", default="default")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("import-real", help="real recordings + corrected .srt -> ViMix-style test set")
    s.add_argument("--audio-dir", required=True, help="folder with recordings (wav/m4a/mp3...)")
    s.add_argument("--srt-dir", default=None, help="folder with corrected <same-name>.srt (default: audio-dir)")
    s.add_argument("--out", required=True)
    s.add_argument("--prefix", default="real")
    s.set_defaults(func=cmd_import_real)

    s = sub.add_parser("train-asr", help="LoRA fine-tune PhoWhisper on speaker turns cut from ViMix mixtures")
    s.add_argument("--data", required=True, help="ViMix folder (uses train + dev splits)")
    s.add_argument("--out", default="runs/asr_lora")
    s.add_argument("--base", default="vinai/PhoWhisper-large")
    s.add_argument("--max-train", type=int, default=8000, help="number of training turns (sampled)")
    s.add_argument("--max-dev", type=int, default=300)
    s.add_argument("--epochs", type=int, default=1)
    s.add_argument("--batch-size", type=int, default=4)
    s.add_argument("--grad-accum", type=int, default=4)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--lora-r", type=int, default=32)
    s.add_argument("--num-workers", type=int, default=2)
    s.add_argument("--device", default=None)
    s.add_argument("--language", default="vi")
    s.set_defaults(func=cmd_train_asr)

    s = sub.add_parser("train-seg", help="fine-tune pyannote segmentation (VAD/OSD)")
    s.add_argument("--database", required=True, help="path to database.yml")
    s.add_argument("--protocol", default="ViMix.SpeakerDiarization.default")
    s.add_argument("--init", default="pyannote/segmentation-3.0", help="HF model id, .ckpt path, or 'scratch'")
    s.add_argument("--out", default="runs/seg")
    s.add_argument("--epochs", type=int, default=20)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--num-workers", type=int, default=None)
    s.add_argument("--freeze-sincnet", action="store_true")
    s.add_argument("--no-augment", action="store_true")
    s.add_argument("--precision", default=None, help="e.g. 16-mixed, 32-true (auto by default)")
    s.add_argument("--patience", type=int, default=5)
    s.add_argument("--resume", default=None, help="checkpoint to resume from (e.g. runs/seg/checkpoints/last.ckpt)")
    s.add_argument("--limit-train-batches", type=float, default=1.0)
    s.add_argument("--limit-val-batches", type=float, default=1.0)
    s.add_argument("--wandb", default=None, help="W&B project name (optional)")
    s.add_argument("--hf-token", default=None, help="or set HF_TOKEN")
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_train_seg)

    s = sub.add_parser("run", help="diarize + separate overlaps + transcribe")
    src = s.add_argument_group("input")
    src.add_argument("--audio", nargs="*", default=[], help="audio files (any format ffmpeg/soundfile reads)")
    src.add_argument("--data", default=None, help="ViMix folder (instead of --audio)")
    src.add_argument("--split", default="test")
    src.add_argument("--limit", type=int, default=None, help="only the first N files of the split")
    s.add_argument("--out", default="runs/run")
    s.add_argument("--diarizer", choices=["pyannote", "oracle"], default="pyannote")
    s.add_argument("--pipeline", default="pyannote/speaker-diarization-community-1")
    s.add_argument("--segmentation", default=None, help="fine-tuned segmentation .ckpt from train-seg")
    s.add_argument("--num-speakers", type=int, default=None, help="if known in advance")
    s.add_argument("--oracle-num-speakers", action="store_true", help="ViMix: use the true speaker count")
    s.add_argument("--separation", choices=["none", "overlap", "all"], default="overlap")
    s.add_argument("--separator", choices=["sepformer", "identity"], default="sepformer")
    s.add_argument("--sep-model", default=None, help="default speechbrain/sepformer-whamr16k")
    s.add_argument("--context", type=float, default=1.0, help="seconds of context around each separated region")
    s.add_argument("--save-sep", action="store_true", help="save separated windows (for SI-SDR in eval)")
    s.add_argument("--asr", choices=["transformers", "faster-whisper", "dummy"], default="transformers")
    s.add_argument("--asr-model", default=None, help="default vinai/PhoWhisper-large / large-v3")
    s.add_argument("--language", default="vi")
    s.add_argument("--batch-size", type=int, default=4, help="ASR batch size")
    s.add_argument("--min-turn", type=float, default=0.3, help="turns shorter than this (s) are not transcribed")
    s.add_argument("--guard", choices=["none", "text", "full"], default="none",
                   help="text: repetition guard on ASR output; full: + drop laughter/music turns (AudioSet tagger)")
    s.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (auto)")
    s.add_argument("--asr-device", default=None, help="device for ASR only (auto: cuda:1 when 2 GPUs)")
    s.add_argument("--hf-token", default=None, help="or set HF_TOKEN")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("demo", help="Gradio web demo (upload / record -> transcript + timeline)")
    s.add_argument("--segmentation", default=None, help="fine-tuned segmentation .ckpt (enables compare mode)")
    s.add_argument("--asr-model", default=None, help="ASR model or merged LoRA dir (default vinai/PhoWhisper-large)")
    s.add_argument("--asr", choices=["transformers", "faster-whisper"], default="transformers")
    s.add_argument("--pipeline", default="pyannote/speaker-diarization-community-1")
    s.add_argument("--sep-model", default=None, help="default speechbrain/sepformer-whamr16k")
    s.add_argument("--language", default="vi")
    s.add_argument("--batch-size", type=int, default=4, help="ASR batch size")
    s.add_argument("--device", default=None, help="cuda / cuda:0 / cpu (auto)")
    s.add_argument("--asr-device", default=None, help="device for ASR only (auto: cuda:1 when 2 GPUs)")
    s.add_argument("--hf-token", default=None, help="or set HF_TOKEN")
    s.add_argument("--share", action="store_true", help="public gradio.live link (needed on Kaggle)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--no-browser", dest="inbrowser", action="store_false", help="do not open a browser tab")
    s.add_argument("--work-dir", default=None, help="per-request outputs (default: system temp/cocktail_demo)")
    s.add_argument("--fake", action="store_true", help="fake models (toy diarizer, identity separator, dummy ASR): UI test on CPU")
    s.add_argument("--selftest", action="store_true", help="run a few requests without launching the UI, then exit")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("serve", help="REST API (FastAPI): job queue, local processing, PII masking, summaries")
    s.add_argument("--segmentation", default=None, help="fine-tuned segmentation .ckpt (used by default when given)")
    s.add_argument("--asr-model", default=None)
    s.add_argument("--asr", choices=["transformers", "faster-whisper"], default="transformers")
    s.add_argument("--pipeline", default="pyannote/speaker-diarization-community-1")
    s.add_argument("--sep-model", default=None)
    s.add_argument("--language", default="vi")
    s.add_argument("--batch-size", type=int, default=4)
    s.add_argument("--device", default=None)
    s.add_argument("--asr-device", default=None)
    s.add_argument("--hf-token", default=None, help="or set HF_TOKEN")
    s.add_argument("--guard", choices=["none", "text", "full"], default="full")
    s.add_argument("--llm", default=None, help="local LLM for summaries, e.g. Qwen/Qwen2.5-7B-Instruct (or 'dummy')")
    s.add_argument("--llm-device", default=None)
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--work-dir", default=None)
    s.add_argument("--retention-hours", type=float, default=24.0, help="results are purged after this")
    s.add_argument("--max-mb", type=float, default=200.0, help="upload size limit")
    s.add_argument("--fake", action="store_true", help="fake models on CPU (API tests)")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("summarize", help="meeting summary + action items from a seglst transcript (local LLM)")
    s.add_argument("--seglst", required=True, nargs="+", help="runs/<x>/seglst/<uri>.json (one or more)")
    s.add_argument("--llm", default="Qwen/Qwen2.5-7B-Instruct", help="HF model id or 'dummy'")
    s.add_argument("--device", default=None)
    s.add_argument("--no-4bit", action="store_true")
    s.add_argument("--redact", action="store_true", help="mask personal data before the LLM sees the text")
    s.add_argument("--out-dir", default=None, help="default: next to each seglst file")
    s.set_defaults(func=cmd_summarize)

    s = sub.add_parser("eval", help="DER / cpWER / SI-SDRi by overlap level")
    s.add_argument("--data", required=True, help="ViMix folder with references")
    s.add_argument("--split", default="test")
    s.add_argument("--hyp", required=True, help="output folder of `cocktail run`")
    s.add_argument("--collar", type=float, default=0.25)
    s.add_argument("--buckets", default="0,0.05,0.15,0.3,1", help="overlap-ratio bucket edges")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("compare", help="ablation table from several eval.json files")
    s.add_argument("evals", nargs="+")
    s.set_defaults(func=cmd_compare)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "simulate" and len(args.manifest) > 1:
        args.manifest = _merge_manifests(args.manifest, args.out)
    elif args.command == "simulate":
        args.manifest = args.manifest[0]
    for k in ("limit_train_batches", "limit_val_batches"):
        v = getattr(args, k, None)
        if v is not None and v > 1:
            setattr(args, k, int(v))
    args.func(args)


def _merge_manifests(paths, out_dir):
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged = out / "manifest_merged.jsonl"
    with merged.open("w", encoding="utf-8") as fh:
        for p in paths:
            fh.write(Path(p).read_text(encoding="utf-8").rstrip("\n") + "\n")
    return str(merged)


if __name__ == "__main__":
    sys.exit(main())
