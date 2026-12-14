"""Cloud-only ACOUSTIC feature preparation from local JSONL or HF-style Parquet shards.

Stores the waveform, log-mel, pitch/voicing and energy of each recording. It
does not tokenize text: phoneme tokens and durations are a separate, versioned
annotation layer (``tiny_voca_uz.annotate``), so a front-end or aligner change
never forces this expensive step to run again.

No network access: use the HF CLI separately to obtain a pinned dataset snapshot.

Uzbek additions:
* ``--resample-from 48000`` accepts recordings at that rate and converts them
  to the model rate with soxr (very high quality, linear phase).
* ``--splits splits.json`` ({id: split}) selects this split's rows from a
  dataset that has only one split; rows of other splits are skipped.
* ``--f0-ranges f0.json`` ({speaker: [min_hz, max_hz]}) narrows the pitch
  tracker per speaker. The global 50-600 Hz range lets pyin jump an octave,
  and octave errors become buzz in a source-filter voice.
* pyin's analysis window grows with the lowest expected pitch (at least four
  periods, see ``pitch_frame_length``). With a 1024-sample window a 90 Hz
  male voice lost a third of its voiced vowel frames; 2048 recovers them
  without adding octave jumps.
* ``--workers N`` runs the DSP in N processes; the journal stays in order.
"""

import argparse
import concurrent.futures
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .config import Config
from .journal import append, atomic_json, file_hash, json_safe, recover

MIN_FRAMES = 32


def records(source):
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        yield {"_input_error":str(error)}
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16):
            yield from batch.to_pylist()
    else:
        raise ValueError("input must be .jsonl or .parquet")


def resample(wave, rate, target):
    if rate == target:
        return wave
    import soxr
    return soxr.resample(wave, rate, target, quality="VHQ").astype(np.float32)


def pitch_frame_length(f0_min, config):
    """Smallest power of two >= n_fft that holds four periods of ``f0_min``."""
    need = max(config.n_fft, 4 * config.sample_rate / f0_min)
    return 1 << math.ceil(math.log2(need))


def extract(wave, config, f0_range=None):
    import librosa
    c = config
    f0_min, f0_max = f0_range or (c.f0_min, c.f0_max)
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave)/c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames*c.hop-len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum)**2, 1e-5)).T
    f0, voiced, _ = librosa.pyin(wave, fmin=f0_min, fmax=f0_max, sr=c.sample_rate,
                                frame_length=pitch_frame_length(f0_min, c), hop_length=c.hop, center=True, pad_mode="constant")
    f0, voiced = f0[:frames], voiced[:frames]
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1)/200.0), 0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--speaker-column", default="speaker_id")
    parser.add_argument("--resample-from", type=int, help="Also accept audio at this rate and resample it (e.g. 48000)")
    parser.add_argument("--splits", type=Path, help="JSON {id: split}; rows assigned to other splits are skipped")
    parser.add_argument("--f0-ranges", type=Path, help="JSON {speaker: [min_hz, max_hz]} for the pitch tracker")
    parser.add_argument("--workers", type=int, default=1, help="Processes for the DSP (pyin dominates the time)")
    parser.add_argument("--limit", type=int, help="Stop after this many accepted rows (smoke tests)")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--resume", action="store_true", help="Skip durably accepted/rejected records from these same inputs")
    args = parser.parse_args()
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    args.output.mkdir(parents=True, exist_ok=True)
    # Lock is held through completion or an exception. Different splits may run separately.
    with (args.output/(args.split+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(args, c)


def prepare_split(args, c):
    manifest = args.output / (args.split+".jsonl")
    rejects = args.output / (args.split+".rejected.jsonl")
    metadata_path = args.output/(args.split+".preparation.json")
    identity = {"acoustic":c.acoustic_fingerprint,
                "sources":[{"path":str(p.resolve()), "sha256":file_hash(p)} for p in args.inputs],
                "text_column":args.text_column, "speaker_column":args.speaker_column, "speakers":list(c.speakers),
                "resample_from":args.resample_from, "splits":file_hash(args.splits) if args.splits else None,
                "f0_ranges":json.loads(args.f0_ranges.read_text()) if args.f0_ranges else None, "limit":args.limit,
                # Admission limits affect which rows finish as rejects, not tensor contents.
                "admission":{"max_frames":c.max_frames, "min_frames":MIN_FRAMES}}
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("preparation exists; use --resume or a new directory")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("resume inputs, feature schema or admission limits changed")
    elif manifest.exists() or rejects.exists():
        raise ValueError("manifest has no compatible preparation metadata; use a new directory")
    feature_schema = args.output/"features.json"
    if feature_schema.exists() and json.loads(feature_schema.read_text())["fingerprint"] != c.acoustic_fingerprint:
        raise ValueError("feature schema differs from other splits in this directory")
    atomic_json(feature_schema, {"fingerprint":c.acoustic_fingerprint, "fields":c.acoustic_config})
    atomic_json(metadata_path, {"identity":identity, "complete":False})
    feature_dir = args.output / args.split
    feature_dir.mkdir(exist_ok=True)
    entries, rejected = recover(manifest), recover(rejects)
    done = {r["record_key"] for r in entries+rejected}
    seen = {r["id"] for r in entries}
    for entry in entries:
        if not (args.output/entry["path"]).is_file():
            raise ValueError(f"committed feature file is missing: {entry['path']}")
    accepted_count, rejected_count = len(entries), len(rejected)
    assignment = json.loads(args.splits.read_text()) if args.splits else None
    f0_ranges = {k: tuple(v) for k, v in json.loads(args.f0_ranges.read_text()).items()} if args.f0_ranges else {}
    rates = {c.sample_rate} | ({args.resample_from} if args.resample_from else set())
    pool = concurrent.futures.ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    pending = []      # rows read and checked, waiting for DSP: (record_key, identifier, source, entry, wave, rate, f0 range)

    def flush():
        nonlocal accepted_count, rejected_count
        jobs = [(wave, rate, c, f0) for *_, wave, rate, f0 in pending]
        results = pool.map(_dsp, jobs) if pool else map(_dsp, jobs)
        for (record_key, identifier, source, entry, *_), result in zip(pending, results):
            try:
                if isinstance(result, str):
                    raise ValueError(result)
                result.update(speaker=c.speakers.index(entry["speaker"]))
                name = Path(entry["path"]).name
                temporary = feature_dir/(name+".tmp")
                with temporary.open("wb") as stream:
                    torch.save(result, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, feature_dir/name)
            except ValueError as error:
                append(rejected_stream, {"record_key":record_key, "id":str(identifier), "source":str(source), "reason":f"{type(error).__name__}: {error}"})
                rejected_count += 1
            else:
                # Journal write failures must abort, not masquerade as bad source rows.
                append(accepted_stream, entry)
                accepted_count += 1
        pending.clear()

    with manifest.open("a", encoding="utf-8") as accepted_stream, rejects.open("a", encoding="utf-8") as rejected_stream:
        try:
            for source_index, source in enumerate(args.inputs):
                for index, row in enumerate(records(source)):
                    if args.limit and accepted_count + len(pending) >= args.limit:
                        break
                    record_key = f"{source_index}:{index}"
                    if record_key in done:
                        continue
                    if assignment is not None and isinstance(row, dict) and assignment.get(str(row.get("id"))) != args.split:
                        continue
                    identifier = None
                    try:
                        if not isinstance(row, dict):
                            raise ValueError("row must be an object")
                        if "_input_error" in row:
                            raise ValueError(row["_input_error"])
                        identifier = row.get("id")
                        if not isinstance(identifier, str) or not identifier:
                            raise ValueError("row must have a stable nonempty string id")
                        if identifier in seen:
                            raise ValueError("duplicate id")
                        if assignment is None and row.get("split", args.split) != args.split:
                            raise ValueError("row split differs from --split")
                        text, speaker = row[args.text_column], row[args.speaker_column]
                        if not isinstance(text, str) or not text.strip():
                            raise ValueError("text must be a nonempty string")
                        if speaker not in c.speakers:
                            raise ValueError(f"unknown speaker {speaker!r}; expected {c.speakers}")
                        provenance = json_safe({k:row[k] for k in ("text_id", "origin", "source_id", "source_license", "source_url", "teacher_model",
                                                                    "reference_audio", "client_id", "original_sentence_id", "gender") if k in row})
                        audio = row["audio"]
                        if isinstance(audio, dict):
                            audio = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else source.parent / audio["path"]
                        else:
                            audio = source.parent / audio
                        wave, sr = sf.read(audio, dtype="float32")
                        if wave.ndim == 2:
                            if wave.shape[1] != 1:
                                raise ValueError("expected mono audio")
                            wave = wave[:, 0]
                        if sr not in rates:
                            raise ValueError(f"expected {sorted(rates)} Hz; got {sr}. Resample explicitly or pass --resample-from")
                        frames = math.ceil(round(len(wave) * c.sample_rate / sr)/c.hop)
                        if not MIN_FRAMES <= frames <= c.max_frames:
                            raise ValueError("audio duration outside admission limits")
                        name = hashlib.sha256(identifier.encode()).hexdigest()+".pt"
                        entry = {"record_key":record_key, "id":identifier, "path":f"{args.split}/{name}", "acoustic":c.acoustic_fingerprint,
                                 "text_hash":hashlib.sha256(text.strip().encode()).hexdigest(), "text":text,
                                 "speaker":speaker, "source_file":str(source), "frames":frames, "provenance":provenance}
                        json.dumps(entry, ensure_ascii=False, allow_nan=False)  # Validate before expensive DSP.
                    except Exception as error:
                        append(rejected_stream, {"record_key":record_key, "id":str(identifier), "source":str(source), "reason":f"{type(error).__name__}: {error}"})
                        rejected_count += 1
                        continue
                    seen.add(identifier)
                    pending.append((record_key, identifier, source, entry, wave, sr, f0_ranges.get(speaker)))
                    if len(pending) >= 8 * max(1, args.workers):
                        flush()
                else:
                    continue
                break
            flush()
        finally:
            if pool:
                pool.shutdown()
    atomic_json(metadata_path, {"identity":identity, "complete":True, "accepted":accepted_count, "rejected":rejected_count})
    print(json.dumps({"accepted":accepted_count, "rejected":rejected_count, "manifest":str(manifest)}))
    if not accepted_count:
        raise SystemExit("no usable records; inspect rejected.jsonl")


def _dsp(job):
    """Worker: resample and extract features; a string is a rejection reason."""
    wave, rate, config, f0_range = job
    try:
        frames = math.ceil(round(len(wave) * config.sample_rate / rate) / config.hop)
        wave = resample(wave, rate, config.sample_rate)
        sample = extract(wave[:frames * config.hop], config, f0_range)
        if sample["mel"].shape[0] != frames:
            raise ValueError("feature length differs from the admitted frame count")
        return sample
    except Exception as error:
        return f"{type(error).__name__}: {error}"


if __name__ == "__main__":
    main()
