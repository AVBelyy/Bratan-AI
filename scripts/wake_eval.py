"""How well the wake word judges did, and each would do, from the wake words the app kept.

Download the clips in Settings → Voice (wake-clips.zip), then:

    python3 scripts/wake_eval.py ~/Downloads/wake-clips.zip [--labels labels.csv] [--wav DIR]

One spoken wake word can wake several speakers; the election keeps one call and skips the others.
The script judges each wake word once, as the app does: it stands if any of its speakers' scores
reaches the threshold. Its label comes from the call that won:

- real: a turn of the call heard words (it was answered, stopped or not delivered);
- false: no turn, or only turns without words;
- stop only: the only words were a stop word. Left out unless --stop-only-is-real.

A declined wake word has no call, so only a label says whether it was real: a CSV of `id,label`
rows (label real, false or skip; id as in the records, or a call id) overrides the outcome. The
decisions the app made are counted as TP, FP, TN and FN. --wav writes each clip as a WAV file:
the left channel is the processed microphone with the start of the command, the right the
unprocessed one.
"""

import argparse
import csv
import json
import lzma
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

# peak takes the higher of the device's probability and the server model's; device and server
# are each of them alone.
JUDGES = ("peak", "device", "server", "speech")
REAL = {"answered", "stopped", "not_delivered"}
THRESHOLDS = [round(value / 20, 2) for value in range(1, 20)]


def load(source: Path) -> list[tuple[dict, callable]]:
    """(record, audio reader) per kept wake word."""
    if source.is_dir():
        files = {path.name: path for path in source.rglob("*") if path.is_file()}

        def reader(name):
            return files[name].read_bytes()
    else:
        archive = zipfile.ZipFile(source)
        files = {Path(name).name: name for name in archive.namelist()}

        def reader(name):
            return archive.read(files[name])
    records = []
    for name in sorted(files):
        if name.endswith(".json"):
            record = json.loads(reader(name))
            audio = (record.get("audio") or {}).get("file")
            records.append((record, lambda audio=audio: lzma.decompress(reader(audio))
                            if audio else None))
    return records


def outcome_label(record: dict, stop_only_is_real: bool) -> str:
    outcome = record.get("outcome")
    if outcome is None:
        return "unknown"
    outcomes = set(outcome.get("outcomes") or [])
    if outcomes & REAL:
        return "real"
    if "stop_command" in outcomes:
        return "real" if stop_only_is_real else "stop only"
    return "false"


def words(records, labels, stop_only_is_real):
    """Each spoken wake word: its label and its records, grouped by the call that won."""
    groups = defaultdict(list)
    for record, _ in records:
        election = record.get("election") or {}
        groups[election.get("winner") or record["call"]].append(record)
    result = []
    for winner, members in groups.items():
        decider = next((record for record in members if record["call"] == winner), members[0])
        label = outcome_label(decider, stop_only_is_real)
        for record in members:
            label = labels.get(record["id"], labels.get(record["call"], label))
        result.append((label, members))
    return result


def score(record: dict, judge: str):
    checks = record.get("checks") or {}
    device = (record.get("device") or {}).get("peak")
    server = (checks.get("peak") or {}).get("server")
    server = server if type(server) in (int, float) else None
    if judge == "device":
        return device
    if judge == "server":
        return server
    if judge == "peak" and (device is not None or server is not None):
        return max(value for value in (device, server) if value is not None)
    return (checks.get(judge) or {}).get("score")


def decision(members) -> str | None:
    """What the app did with a wake word: accepted when one of its calls won, declined when a
    judge declined its calls or none was eligible; None when it was skipped or is unknown."""
    results = [(record.get("election") or {}) for record in members]
    if any(result.get("result") == "won" for result in results):
        return "accepted"
    if any(result.get("result") == "rejected" or result.get("reason") == "no_eligible_candidate"
           for result in results):
        return "declined"
    return None


def report(groups) -> None:
    counted = [(label, members) for label, members in groups if label in ("real", "false")]
    real = sum(label == "real" for label, _ in counted)
    false = len(counted) - real
    skipped = len(groups) - len(counted)
    print(f"{len(groups)} wake words: {real} real, {false} false, {skipped} left out "
          f"(stop only, unknown or skip)\n")
    counts = {(label, decision(members)) for label, members in counted}
    counts = {key: sum((label, decision(members)) == key for label, members in counted)
              for key in counts}
    print(f"Decisions: TP {counts.get(('real', 'accepted'), 0)}, "
          f"FP {counts.get(('false', 'accepted'), 0)}, TN {counts.get(('false', 'declined'), 0)}, "
          f"FN {counts.get(('real', 'declined'), 0)}, not decided "
          f"{sum(value for (_, made), value in counts.items() if made is None)}\n")
    print("judge   threshold  real kept   false rejected  precision  no score")
    for judge in JUDGES:
        scored = []
        missing = 0
        for label, members in counted:
            values = [value for value in (score(record, judge) for record in members)
                      if value is not None]
            if values:
                scored.append((label, max(values)))
            else:
                missing += 1
        if not scored:
            print(f"{judge:<8}no scores")
            continue
        for threshold in THRESHOLDS:
            kept = sum(label == "real" and value >= threshold for label, value in scored)
            rejected = sum(label == "false" and value < threshold for label, value in scored)
            positives = sum(label == "real" for label, _ in scored)
            negatives = len(scored) - positives
            accepted = kept + negatives - rejected
            precision = f"{kept / accepted:.3f}" if accepted else "-"
            print(f"{judge:<8}{threshold:>9.2f}  {kept:>4}/{positives:<5}  {rejected:>5}/"
                  f"{negatives:<8}  {precision:>9}  {missing:>8}")
        print()


def write_wavs(records, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    written = 0
    for record, audio in records:
        if (data := audio()) is not None:
            (directory / f"{record['id']}.wav").write_bytes(data)
            written += 1
    print(f"Wrote {written} WAV files to {directory}")


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("clips", type=Path, help="wake-clips.zip or a directory of records")
    parser.add_argument("--labels", type=Path, help="CSV of id,label (real, false or skip)")
    parser.add_argument("--stop-only-is-real", action="store_true")
    parser.add_argument("--wav", type=Path, help="write each clip as a WAV file here")
    options = parser.parse_args(arguments)
    records = load(options.clips)
    if not records:
        print("No wake word records found.", file=sys.stderr)
        return 1
    labels = {}
    if options.labels:
        with options.labels.open(newline="") as rows:
            labels = {row[0].strip(): row[1].strip().lower() for row in csv.reader(rows)
                      if len(row) >= 2 and not row[0].startswith("#")}
    report(words(records, labels, options.stop_only_is_real))
    if options.wav:
        write_wavs(records, options.wav)
    return 0


if __name__ == "__main__":
    sys.exit(main())
