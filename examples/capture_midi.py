#!/usr/bin/env python
"""Capture raw MIDI from a controller to see what it actually sends.

IMPSY's own logs only keep the messages a mapping accepts, so note-offs,
aftertouch and anything unmapped are lost. This records every message with a
timestamp to a CSV file and prints a summary when you stop.

    poetry run python examples/capture_midi.py              # list input ports
    poetry run python examples/capture_midi.py QuNexus      # capture all QuNexus ports
    poetry run python examples/capture_midi.py "KeyStep" --seconds 60

Press Ctrl-C to stop.
"""

import argparse
import csv
import datetime
import time
from collections import Counter, defaultdict
from pathlib import Path

import mido

# Timing chatter that would swamp the capture.
IGNORED_TYPES = {"clock", "active_sensing"}
FIELDS = [
    "time",
    "port",
    "type",
    "channel",
    "note",
    "velocity",
    "control",
    "value",
    "pitch",
    "hex",
]


def capture(port_names, seconds):
    """Collect (time, port, message) tuples until Ctrl-C or the time runs out."""
    events = []
    ignored = Counter()
    start = time.perf_counter()

    def make_callback(port_name):
        def callback(msg):
            now = time.perf_counter() - start
            if msg.type in IGNORED_TYPES:
                ignored[msg.type] += 1
                return
            events.append((now, port_name, msg))
            print(f"{now:9.4f}  {port_name}  {msg}")

        return callback

    ports = [mido.open_input(name, callback=make_callback(name)) for name in port_names]
    print(f"Capturing from {port_names}. Ctrl-C to stop.")
    try:
        while seconds is None or time.perf_counter() - start < seconds:
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        for port in ports:
            port.close()
    return sorted(events, key=lambda e: e[0]), ignored


def write_csv(events, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        writer.writeheader()
        for t, port, msg in events:
            row = {k: v for k, v in msg.dict().items() if k in FIELDS}
            if "channel" in row:
                row["channel"] += 1  # 1-based, as in IMPSY configs
            row.update(time=f"{t:.6f}", port=port, hex=msg.hex())
            writer.writerow(row)


def span(values):
    return f"{min(values)}..{max(values)}"


def summarise(events, ignored):
    if not events:
        print("\nNo messages captured.")
        return
    duration = events[-1][0] - events[0][0]
    print(f"\n{len(events)} messages over {duration:.1f}s")
    if ignored:
        print(f"Ignored: {dict(ignored)}")

    groups = defaultdict(list)
    for _, port, msg in events:
        channel = msg.dict().get("channel")
        groups[(port, msg.type, None if channel is None else channel + 1)].append(msg)

    print("\nBy port / type / channel:")
    for (port, mtype, channel), msgs in sorted(groups.items(), key=lambda g: str(g[0])):
        detail = ""
        if mtype in ("note_on", "note_off"):
            detail = f"notes {span([m.note for m in msgs])}, velocity {span([m.velocity for m in msgs])}"
            zero = sum(1 for m in msgs if mtype == "note_on" and m.velocity == 0)
            if zero:
                detail += f", {zero} with velocity 0"
        elif mtype == "control_change":
            by_cc = defaultdict(list)
            for m in msgs:
                by_cc[m.control].append(m.value)
            detail = ", ".join(
                f"cc{cc} {span(v)} (n={len(v)})" for cc, v in sorted(by_cc.items())
            )
        elif mtype == "polytouch":
            detail = f"notes {span([m.note for m in msgs])}, value {span([m.value for m in msgs])}"
        elif mtype == "aftertouch":
            detail = f"value {span([m.value for m in msgs])}"
        elif mtype == "pitchwheel":
            detail = f"pitch {span([m.pitch for m in msgs])}"
        ch = "-" if channel is None else channel
        print(f"  {port} | {mtype:15} | ch {ch:>2} | n={len(msgs):<6} {detail}")

    # Timing between consecutive messages of any kind.
    dts = sorted(b[0] - a[0] for a, b in zip(events, events[1:]))
    if dts:
        pct = lambda p: dts[min(len(dts) - 1, int(p * len(dts)))] * 1000
        print(
            f"\ndt between messages (ms): min {dts[0] * 1000:.2f}, median {pct(0.5):.2f}, "
            f"90% {pct(0.9):.2f}, max {dts[-1] * 1000:.1f}"
        )
        for limit in (0.001, 0.010):
            n = sum(1 for d in dts if d < limit)
            print(
                f"  {n} of {len(dts)} ({100 * n / len(dts):.0f}%) under {limit * 1000:.0f} ms"
            )

    # Notes: how long they're held and how many sound at once.
    held, lengths, max_held = {}, [], 0
    for t, port, msg in events:
        if msg.type not in ("note_on", "note_off"):
            continue
        key = (port, msg.channel, msg.note)
        if msg.type == "note_on" and msg.velocity > 0:
            held[key] = t
            max_held = max(max_held, len(held))
        elif key in held:
            lengths.append(t - held.pop(key))
    if lengths:
        lengths.sort()
        print(
            f"\n{len(lengths)} complete notes, length (s): min {lengths[0]:.3f}, "
            f"median {lengths[len(lengths) // 2]:.3f}, max {lengths[-1]:.3f}"
        )
        print(f"Most notes held at once: {max_held}")
    if held:
        print(f"{len(held)} notes never got a note-off.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "port", nargs="?", help="input port name, or part of one (captures every match)"
    )
    parser.add_argument(
        "--seconds", type=float, help="stop after this long (default: until Ctrl-C)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="CSV path (default: midi_captures/<timestamp>-<port>.csv)",
    )
    args = parser.parse_args()

    available = mido.get_input_names()
    matches = [n for n in available if args.port and args.port.lower() in n.lower()]
    if not matches:
        print("Available MIDI inputs:")
        for name in available:
            print(f"  {name}")
        if args.port:
            parser.error(f"no input port matches '{args.port}'")
        return

    events, ignored = capture(matches, args.seconds)
    summarise(events, ignored)
    if events:
        stamp = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        out = (
            args.out
            or Path("midi_captures") / f"{stamp}-{args.port.replace(' ', '_')}.csv"
        )
        write_csv(events, out)
        print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
