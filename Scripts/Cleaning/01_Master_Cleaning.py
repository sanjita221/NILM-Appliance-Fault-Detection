
"""
UK-DALE House 1 — Stage 2: Master Cleaning and Quality Audit
Dataset: 1–7 January 2015
Input: Original stereo FLAC recordings at 16 kHz

IMPORTANT:
- This script does NOT modify original recordings.
- It does NOT resample, filter, normalize, or interpolate signals.
- It reads recordings in blocks to limit RAM usage.
- Completed files are checkpointed so interrupted runs can resume.
"""

from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import logging
import math
import re
import sys
import time

try:
    import numpy as np
    import soundfile as sf
except ImportError as exc:
    print(f"Missing package: {exc}")
    print("Install using: py -m pip install numpy soundfile")
    sys.exit(1)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT
    / "Original_Data"
    / "House_1"
    / "2015"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "Reports"
    / "Cleaning"
    / "Stage2_Quality_Audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_CHANNELS = 2

START_EPOCH = 1420070400       # 2015-01-01 00:00 UTC
END_EPOCH = 1420675200         # 2015-01-08 00:00 UTC (exclusive)

EXPECTED_FILES = 168

# Read at most this many frames per block.
BLOCK_FRAMES = 1_000_000

# Filename: vi-1420070400_822191.flac
FILENAME_PATTERN = re.compile(
    r"^vi-(\d+)(?:_(\d+))?\.flac$",
    re.IGNORECASE
)

REPORT_CSV = OUTPUT_DIR / "per_file_cleaning_report.csv"
CONTINUITY_CSV = OUTPUT_DIR / "recording_continuity_report.csv"
CHECKPOINT_CSV = OUTPUT_DIR / "cleaning_checkpoint.csv"
SUMMARY_JSON = OUTPUT_DIR / "cleaning_summary.json"
LOG_FILE = OUTPUT_DIR / "cleaning.log"


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("UKDALE_Stage2")


# ============================================================
# 3. TIMESTAMP EXTRACTION
# ============================================================

def extract_timestamp(filename):
    """
    Extract the Unix timestamp from the UK-DALE filename.

    The digits after the underscore represent a fractional
    timestamp. They are interpreted as decimal digits.
    """

    match = FILENAME_PATTERN.match(filename)

    if not match:
        return None

    seconds = int(match.group(1))
    fraction_digits = match.group(2) or ""

    fraction = (
        int(fraction_digits) / (10 ** len(fraction_digits))
        if fraction_digits else 0.0
    )

    return seconds + fraction


def utc_string(epoch):
    return datetime.fromtimestamp(
        epoch, tz=timezone.utc
    ).isoformat()


# ============================================================
# 4. CHECKPOINT MANAGEMENT
# ============================================================

def load_checkpoint():
    completed = {}

    if not CHECKPOINT_CSV.exists():
        return completed

    try:
        with CHECKPOINT_CSV.open(
            "r", newline="", encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:
                completed[row["filename"]] = (
                    row["file_size"],
                    row["modified_time"]
                )

    except Exception as exc:
        logger.warning(
            "Could not read checkpoint. Starting a fresh audit: %s",
            exc
        )

    return completed


def write_checkpoint(row):
    file_exists = CHECKPOINT_CSV.exists()

    with CHECKPOINT_CSV.open(
        "a", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "file_size",
                "modified_time"
            ]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "filename": row["filename"],
            "file_size": row["file_size"],
            "modified_time": row["modified_time"]
        })


# ============================================================
# 5. FILE QUALITY AUDIT
# ============================================================

def audit_file(path):

    stat = path.stat()

    row = {
        "filename": path.name,
        "file_size": str(stat.st_size),
        "modified_time": str(stat.st_mtime_ns),
        "timestamp_epoch": "",
        "timestamp_utc": "",
        "sample_rate": "",
        "channels": "",
        "subtype": "",
        "frames": "",
        "duration_seconds": "",
        "channel_1_rms": "",
        "channel_2_rms": "",
        "channel_1_peak": "",
        "channel_2_peak": "",
        "non_finite_samples": "",
        "near_full_scale_samples": "",
        "read_status": "FAILED",
        "quality_status": "CHECK",
        "error": ""
    }

    timestamp = extract_timestamp(path.name)

    if timestamp is not None:
        row["timestamp_epoch"] = timestamp
        row["timestamp_utc"] = utc_string(timestamp)

    if stat.st_size == 0:
        row["error"] = "Zero-byte file"
        return row

    try:
        info = sf.info(str(path))

        row["sample_rate"] = info.samplerate
        row["channels"] = info.channels
        row["subtype"] = info.subtype
        row["frames"] = info.frames

        if info.samplerate <= 0:
            raise ValueError("Invalid sample rate")

        if info.channels <= 0:
            raise ValueError("Invalid channel count")

        if info.frames <= 0:
            raise ValueError("No audio frames")

        duration = info.frames / info.samplerate
        row["duration_seconds"] = round(duration, 9)

        if info.samplerate != EXPECTED_SAMPLE_RATE:
            row["error"] = (
                f"Unexpected sample rate: {info.samplerate}"
            )

        if info.channels != EXPECTED_CHANNELS:
            row["error"] += (
                f" Unexpected channel count: {info.channels}"
            )

        # Accumulators for block-wise signal statistics.
        square_sums = np.zeros(info.channels, dtype=np.float64)
        peaks = np.zeros(info.channels, dtype=np.float64)

        non_finite = 0
        near_full_scale = 0
        total_values = 0

        with sf.SoundFile(str(path), mode="r") as audio:

            while True:
                block = audio.read(
                    BLOCK_FRAMES,
                    dtype="float32",
                    always_2d=True
                )

                if block.shape[0] == 0:
                    break

                finite_mask = np.isfinite(block)
                non_finite += int(
                    block.size - np.count_nonzero(finite_mask)
                )

                # Replace invalid values only in this temporary
                # block so statistics can continue safely.
                safe_block = np.where(
                    finite_mask, block, 0.0
                )

                square_sums += np.sum(
                    safe_block.astype(np.float64) ** 2,
                    axis=0
                )

                peaks = np.maximum(
                    peaks,
                    np.max(np.abs(safe_block), axis=0)
                )

                near_full_scale += int(
                    np.count_nonzero(
                        np.abs(safe_block) >= 0.99999
                    )
                )

                total_values += block.size

        row["non_finite_samples"] = non_finite
        row["near_full_scale_samples"] = near_full_scale

        if info.channels >= 1:
            row["channel_1_rms"] = round(
                math.sqrt(square_sums[0] / info.frames), 8
            )
            row["channel_1_peak"] = round(
                float(peaks[0]), 8
            )

        if info.channels >= 2:
            row["channel_2_rms"] = round(
                math.sqrt(square_sums[1] / info.frames), 8
            )
            row["channel_2_peak"] = round(
                float(peaks[1]), 8
            )

        row["read_status"] = "SUCCESS"

        problems = []

        if info.samplerate != EXPECTED_SAMPLE_RATE:
            problems.append("Unexpected sample rate")

        if info.channels != EXPECTED_CHANNELS:
            problems.append("Unexpected channel count")

        if non_finite > 0:
            problems.append("Non-finite samples")

        if near_full_scale > 0:
            problems.append("Near-full-scale samples")

        if problems:
            row["quality_status"] = "CHECK"
            if row["error"]:
                row["error"] += "; "
            row["error"] += "; ".join(problems)
        else:
            row["quality_status"] = "PASS"

        return row

    except Exception as exc:
        row["error"] = str(exc)
        return row


# ============================================================
# 6. CSV REPORT WRITING
# ============================================================

REPORT_FIELDS = [
    "filename",
    "file_size",
    "modified_time",
    "timestamp_epoch",
    "timestamp_utc",
    "sample_rate",
    "channels",
    "subtype",
    "frames",
    "duration_seconds",
    "channel_1_rms",
    "channel_2_rms",
    "channel_1_peak",
    "channel_2_peak",
    "non_finite_samples",
    "near_full_scale_samples",
    "read_status",
    "quality_status",
    "error"
]


def save_file_report(rows):
    with REPORT_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=REPORT_FIELDS
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 7. RECORDING CONTINUITY AUDIT
# ============================================================

def continuity_audit(rows):

    valid = []

    for row in rows:
        if (
            row["read_status"] == "SUCCESS"
            and row["timestamp_epoch"] != ""
            and row["duration_seconds"] != ""
        ):
            valid.append(row)

    valid.sort(
        key=lambda item: float(item["timestamp_epoch"])
    )

    continuity_rows = []

    for index, current in enumerate(valid):

        start = float(current["timestamp_epoch"])
        duration = float(current["duration_seconds"])
        end = start + duration

        next_start = None
        gap_seconds = None
        status = "NO_NEXT_FILE"

        if index + 1 < len(valid):

            following = valid[index + 1]
            next_start = float(
                following["timestamp_epoch"]
            )

            difference = next_start - end
            gap_seconds = round(difference, 6)

            if difference > 0.001:
                status = "GAP"
            elif difference < -0.001:
                status = "OVERLAP"
            else:
                status = "CONTIGUOUS"

        continuity_rows.append({
            "filename": current["filename"],
            "start_utc": utc_string(start),
            "end_utc_estimated": utc_string(end),
            "duration_seconds": duration,
            "next_filename": (
                valid[index + 1]["filename"]
                if index + 1 < len(valid) else ""
            ),
            "gap_or_overlap_seconds": gap_seconds,
            "continuity_status": status
        })

    fields = [
        "filename",
        "start_utc",
        "end_utc_estimated",
        "duration_seconds",
        "next_filename",
        "gap_or_overlap_seconds",
        "continuity_status"
    ]

    with CONTINUITY_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(continuity_rows)

    return continuity_rows


# ============================================================
# 8. EXPECTED HOURLY FILE CHECK
# ============================================================

def check_hourly_slots(rows):

    present_slots = set()
    invalid_names = []

    for row in rows:

        timestamp = extract_timestamp(row["filename"])

        if timestamp is None:
            invalid_names.append(row["filename"])
            continue

        if START_EPOCH <= timestamp < END_EPOCH:
            slot = int((timestamp - START_EPOCH) // 3600)
            present_slots.add(slot)

    missing_slots = [
        slot for slot in range(EXPECTED_FILES)
        if slot not in present_slots
    ]

    return missing_slots, invalid_names


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    logger.info("=" * 65)
    logger.info("UK-DALE STAGE 2 — QUALITY AUDIT")
    logger.info("=" * 65)

    logger.info("Project: %s", PROJECT_ROOT)
    logger.info("Input: %s", INPUT_DIR)
    logger.info("Output: %s", OUTPUT_DIR)

    if not INPUT_DIR.exists():
        logger.error("Input folder does not exist.")
        sys.exit(1)

    files = sorted(
        INPUT_DIR.glob("*.flac"),
        key=lambda p: p.name.lower()
    )

    logger.info("FLAC files discovered: %d", len(files))

    checkpoint = load_checkpoint()

    rows = []
    newly_audited = 0
    skipped = 0

    start_time = time.time()

    for index, path in enumerate(files, start=1):

        stat = path.stat()

        current_signature = (
            str(stat.st_size),
            str(stat.st_mtime_ns)
        )

        if checkpoint.get(path.name) == current_signature:

            # Reuse an existing report row if available.
            existing_row = None

            if REPORT_CSV.exists():
                with REPORT_CSV.open(
                    "r", newline="", encoding="utf-8"
                ) as report_file:

                    for old_row in csv.DictReader(report_file):
                        if old_row["filename"] == path.name:
                            existing_row = old_row
                            break

            if existing_row is not None:
                rows.append(existing_row)
                skipped += 1
                logger.info(
                    "[%d/%d] Reused checkpoint: %s",
                    index, len(files), path.name
                )
                continue

        logger.info(
            "[%d/%d] Auditing: %s",
            index, len(files), path.name
        )

        row = audit_file(path)

        rows.append(row)
        write_checkpoint(row)
        newly_audited += 1

    save_file_report(rows)

    continuity_rows = continuity_audit(rows)

    missing_slots, invalid_names = check_hourly_slots(rows)

    successful = sum(
        row["read_status"] == "SUCCESS" for row in rows
    )

    failed = len(rows) - successful

    passed = sum(
        row["quality_status"] == "PASS" for row in rows
    )

    flagged = sum(
        row["quality_status"] == "CHECK" for row in rows
    )

    gap_count = sum(
        row["continuity_status"] == "GAP"
        for row in continuity_rows
    )

    overlap_count = sum(
        row["continuity_status"] == "OVERLAP"
        for row in continuity_rows
    )

    summary = {
        "stage": "Stage 2 - Original Data Quality Audit",
        "dataset": "UK-DALE House 1",
        "period_utc": "2015-01-01 to 2015-01-07",
        "input_folder": str(INPUT_DIR),
        "output_folder": str(OUTPUT_DIR),
        "expected_sample_rate_hz": EXPECTED_SAMPLE_RATE,
        "expected_channels": EXPECTED_CHANNELS,
        "expected_hourly_files": EXPECTED_FILES,
        "discovered_files": len(files),
        "successfully_read_files": successful,
        "failed_files": failed,
        "quality_pass_files": passed,
        "quality_check_files": flagged,
        "missing_hourly_slots": missing_slots,
        "invalid_filenames": invalid_names,
        "continuity_gaps": gap_count,
        "continuity_overlaps": overlap_count,
        "newly_audited_files": newly_audited,
        "reused_checkpoint_files": skipped,
        "elapsed_seconds": round(time.time() - start_time, 2),
        "reports": {
            "per_file": str(REPORT_CSV),
            "continuity": str(CONTINUITY_CSV),
            "checkpoint": str(CHECKPOINT_CSV),
            "log": str(LOG_FILE)
        },
        "original_files_modified": False
    }

    with SUMMARY_JSON.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("=" * 65)
    logger.info("STAGE 2 AUDIT COMPLETED")
    logger.info("Files discovered: %d", len(files))
    logger.info("Successfully read: %d", successful)
    logger.info("Failed: %d", failed)
    logger.info("Quality PASS: %d", passed)
    logger.info("Quality CHECK: %d", flagged)
    logger.info("Missing hourly slots: %d", len(missing_slots))
    logger.info("Continuity gaps: %d", gap_count)
    logger.info("Continuity overlaps: %d", overlap_count)
    logger.info("Summary: %s", SUMMARY_JSON)
    logger.info("=" * 65)

    print("\nSTAGE 2 SUMMARY")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
