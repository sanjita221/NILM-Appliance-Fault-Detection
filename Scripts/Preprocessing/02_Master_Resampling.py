
"""
UK-DALE HOUSE 1 — STAGE 3 MASTER RESAMPLING
16 kHz -> 10 kHz

Input:
Original_Data/House_1/2015

Output:
Cleaned_Data/House_1/2015_10kHz

Features:
- Original recordings are never modified.
- One file is processed at a time.
- Voltage and current channels are preserved.
- Polyphase resampling using the exact 5/8 ratio.
- Recording gaps are preserved.
- Resume/checkpoint support.
- Per-file validation and summary reports.
- 24-bit FLAC output.
"""

from pathlib import Path
from datetime import datetime, timezone
import configparser
import csv
import json
import logging
import math
import os
import re
import shutil
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\UKDALE_DATA\16kHz")

INPUT_DIR = ROOT / "Original_Data" / "House_1" / "2015"

OUTPUT_DIR = ROOT / "Cleaned_Data" / "House_1" / "2015_10kHz"

REPORT_DIR = ROOT / "Reports" / "Preprocessing" / "Stage3_Resampling"

LOG_DIR = ROOT / "Logs"

CALIBRATION_FILE = ROOT / "Metadata" / "House_1_calibration.cfg"

INPUT_FS = 16000
OUTPUT_FS = 10000

UPSAMPLE = 5
DOWNSAMPLE = 8

EXPECTED_FILES = 168
EXPECTED_CHANNELS = 2

# UK-DALE House 1: 32-bit ADC scale.
ADC_SCALE = 2**31

# Channel assignment based on UK-DALE documentation.
VOLTAGE_CHANNEL = 0
CURRENT_CHANNEL = 1

# FLAC output precision.
OUTPUT_SUBTYPE = "PCM_24"

# Minimum free space safety margin.
DISK_SAFETY_GB = 5

# Resume valid completed outputs automatically.
RESUME = True

# Do not overwrite a completed valid output.
OVERWRITE = False


# ============================================================
# 2. PATHS AND REPORTS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "stage3_resampling.log"

REPORT_CSV = REPORT_DIR / "resampling_per_file_report.csv"
CHECKPOINT_CSV = REPORT_DIR / "resampling_checkpoint.csv"

SUMMARY_JSON = REPORT_DIR / "resampling_summary.json"
METADATA_JSON = REPORT_DIR / "resampling_metadata.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("Stage3")


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def timestamp_from_filename(filename):

    match = re.fullmatch(
        r"vi-(\d+)_(\d+)\.flac",
        filename
    )

    if not match:
        raise ValueError(
            f"Invalid UK-DALE filename: {filename}"
        )

    whole = int(match.group(1))
    fraction = match.group(2)

    return whole + int(fraction) / (10 ** len(fraction))


def utc_string(timestamp):

    return datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc
    ).isoformat()


def expected_output_frames(input_frames):

    return math.ceil(
        input_frames * UPSAMPLE / DOWNSAMPLE
    )


def load_calibration():

    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(
            f"Calibration file not found: {CALIBRATION_FILE}"
        )

    parser = configparser.ConfigParser()
    parser.read(CALIBRATION_FILE)

    if not parser.has_section("Calibration"):
        raise ValueError(
            "Calibration section missing."
        )

    section = parser["Calibration"]

    return {
        "volts_per_adc_step": float(
            section["volts_per_adc_step"]
        ),
        "amps_per_adc_step": float(
            section["amps_per_adc_step"]
        ),
        "phase_difference": float(
            section.get("phase_difference", "0")
        )
    }


def valid_existing_output(output_path, expected_frames):

    if not output_path.exists():
        return False

    try:
        info = sf.info(str(output_path))

        return (
            info.samplerate == OUTPUT_FS
            and info.channels == EXPECTED_CHANNELS
            and info.frames == expected_frames
            and info.subtype == OUTPUT_SUBTYPE
        )

    except Exception:
        return False


def save_csv(path, rows, fieldnames):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(temporary, path)


# ============================================================
# 4. INPUT DATASET AUDIT
# ============================================================

def inspect_input_files():

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input folder does not exist: {INPUT_DIR}"
        )

    files = sorted(
        INPUT_DIR.glob("vi-*.flac"),
        key=lambda p: timestamp_from_filename(p.name)
    )

    if len(files) != EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_FILES} files, "
            f"but found {len(files)}."
        )

    records = []

    logger.info("Inspecting input recordings...")

    for index, path in enumerate(files, start=1):

        info = sf.info(str(path))

        if info.samplerate != INPUT_FS:
            raise RuntimeError(
                f"Incorrect sample rate: {path.name}"
            )

        if info.channels != EXPECTED_CHANNELS:
            raise RuntimeError(
                f"Incorrect channel count: {path.name}"
            )

        if info.frames <= 0:
            raise RuntimeError(
                f"Empty recording: {path.name}"
            )

        start = timestamp_from_filename(path.name)

        records.append({
            "filename": path.name,
            "input_path": path,
            "start_timestamp": start,
            "start_utc": utc_string(start),
            "input_frames": int(info.frames),
            "input_duration_seconds": (
                info.frames / INPUT_FS
            ),
            "input_subtype": info.subtype,
            "input_size_bytes": path.stat().st_size,
            "output_frames": expected_output_frames(
                info.frames
            )
        })

        if index % 24 == 0:
            logger.info(
                "Input inspection: %d/%d",
                index,
                len(files)
            )

    return records


# ============================================================
# 5. CALIBRATION METADATA
# ============================================================

def create_metadata(calibration):

    metadata = {
        "stage": "Stage 3 - Resampling",
        "dataset": "UK-DALE House 1",
        "period_utc": "2015-01-01 to 2015-01-07",
        "input_sample_rate_hz": INPUT_FS,
        "output_sample_rate_hz": OUTPUT_FS,
        "resampling_ratio": "5/8",
        "input_channels": 2,
        "channel_0": "Voltage",
        "channel_1": "Current",
        "output_format": "FLAC",
        "output_subtype": OUTPUT_SUBTYPE,
        "adc_scale": ADC_SCALE,
        "calibration": calibration,
        "calibration_applied": False,
        "original_data_modified": False,
        "resampling_method": "scipy.signal.resample_poly",
        "recordings_processed_independently": True,
        "recording_gaps_filled": False,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    with open(
        METADATA_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    return metadata


# ============================================================
# 6. DISK SPACE CHECK
# ============================================================

def check_disk_space(records):

    required_bytes = sum(
        r["output_frames"]
        * EXPECTED_CHANNELS
        * 3
        for r in records
    )

    required_bytes += DISK_SAFETY_GB * (1024**3)

    free_bytes = shutil.disk_usage(
        OUTPUT_DIR
    ).free

    logger.info(
        "Estimated uncompressed 24-bit output: %.2f GB",
        required_bytes / (1024**3)
    )

    logger.info(
        "Available disk space: %.2f GB",
        free_bytes / (1024**3)
    )

    if free_bytes < required_bytes:
        raise RuntimeError(
            "Insufficient disk space for safe processing. "
            "Free space or change the output drive first."
        )


# ============================================================
# 7. PROCESS ONE RECORDING
# ============================================================

def process_recording(record):

    source = record["input_path"]

    output_path = OUTPUT_DIR / source.name

    expected_frames = record["output_frames"]

    if RESUME and valid_existing_output(
        output_path,
        expected_frames
    ):
        logger.info(
            "SKIPPED - already completed: %s",
            source.name
        )

        return {
            "filename": source.name,
            "status": "SKIPPED_VALID",
            "input_frames": record["input_frames"],
            "output_frames": expected_frames,
            "output_duration_seconds": (
                expected_frames / OUTPUT_FS
            ),
            "output_size_bytes": output_path.stat().st_size
        }

    if output_path.exists() and not OVERWRITE:
        raise RuntimeError(
            f"Existing output is invalid: {output_path}. "
            "Inspect it before allowing overwrite."
        )

    temporary_path = output_path.with_name(
        output_path.stem + ".tmp.flac"
    )

    try:

        logger.info(
            "Processing: %s",
            source.name
        )

        # Read only one recording at a time.
        data, sample_rate = sf.read(
            str(source),
            dtype="float32",
            always_2d=True
        )

        if sample_rate != INPUT_FS:
            raise RuntimeError(
                "Input sample rate changed during processing."
            )

        if data.shape[1] != EXPECTED_CHANNELS:
            raise RuntimeError(
                "Unexpected number of channels."
            )

        if not np.isfinite(data).all():
            raise RuntimeError(
                "Non-finite samples detected."
            )

        # Resample both channels independently along time axis.
        # Channel order is preserved.
        resampled = resample_poly(
            data,
            up=UPSAMPLE,
            down=DOWNSAMPLE,
            axis=0,
            window=("kaiser", 5.0)
        )

        if resampled.shape[0] != expected_frames:
            raise RuntimeError(
                f"Unexpected output frame count: "
                f"{resampled.shape[0]} != {expected_frames}"
            )

        if not np.isfinite(resampled).all():
            raise RuntimeError(
                "Non-finite values after resampling."
            )

        # Do not silently clip filter overshoot.
        peak = float(np.max(np.abs(resampled)))

        if peak > 1.0:
            raise RuntimeError(
                f"Resampled peak exceeds normalized FLAC range "
                f"({peak:.8f}). Output not written."
            )

        sf.write(
            str(temporary_path),
            resampled,
            OUTPUT_FS,
            format="FLAC",
            subtype=OUTPUT_SUBTYPE
        )

        # Verify written file before finalizing.
        info = sf.info(str(temporary_path))

        if (
            info.samplerate != OUTPUT_FS
            or info.channels != EXPECTED_CHANNELS
            or info.frames != expected_frames
            or info.subtype != OUTPUT_SUBTYPE
        ):
            raise RuntimeError(
                "Output validation failed."
            )

        os.replace(
            temporary_path,
            output_path
        )

        result = {
            "filename": source.name,
            "status": "SUCCESS",
            "input_frames": record["input_frames"],
            "output_frames": info.frames,
            "output_duration_seconds": (
                info.frames / OUTPUT_FS
            ),
            "output_size_bytes": output_path.stat().st_size,
            "resampled_peak_normalized": peak
        }

        logger.info(
            "SUCCESS: %s | output frames: %d",
            source.name,
            info.frames
        )

        return result

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


# ============================================================
# 8. MAIN WORKFLOW
# ============================================================

def main():

    start_time = time.time()

    logger.info("=" * 65)
    logger.info("STAGE 3 MASTER RESAMPLING STARTED")
    logger.info("=" * 65)

    calibration = load_calibration()

    records = inspect_input_files()

    metadata = create_metadata(calibration)

    check_disk_space(records)

    logger.info(
        "Input inspection completed: %d files",
        len(records)
    )

    logger.info(
        "Resampling ratio: %d/%d",
        UPSAMPLE,
        DOWNSAMPLE
    )

    logger.info(
        "Channel 0: Voltage | Channel 1: Current"
    )

    results = []

    report_fields = [
        "filename",
        "status",
        "input_frames",
        "output_frames",
        "output_duration_seconds",
        "output_size_bytes",
        "resampled_peak_normalized"
    ]

    checkpoint_fields = [
        "filename",
        "status",
        "output_frames"
    ]

    for index, record in enumerate(records, start=1):

        result = process_recording(record)

        results.append(result)

        save_csv(
            REPORT_CSV,
            results,
            report_fields
        )

        checkpoint_rows = [
            {
                "filename": r["filename"],
                "status": r["status"],
                "output_frames": r["output_frames"]
            }
            for r in results
        ]

        save_csv(
            CHECKPOINT_CSV,
            checkpoint_rows,
            checkpoint_fields
        )

        logger.info(
            "Overall progress: %d/%d",
            index,
            len(records)
        )

        # Release memory before loading next recording.
        del result

    # --------------------------------------------------------
    # 9. CONTINUITY VALIDATION
    # --------------------------------------------------------

    continuity_rows = []

    for index, record in enumerate(records):

        start = record["start_timestamp"]

        duration = (
            record["output_frames"] / OUTPUT_FS
        )

        end = start + duration

        next_start = None
        gap = None

        if index + 1 < len(records):

            next_start = records[
                index + 1
            ]["start_timestamp"]

            gap = next_start - end

        continuity_rows.append({
            "filename": record["filename"],
            "start_utc": record["start_utc"],
            "output_duration_seconds": duration,
            "next_start_utc": (
                utc_string(next_start)
                if next_start is not None
                else ""
            ),
            "gap_after_seconds": (
                round(gap, 6)
                if gap is not None
                else ""
            ),
            "continuity_status": (
                "GAP" if gap is not None and gap > 0.001
                else "OVERLAP" if gap is not None and gap < -0.001
                else "CONTIGUOUS"
                if gap is not None
                else "LAST_FILE"
            )
        })

    continuity_path = (
        REPORT_DIR / "resampling_continuity_report.csv"
    )

    save_csv(
        continuity_path,
        continuity_rows,
        list(continuity_rows[0].keys())
    )

    # --------------------------------------------------------
    # 10. FINAL VALIDATION
    # --------------------------------------------------------

    successful = sum(
        r["status"] in ("SUCCESS", "SKIPPED_VALID")
        for r in results
    )

    failed = len(results) - successful

    gap_count = sum(
        r["continuity_status"] == "GAP"
        for r in continuity_rows
    )

    overlap_count = sum(
        r["continuity_status"] == "OVERLAP"
        for r in continuity_rows
    )

    elapsed = time.time() - start_time

    summary = {
        "stage": "Stage 3 - Resampling",
        "dataset": "UK-DALE House 1",
        "period_utc": "2015-01-01 to 2015-01-07",
        "input_sample_rate_hz": INPUT_FS,
        "output_sample_rate_hz": OUTPUT_FS,
        "resampling_ratio": "5/8",
        "expected_files": EXPECTED_FILES,
        "processed_or_validated_files": successful,
        "failed_files": failed,
        "continuity_gaps": gap_count,
        "continuity_overlaps": overlap_count,
        "original_files_modified": False,
        "calibration_applied": False,
        "elapsed_seconds": round(elapsed, 2),
        "output_folder": str(OUTPUT_DIR),
        "per_file_report": str(REPORT_CSV),
        "continuity_report": str(continuity_path),
        "metadata_file": str(METADATA_JSON)
    }

    with open(
        SUMMARY_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("=" * 65)
    logger.info("STAGE 3 FINISHED")
    logger.info("Valid outputs: %d/%d", successful, EXPECTED_FILES)
    logger.info("Failed outputs: %d", failed)
    logger.info("Recording gaps preserved: %d", gap_count)
    logger.info("Recording overlaps: %d", overlap_count)
    logger.info("Elapsed time: %.2f seconds", elapsed)
    logger.info("Summary: %s", SUMMARY_JSON)
    logger.info("=" * 65)

    if successful == EXPECTED_FILES and failed == 0:
        logger.info("STAGE 3 OUTPUT VALIDATION PASSED")
    else:
        logger.error(
            "STAGE 3 INCOMPLETE. Check reports and logs."
        )


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        logger.warning(
            "Interrupted by user. Completed files are checkpointed."
        )

    except Exception as error:
        logger.exception(
            "STAGE 3 FAILED: %s",
            error
        )
        raise
