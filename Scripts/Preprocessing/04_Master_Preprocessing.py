
"""
UK-DALE HOUSE 1
STAGE 4 MASTER PREPROCESSING

Input:
Cleaned_Data/House_1/2015_10kHz

Stage 4:
1. Window segmentation
2. Adaptive current-change event detection
3. Event ID assignment
4. Instance-normalization statistics
5. Event-window mapping
6. Chronological 70/15/15 split
7. Dataset preparation and validation

IMPORTANT:
- No STFT or CWT in this stage.
- No artificial filling of recording gaps.
- No active-power event labels until phase calibration is verified.
- Event threshold sensitivity is evaluated at multiple MAD
  multipliers; no single multiplier is assumed to be optimal.
- Waveforms remain in the source FLAC files. Window indices
  and normalization statistics are saved for later retrieval.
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
import sys
import time
import gc

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(r"D:\UKDALE_DATA\16kHz")

INPUT_DIR = (
    ROOT / "Cleaned_Data" / "House_1" / "2015_10kHz"
)

CALIBRATION_FILE = (
    ROOT / "Metadata" / "House_1_calibration.cfg"
)

OUTPUT_DIR = (
    ROOT / "Cleaned_Data" / "House_1" / "Stage4_Preprocessed"
)

REPORT_DIR = (
    ROOT / "Reports" / "Preprocessing" / "Stage4_Preprocessing"
)

LOG_DIR = ROOT / "Logs"

# Input signal settings
SAMPLE_RATE = 10000
CHANNELS = 2

# Channel order from UK-DALE House 1 documentation
VOLTAGE_CHANNEL = 0
CURRENT_CHANNEL = 1

# UK mains frequency
MAINS_FREQUENCY = 50

# 8-second window
WINDOW_SECONDS = 8
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS

# 50% overlap
OVERLAP_RATIO = 0.50
STRIDE_SAMPLES = int(
    WINDOW_SAMPLES * (1 - OVERLAP_RATIO)
)

# 50 Hz cycle contains 200 samples at 10 kHz
SAMPLES_PER_CYCLE = SAMPLE_RATE // MAINS_FREQUENCY

# Adaptive threshold sensitivity analysis.
# These are candidate statistical multipliers, not a
# claimed reproduction of the 2023 paper.
MAD_MULTIPLIERS = [3.0, 4.0, 5.0, 6.0]

# Local context: 101 cycles = approximately 2.02 seconds.
# This is an analysis setting to be evaluated, not a
# published parameter copied from the cited paper.
ADAPTIVE_CONTEXT_CYCLES = 101

# Chronological split
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

EXPECTED_FILES = 168

# Checkpointing
CHECKPOINT_EVERY_FILES = 1

# Do not save duplicated waveform windows.
# Windows are represented by source file + sample indices.


# ============================================================
# 2. CREATE FOLDERS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_DIR = OUTPUT_DIR / "Window_Dataset"
EVENT_DIR = OUTPUT_DIR / "Event_Dataset"
MAPPING_DIR = OUTPUT_DIR / "Event_Window_Mapping"

for folder in [WINDOW_DIR, EVENT_DIR, MAPPING_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "stage4_preprocessing.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("Stage4")


# ============================================================
# 3. FILE AND CALIBRATION HELPERS
# ============================================================

def timestamp_from_filename(filename):

    match = re.fullmatch(
        r"vi-(\d+)_(\d+)\.flac",
        filename
    )

    if not match:
        raise ValueError(
            f"Invalid filename: {filename}"
        )

    whole = int(match.group(1))
    fraction = match.group(2)

    return whole + (
        int(fraction) / (10 ** len(fraction))
    )


def utc_string(timestamp):

    return datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc
    ).isoformat()


def load_calibration():

    if not CALIBRATION_FILE.exists():
        raise FileNotFoundError(
            f"Calibration file missing: {CALIBRATION_FILE}"
        )

    parser = configparser.ConfigParser()
    parser.read(CALIBRATION_FILE)

    if not parser.has_section("Calibration"):
        raise ValueError(
            "Calibration section missing."
        )

    section = parser["Calibration"]

    calibration = {
        "volts_per_adc_step": float(
            section["volts_per_adc_step"]
        ),
        "amps_per_adc_step": float(
            section["amps_per_adc_step"]
        ),
        "phase_difference": float(
            section["phase_difference"]
        )
    }

    if (
        calibration["volts_per_adc_step"] <= 0
        or calibration["amps_per_adc_step"] <= 0
    ):
        raise ValueError(
            "Invalid calibration scale."
        )

    return calibration


def get_input_files():

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input folder missing: {INPUT_DIR}"
        )

    files = sorted(
        INPUT_DIR.glob("vi-*.flac"),
        key=lambda p: timestamp_from_filename(p.name)
    )

    if len(files) != EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_FILES} files, "
            f"found {len(files)}."
        )

    return files


# ============================================================
# 4. INSTANCE NORMALIZATION STATISTICS
# ============================================================

def calculate_window_statistics(data, starts):

    """
    Calculate per-window mean and standard deviation.

    Statistics are calculated separately for voltage and
    current, over each complete 8-second window.

    Actual normalized waveform windows are not duplicated
    or saved here. Their source indices are stored instead.
    """

    means = []
    stds = []

    for start in starts:

        end = start + WINDOW_SAMPLES

        window = data[
            start:end, :
        ]

        if window.shape[0] != WINDOW_SAMPLES:
            continue

        mean = np.mean(
            window,
            axis=0,
            dtype=np.float64
        )

        std = np.std(
            window,
            axis=0,
            dtype=np.float64
        )

        means.append(mean)
        stds.append(std)

    return (
        np.asarray(means, dtype=np.float64),
        np.asarray(stds, dtype=np.float64)
    )


# ============================================================
# 5. ADAPTIVE EVENT DETECTION
# ============================================================

def detect_current_change_events(
    current,
    file_start_timestamp,
    filename
):

    """
    Preliminary event-marker method.

    Step 1:
    Calculate cycle-level current RMS.

    Step 2:
    Calculate the absolute difference between
    consecutive cycle RMS values.

    Step 3:
    Estimate a local median and MAD.

    Step 4:
    Detect deviations above adaptive thresholds.

    Multiple MAD multipliers are tested for sensitivity.

    These are current-change candidates, not confirmed
    appliance ON/OFF events.
    """

    usable_samples = (
        len(current) // SAMPLES_PER_CYCLE
    ) * SAMPLES_PER_CYCLE

    if usable_samples < SAMPLES_PER_CYCLE * 2:
        return []

    current_cycles = current[
        :usable_samples
    ].reshape(
        -1,
        SAMPLES_PER_CYCLE
    )

    cycle_rms = np.sqrt(
        np.mean(
            np.square(
                current_cycles,
                dtype=np.float64
            ),
            axis=1
        )
    )

    del current_cycles

    # Difference between consecutive cycle RMS values.
    differences = np.abs(
        np.diff(cycle_rms)
    )

    del cycle_rms

    if len(differences) == 0:
        return []

    # Local median of absolute differences.
    local_median = median_filter(
        differences,
        size=ADAPTIVE_CONTEXT_CYCLES,
        mode="nearest"
    )

    deviations = np.abs(
        differences - local_median
    )

    local_mad = median_filter(
        deviations,
        size=ADAPTIVE_CONTEXT_CYCLES,
        mode="nearest"
    )

    # Robust MAD-to-standard-deviation conversion.
    robust_sigma = 1.4826 * local_mad

    all_events = []

    for multiplier in MAD_MULTIPLIERS:

        threshold = (
            local_median
            + multiplier * robust_sigma
        )

        detected = differences > threshold

        # Group consecutive threshold crossings.
        indices = np.flatnonzero(detected)

        if len(indices) == 0:
            continue

        groups = np.split(
            indices,
            np.where(np.diff(indices) > 1)[0] + 1
        )

        event_number = 0

        for group in groups:

            if len(group) == 0:
                continue

            event_number += 1

            first_index = int(group[0])

            # One cycle is 1/50 second.
            event_offset = (
                (first_index + 1)
                / MAINS_FREQUENCY
            )

            event_timestamp = (
                file_start_timestamp
                + event_offset
            )

            peak_change = float(
                np.max(differences[group])
            )

            event_id = (
                f"{Path(filename).stem}"
                f"_K{multiplier:g}"
                f"_E{event_number:06d}"
            )

            all_events.append({
                "event_id": event_id,
                "filename": filename,
                "threshold_multiplier": multiplier,
                "cycle_index": first_index,
                "event_timestamp": event_timestamp,
                "event_utc": utc_string(
                    event_timestamp
                ),
                "current_rms_change_A": peak_change,
                "event_type": "CURRENT_CHANGE_CANDIDATE"
            })

    del differences
    del local_median
    del deviations
    del local_mad
    del robust_sigma

    return all_events


# ============================================================
# 6. SAVE CSV SAFELY
# ============================================================

def save_csv(path, rows, fields):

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
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    os.replace(
        temporary,
        path
    )


def append_json_checkpoint(path, data):

    temporary = path.with_suffix(".tmp")

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )

    os.replace(
        temporary,
        path
    )


# ============================================================
# 7. PROCESS ONE RECORDING
# ============================================================

def process_one_file(
    path,
    calibration,
    global_windows,
    global_events,
    file_reports
):

    logger.info(
        "Processing: %s",
        path.name
    )

    info = sf.info(str(path))

    if (
        info.samplerate != SAMPLE_RATE
        or info.channels != CHANNELS
        or info.frames <= 0
    ):
        raise RuntimeError(
            f"Invalid Stage 3 recording: {path.name}"
        )

    file_start = timestamp_from_filename(
        path.name
    )

    # Read one recording at a time.
    data, sample_rate = sf.read(
        str(path),
        dtype="float32",
        always_2d=True
    )

    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(
            "Unexpected sample rate."
        )

    if data.shape[1] != CHANNELS:
        raise RuntimeError(
            "Unexpected channel count."
        )

    if not np.isfinite(data).all():
        raise RuntimeError(
            "Non-finite input samples."
        )

    # Convert normalized samples to physical units.
    # SoundFile float samples are normalized relative to
    # the original integer full-scale range.
    adc_scale = 2**31

    voltage = (
        data[:, VOLTAGE_CHANNEL].astype(np.float64)
        * adc_scale
        * calibration["volts_per_adc_step"]
    )

    current = (
        data[:, CURRENT_CHANNEL].astype(np.float64)
        * adc_scale
        * calibration["amps_per_adc_step"]
    )

    if (
        not np.isfinite(voltage).all()
        or not np.isfinite(current).all()
    ):
        raise RuntimeError(
            "Invalid calibrated signal."
        )

    # --------------------------------------------------------
    # WINDOW SEGMENTATION
    # --------------------------------------------------------

    frames = len(data)

    starts = np.arange(
        0,
        frames - WINDOW_SAMPLES + 1,
        STRIDE_SAMPLES,
        dtype=np.int64
    )

    # Per-window instance-normalization statistics.
    means, stds = calculate_window_statistics(
        data,
        starts
    )

    if len(means) != len(starts):
        raise RuntimeError(
            "Window statistics count mismatch."
        )

    # --------------------------------------------------------
    # EVENT DETECTION
    # --------------------------------------------------------

    events = detect_current_change_events(
        current,
        file_start,
        path.name
    )

    global_events.extend(events)

    # --------------------------------------------------------
    # WINDOW INDEX AND METADATA
    # --------------------------------------------------------

    for index, start in enumerate(starts):

        start = int(start)
        end = start + WINDOW_SAMPLES

        start_timestamp = (
            file_start + start / SAMPLE_RATE
        )

        end_timestamp = (
            file_start + end / SAMPLE_RATE
        )

        window_id = (
            f"{Path(path.name).stem}"
            f"_W{index:06d}"
        )

        global_windows.append({
            "window_id": window_id,
            "filename": path.name,
            "window_index": index,
            "start_sample": start,
            "end_sample_exclusive": end,
            "window_start_timestamp": start_timestamp,
            "window_end_timestamp": end_timestamp,
            "window_start_utc": utc_string(
                start_timestamp
            ),
            "window_end_utc": utc_string(
                end_timestamp
            ),
            "duration_seconds": WINDOW_SECONDS,
            "stride_seconds": (
                STRIDE_SAMPLES / SAMPLE_RATE
            ),
            "voltage_mean": float(
                means[index, VOLTAGE_CHANNEL]
            ),
            "voltage_std": float(
                stds[index, VOLTAGE_CHANNEL]
            ),
            "current_mean": float(
                means[index, CURRENT_CHANNEL]
            ),
            "current_std": float(
                stds[index, CURRENT_CHANNEL]
            ),
            "normalization_method": (
                "PER_WINDOW_INSTANCE_NORMALIZATION"
            )
        })

    file_reports.append({
        "filename": path.name,
        "input_frames": frames,
        "duration_seconds": frames / SAMPLE_RATE,
        "window_count": len(starts),
        "event_candidate_count": len(events),
        "status": "SUCCESS"
    })

    logger.info(
        "%s | windows=%d | event candidates=%d",
        path.name,
        len(starts),
        len(events)
    )

    del data
    del voltage
    del current
    del means
    del stds
    del starts
    del events

    gc.collect()


# ============================================================
# 8. CHRONOLOGICAL DATA SPLITTING
# ============================================================

def assign_chronological_splits(windows):

    if not windows:
        raise RuntimeError(
            "No windows generated."
        )

    first_timestamp = min(
        w["window_start_timestamp"]
        for w in windows
    )

    last_timestamp = max(
        w["window_end_timestamp"]
        for w in windows
    )

    total_duration = (
        last_timestamp - first_timestamp
    )

    train_boundary = (
        first_timestamp
        + total_duration * TRAIN_RATIO
    )

    validation_boundary = (
        first_timestamp
        + total_duration
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    assigned = []
    purged = []

    for window in windows:

        start = window["window_start_timestamp"]
        end = window["window_end_timestamp"]

        if end <= train_boundary:
            split = "train"

        elif start >= train_boundary and (
            end <= validation_boundary
        ):
            split = "validation"

        elif start >= validation_boundary:
            split = "test"

        else:
            # Remove windows that cross a split boundary.
            purged.append(window)
            continue

        window["split"] = split

        assigned.append(window)

    return (
        assigned,
        purged,
        train_boundary,
        validation_boundary
    )


# ============================================================
# 9. EVENT-WINDOW MAPPING
# ============================================================

def map_events_to_windows(
    windows,
    events
):

    mapping = []

    events_by_file = {}

    for event in events:

        events_by_file.setdefault(
            event["filename"],
            []
        ).append(event)

    for window in windows:

        candidates = events_by_file.get(
            window["filename"],
            []
        )

        start = window["window_start_timestamp"]
        end = window["window_end_timestamp"]

        for multiplier in MAD_MULTIPLIERS:

            matched = [
                event
                for event in candidates
                if (
                    event["threshold_multiplier"]
                    == multiplier
                    and start <= event["event_timestamp"] < end
                )
            ]

            mapping.append({
                "window_id": window["window_id"],
                "filename": window["filename"],
                "split": window["split"],
                "threshold_multiplier": multiplier,
                "event_count": len(matched),
                "event_ids": ";".join(
                    event["event_id"]
                    for event in matched
                )
            })

    return mapping


# ============================================================
# 10. MAIN WORKFLOW
# ============================================================

def main():

    start_time = time.time()

    logger.info("=" * 70)
    logger.info("STAGE 4 MASTER PREPROCESSING STARTED")
    logger.info("=" * 70)

    calibration = load_calibration()

    files = get_input_files()

    logger.info(
        "Input recordings: %d",
        len(files)
    )

    logger.info(
        "Window: %d seconds",
        WINDOW_SECONDS
    )

    logger.info(
        "Stride: %d seconds",
        STRIDE_SAMPLES / SAMPLE_RATE
    )

    logger.info(
        "Samples per channel: %d",
        WINDOW_SAMPLES
    )

    logger.info(
        "Adaptive MAD multipliers: %s",
        MAD_MULTIPLIERS
    )

    global_windows = []
    global_events = []
    file_reports = []

    checkpoint_path = (
        REPORT_DIR / "stage4_checkpoint.json"
    )

    # --------------------------------------------------------
    # PROCESS ALL FILES
    # --------------------------------------------------------

    for index, path in enumerate(files, start=1):

        process_one_file(
            path,
            calibration,
            global_windows,
            global_events,
            file_reports
        )

        if index % CHECKPOINT_EVERY_FILES == 0:

            checkpoint = {
                "completed_files": index,
                "total_files": len(files),
                "completed_filenames": [
                    r["filename"]
                    for r in file_reports
                ],
                "last_updated_utc": datetime.now(
                    timezone.utc
                ).isoformat()
            }

            append_json_checkpoint(
                checkpoint_path,
                checkpoint
            )

        logger.info(
            "Overall progress: %d/%d",
            index,
            len(files)
        )

    # --------------------------------------------------------
    # CHRONOLOGICAL SPLIT
    # --------------------------------------------------------

    global_windows.sort(
        key=lambda w: w["window_start_timestamp"]
    )

    (
        assigned_windows,
        purged_windows,
        train_boundary,
        validation_boundary
    ) = assign_chronological_splits(
        global_windows
    )

    logger.info(
        "Generated windows: %d",
        len(global_windows)
    )

    logger.info(
        "Purged boundary windows: %d",
        len(purged_windows)
    )

    # --------------------------------------------------------
    # EVENT-WINDOW MAPPING
    # --------------------------------------------------------

    mapping = map_events_to_windows(
        assigned_windows,
        global_events
    )

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    window_fields = list(
        assigned_windows[0].keys()
    )

    event_fields = list(
        global_events[0].keys()
    ) if global_events else [
        "event_id",
        "filename",
        "threshold_multiplier",
        "cycle_index",
        "event_timestamp",
        "event_utc",
        "current_rms_change_A",
        "event_type"
    ]

    mapping_fields = [
        "window_id",
        "filename",
        "split",
        "threshold_multiplier",
        "event_count",
        "event_ids"
    ]

    file_fields = [
        "filename",
        "input_frames",
        "duration_seconds",
        "window_count",
        "event_candidate_count",
        "status"
    ]

    save_csv(
        WINDOW_DIR / "window_index.csv",
        assigned_windows,
        window_fields
    )

    save_csv(
        EVENT_DIR / "event_candidates.csv",
        global_events,
        event_fields
    )

    save_csv(
        MAPPING_DIR / "event_window_mapping.csv",
        mapping,
        mapping_fields
    )

    save_csv(
        REPORT_DIR / "per_file_preprocessing_report.csv",
        file_reports,
        file_fields
    )

    # --------------------------------------------------------
    # SPLIT SUMMARY
    # --------------------------------------------------------

    split_counts = {
        split: sum(
            w["split"] == split
            for w in assigned_windows
        )
        for split in [
            "train",
            "validation",
            "test"
        ]
    }

    event_counts = {
        str(multiplier): sum(
            e["threshold_multiplier"] == multiplier
            for e in global_events
        )
        for multiplier in MAD_MULTIPLIERS
    }

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    all_unique_ids = [
        w["window_id"]
        for w in assigned_windows
    ]

    duplicate_window_ids = (
        len(all_unique_ids)
        - len(set(all_unique_ids))
    )

    if duplicate_window_ids != 0:
        raise RuntimeError(
            "Duplicate window IDs detected."
        )

    if len(assigned_windows) == 0:
        raise RuntimeError(
            "No valid windows remain after splitting."
        )

    if sum(split_counts.values()) != len(
        assigned_windows
    ):
        raise RuntimeError(
            "Split count validation failed."
        )

    # Check split temporal order.
    train_end = max(
        w["window_end_timestamp"]
        for w in assigned_windows
        if w["split"] == "train"
    )

    validation_start = min(
        w["window_start_timestamp"]
        for w in assigned_windows
        if w["split"] == "validation"
    )

    validation_end = max(
        w["window_end_timestamp"]
        for w in assigned_windows
        if w["split"] == "validation"
    )

    test_start = min(
        w["window_start_timestamp"]
        for w in assigned_windows
        if w["split"] == "test"
    )

    if train_end > validation_start:
        raise RuntimeError(
            "Training/validation temporal overlap detected."
        )

    if validation_end > test_start:
        raise RuntimeError(
            "Validation/test temporal overlap detected."
        )

    elapsed = time.time() - start_time

    summary = {
        "stage": "Stage 4 - Preprocessing",
        "dataset": "UK-DALE House 1",
        "input_sample_rate_hz": SAMPLE_RATE,
        "window_seconds": WINDOW_SECONDS,
        "window_samples_per_channel": WINDOW_SAMPLES,
        "overlap_percent": 50,
        "stride_seconds": (
            STRIDE_SAMPLES / SAMPLE_RATE
        ),
        "samples_per_cycle": SAMPLES_PER_CYCLE,
        "mains_frequency_hz": MAINS_FREQUENCY,
        "input_files": len(files),
        "successfully_processed_files": len(
            file_reports
        ),
        "total_generated_windows": len(
            global_windows
        ),
        "valid_windows_after_purging": len(
            assigned_windows
        ),
        "purged_boundary_windows": len(
            purged_windows
        ),
        "split_counts": split_counts,
        "event_candidates_by_mad_multiplier": (
            event_counts
        ),
        "event_detection_method": (
            "Local median + MAD adaptive threshold "
            "on cycle-level current RMS changes"
        ),
        "event_labels": (
            "Current-change candidates, not confirmed "
            "appliance ON/OFF or active-power events"
        ),
        "calibration_applied": True,
        "phase_correction_applied": False,
        "active_power_event_detection": False,
        "window_waveforms_duplicated": False,
        "original_files_modified": False,
        "recording_gaps_filled": False,
        "feature_extraction_included": False,
        "train_boundary_utc": utc_string(
            train_boundary
        ),
        "validation_boundary_utc": utc_string(
            validation_boundary
        ),
        "chronological_split_validation": "PASSED",
        "duplicate_window_id_check": "PASSED",
        "elapsed_seconds": round(elapsed, 2),
        "output_folder": str(OUTPUT_DIR)
    }

    summary_path = (
        REPORT_DIR / "stage4_preprocessing_summary.json"
    )

    append_json_checkpoint(
        summary_path,
        summary
    )

    # Save threshold comparison report.
    threshold_report = []

    for multiplier in MAD_MULTIPLIERS:

        threshold_report.append({
            "mad_multiplier": multiplier,
            "event_candidate_count": event_counts[
                str(multiplier)
            ],
            "selection_status": (
                "NOT_SELECTED - REQUIRES VALIDATION"
            )
        })

    save_csv(
        REPORT_DIR / "threshold_sensitivity_report.csv",
        threshold_report,
        [
            "mad_multiplier",
            "event_candidate_count",
            "selection_status"
        ]
    )

    # --------------------------------------------------------
    # FINISHED
    # --------------------------------------------------------

    logger.info("=" * 70)
    logger.info("STAGE 4 PROCESSING FINISHED")
    logger.info("Files processed: %d", len(file_reports))
    logger.info("Generated windows: %d", len(global_windows))
    logger.info("Valid windows: %d", len(assigned_windows))
    logger.info("Purged windows: %d", len(purged_windows))
    logger.info("Train windows: %d", split_counts["train"])
    logger.info("Validation windows: %d", split_counts["validation"])
    logger.info("Test windows: %d", split_counts["test"])
    logger.info("Event candidates: %d", len(global_events))
    logger.info("Elapsed seconds: %.2f", elapsed)
    logger.info("Summary: %s", summary_path)
    logger.info("=" * 70)

    logger.info(
        "Stage 4 preprocessing output generated. "
        "Research threshold selection and signal validation "
        "are still required."
    )


# ============================================================
# 11. RUN
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        logger.warning(
            "Processing interrupted by user."
        )

    except Exception as error:
        logger.exception(
            "STAGE 4 FAILED: %s",
            error
        )
        raise
