"""Summarize HiAD batch throughput from the monotonic runner logs."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

PROGRESS = re.compile(r'^TAI_HIAD_PROGRESS (\d) (\w+) (\d) (\d) (\d+) (\d+) elapsed ([\d.]+)$')
COMPLETE = re.compile(r'^TAI_HIAD_COMPLETE (\d) (\w+) (\d) (\d) ([a-f0-9]{64})$')
SUSPENSION_SEC_APPROX = 15 * 3600 + 21 * 60  # 19:41 CST to 11:02 CST (minute precision)


def analyze(paths, exclude_original_suspension):
    batches = defaultdict(list)
    durations = defaultdict(list)
    excluded = []
    completed = set()
    latest = {}
    for path in sorted(paths):
        prior = None
        active_key = None
        previous_completed_elapsed = 0.0
        paused_inside_cell = 0.0
        for line in path.read_text(errors='replace').splitlines():
            if line.startswith('TAI_HIAD_ARM '):
                prior = active_key = None
                previous_completed_elapsed = paused_inside_cell = 0.0
            match = PROGRESS.fullmatch(line)
            if match:
                gpu, category, seed, shot, count, total, elapsed = match.groups()
                key = (gpu, category, int(seed), int(shot))
                count, total, elapsed = int(count), int(total), float(elapsed)
                if key != active_key:
                    active_key, prior = key, None
                    paused_inside_cell = 0.0
                if prior is not None:
                    prior_count, prior_elapsed = prior
                    seconds = elapsed - prior_elapsed
                    if exclude_original_suspension and seconds > 12 * 3600:
                        excluded.append({'gpu': int(gpu), 'cell': list(key[1:]), 'span_sec': round(seconds, 1)})
                        paused_inside_cell += SUSPENSION_SEC_APPROX
                    elif count - prior_count == 16 and seconds > 0:
                        batches[key[-1]].append(seconds)
                prior = count, elapsed
                latest[gpu] = {'class': category, 'seed': int(seed), 'shot': int(shot), 'images': count,
                               'total_images': total, 'elapsed_reported_sec': elapsed}
            match = COMPLETE.fullmatch(line)
            if match:
                gpu, category, seed, shot, _ = match.groups()
                key = gpu, category, int(seed), int(shot)
                assert key not in completed and key == active_key and prior is not None, (path, key)
                completed.add(key)
                duration = prior[1] - previous_completed_elapsed - paused_inside_cell
                durations[key[-1]].append(duration)
                previous_completed_elapsed = prior[1]
    return {
        'sealed': len(completed),
        'latest_progress': latest,
        'excluded_suspension_batches': excluded,
        'cell_cycle_note': 'End-of-scoring timestamps. Includes fit and previous-cell sealing after first cell. Phase 1 long pause removed using approximate minute-resolution interval. Shared hardware.',
        'per_shot': {
            str(shot): {
                'regular_full_batches': len(batches[shot]),
                'median_seconds_per_regular_full_batch_after_first': median(batches[shot]) if batches[shot] else None,
                'completed_cells': len(durations[shot]),
                'median_cell_cycle_seconds': median(durations[shot]) if durations[shot] else None,
            }
            for shot in (1, 2, 4, 8)
        },
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path)
    args = parser.parse_args()
    print(json.dumps({
        'phase1_original': analyze(args.logs.glob('hiad-gpu?.log'), True),
        'phase1_recovery': analyze(args.logs.glob('hiad-resume-gpu?.log'), False),
        'phase2_low_detail': analyze(args.logs.glob('hiad-low-gpu?.log'), False),
    }, indent=2))
