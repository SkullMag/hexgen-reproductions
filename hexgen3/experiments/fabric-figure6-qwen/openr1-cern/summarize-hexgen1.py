"""Join a HexGen-1 replay with the archived HexGen-2/3 12 arrivals/min runs."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import tarfile


WORKLOADS = ('wildgpt', 'openthoughts', 'openr1', 'numinamath')
REQUEST_KEYS = ('id', 'prompt_id', 'scheduled_offset_s', 'input_tokens', 'requested_output_tokens')
RUN_KEYS = ('trace_sha256', 'arrivals_sha256', 'duration_seconds', 'offered')


def read_capture(directory, run, method):
    path = directory / f'{run}-{method}.tgz'
    with tarfile.open(path) as archive:
        summary = json.load(archive.extractfile(f'{method}/summary.json'))
        rows = sorted(map(json.loads, archive.extractfile(f'{method}/requests.jsonl')),
                      key=lambda row: row['index'])
    if not summary['capture_complete'] or len(rows) != 36 or summary['method'] != method:
        raise ValueError(f'Incomplete or mislabeled capture: {path}')
    return summary, rows


def check_inputs(actual, expected, run):
    summary, requests = actual
    prior_summary, prior_requests = expected
    if any(summary[key] != prior_summary[key] for key in RUN_KEYS):
        raise ValueError(f'{run} differs from the archived trace or arrival schedule')
    for row, prior in zip(requests, prior_requests):
        if any(row[key] != prior[key] for key in REQUEST_KEYS):
            raise ValueError(f'{run} has different offered requests at index {row["index"]}')


def summarize(capture, comparison_row, method='hexgen'):
    summary, requests = capture
    successes = [row for row in requests if row['success']]
    durations = sorted(row['submit_to_completion_seconds'] for row in successes)
    if any(len(row['server']['token_ids']) != row['requested_output_tokens'] for row in successes):
        raise ValueError(f'{summary["run_id"]} returned a different output length')
    in_window = sum(row['within_measurement_window'] for row in successes)
    return dict(comparison_row, method=method, in_window=in_window, succeeded=len(successes),
                failures=len(requests) - len(successes),
                requests_per_second=in_window / summary['duration_seconds'],
                p99_seconds=durations[math.ceil(0.99 * len(durations)) - 1] if durations else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hexgen1_captures', type=Path)
    parser.add_argument('openr1_artifacts', type=Path)
    parser.add_argument('suite_artifacts', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--homogeneous-captures', type=Path,
                        help='Append the measured homogeneous HexGen-1 run')
    parser.add_argument('--homogeneous-replicas', type=int, choices=(1, 2), default=2,
                        help='Number of serving endpoints in the homogeneous run')
    args = parser.parse_args()
    for workload in WORKLOADS:
        run = f'{workload}-r1200-s061'
        is_openr1 = workload == 'openr1'
        prior_dir = args.openr1_artifacts if is_openr1 else args.suite_artifacts
        actual = read_capture(args.hexgen1_captures, run, 'hexgen')
        for method in ('hexgen2', 'hexgen3'):
            check_inputs(actual, read_capture(prior_dir / 'captures', run, method), run)
        prior_results = prior_dir if is_openr1 else prior_dir / workload
        with (prior_results / 'analysis' / 'rate-summary.csv').open(newline='') as stream:
            rows = [row for row in csv.DictReader(stream) if float(row['load_multiplier']) == 12]
        baseline, = [row for row in rows if row['method'] == 'hexgen2']
        rows.append(summarize(actual, baseline))
        if args.homogeneous_captures:
            capture_method = 'hexgen' if args.homogeneous_replicas == 1 else 'hexgen_homogeneous'
            homogeneous = read_capture(args.homogeneous_captures, run, capture_method)
            check_inputs(homogeneous, actual, run)
            routed = Counter(row['endpoint'] for row in homogeneous[1])
            replicas = args.homogeneous_replicas
            if len(routed) != replicas or any(count * replicas != 36 for count in routed.values()):
                raise ValueError(f'{run} must split 36 requests evenly across {replicas} endpoint(s)')
            rows.append(summarize(homogeneous, baseline, method='hexgen_homogeneous'))
        result = args.output / workload
        result.mkdir(parents=True, exist_ok=True)
        with (result / 'rate-summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(baseline), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
