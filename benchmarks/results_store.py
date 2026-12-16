"""Shared CSV persistence for paper runs; read historical JSONL without rewriting it."""
import csv
import fcntl
import json
import os
from pathlib import Path

FIELDS = ('dataset', 'model', 'solver', 'width', 'depth', 'seed', 'epochs',
          'batch_size', 'learning_rate', 'dd_epsilon', 'dd_directions', 'train_size',
          'test_size', 'device', 'paper_legacy', 'training_code_sha256', 'status',
          'completed_epochs', 'test_accuracy_percent', 'test_r2', 'cache_regression_data', 'initialization', 'init_std')
INTS = {'width', 'depth', 'seed', 'epochs', 'batch_size', 'dd_directions',
        'train_size', 'test_size', 'completed_epochs'}
FLOATS = {'learning_rate', 'dd_epsilon', 'test_accuracy_percent', 'test_r2', 'init_std'}
BOOLS = {'paper_legacy', 'cache_regression_data'}


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return
    if path.suffix == '.jsonl':
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row
            except ValueError:
                continue
        return
    with path.open(newline='') as stream:
        for raw in csv.DictReader(stream):
            try:
                if None in raw or any(value is None for value in raw.values()):
                    continue
                row = {}
                for name, value in raw.items():
                    if value == '':
                        continue
                    if name in INTS:
                        value = int(value)
                    elif name in FLOATS:
                        value = float(value)
                    elif name in BOOLS:
                        if value not in ('True', 'False'):
                            raise ValueError('Invalid boolean')
                        value = value == 'True'
                    row[name] = value
                yield row
            except (ValueError, TypeError):
                continue


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+', newline='') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        header = next(csv.reader(stream), None)
        if header is not None and header != list(FIELDS):
            raise ValueError('CSV schema changed: resume with the sweep runner to migrate this CSV before appending.')
        stream.seek(0, os.SEEK_END)
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore')
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def save_rows(path, rows):
    path = Path(path)
    # Preserve earlier CSV rows even when a newer code version cannot reuse them.
    combined = []
    seen = set()
    for row in [*read_rows(path), *rows]:
        key = tuple(row.get(name) for name in FIELDS)
        if key not in seen:
            seen.add(key)
            combined.append(row)
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(combined)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)
