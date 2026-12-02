"""Parse CHB-MIT chbXX-summary.txt files into {edf file name: [(start_s, end_s), ...]}.

Handles both layouts seen in the dataset: 'Seizure Start Time: 2996 seconds' and, for files with several
seizures, 'Seizure 1 Start Time: 1467 seconds'.
"""
import re
from pathlib import Path

_START = re.compile(r"Seizure\s*\d*\s*Start Time:\s*(\d+)\s*seconds", re.I)
_END = re.compile(r"Seizure\s*\d*\s*End Time:\s*(\d+)\s*seconds", re.I)


def parse_summary(text):
    out = {}
    for block in re.split(r"(?=File Name:)", text):
        m = re.match(r"File Name:\s*(\S+)", block)
        if not m:
            continue
        starts, ends = [int(x) for x in _START.findall(block)], [int(x) for x in _END.findall(block)]
        if len(starts) != len(ends):
            raise ValueError(f"Unbalanced seizure start/end in {m.group(1)}")
        out[m.group(1)] = list(zip(starts, ends))
    return out


def load_subject_annotations(subject_dir):
    subject_dir = Path(subject_dir)
    f = subject_dir / f"{subject_dir.name}-summary.txt"
    return parse_summary(f.read_text(errors="ignore"))


def subject_group(subject):
    """Patient identity for splitting. Case chb21 is the same female patient as chb01, recorded 1.5 years later
    (per the dataset description; verify on PhysioNet): the 23 cases come from 22 subjects. Keeping both cases in the
    same group stops one patient leaking across train and test."""
    return "chb01" if subject == "chb21" else subject
