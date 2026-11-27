import hashlib
import io
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

UCI_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DATA_ROOT = Path("UCI HAR Dataset")
DEFAULT_ARCHIVE = Path("data") / "uci-har.zip"
LABELS = ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING")
AXES = ("x", "y", "z")
FEATURES_PER_SENSOR = 12
COLUMNS_PER_WINDOW = 128


@dataclass(frozen=True)
class Split:
    acc: np.ndarray
    gyro: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray

    @property
    def concat(self):
        return np.column_stack((self.acc, self.gyro))


@contextmanager
def open_dataset(source):
    """Open official nested ZIP, inner ZIP, or an extracted dataset directory."""
    if source.is_dir():
        if (source / DATA_ROOT).is_dir():
            source = source / DATA_ROOT

        def read(name):
            return (source / name).open("rb")

        yield read
        return

    with ZipFile(source) as archive:
        inner = next((name for name in archive.namelist() if Path(name).name == "UCI HAR Dataset.zip"), None)
        if inner is None:
            yield archive_reader(archive)
        else:
            with ZipFile(io.BytesIO(archive.read(inner))) as dataset:
                yield archive_reader(dataset)


def archive_reader(archive):
    files = set(archive.namelist())
    prefix = str(DATA_ROOT) + "/" if f"{DATA_ROOT}/train/y_train.txt" in files else ""

    def read(name):
        return archive.open(prefix + name)

    return read


def load_split(read, split, expected_size, expected_subjects):
    def read_array(relative_path, dtype=float):
        with read(f"{split}/{relative_path}.txt") as stream:
            return np.loadtxt(stream, dtype=dtype)

    def features(sensor):
        columns = []
        for axis in AXES:
            values = read_array(f"Inertial Signals/{sensor}_{axis}_{split}")
            if values.shape != (expected_size, COLUMNS_PER_WINDOW):
                raise ValueError(f"Unexpected shape for {split}/{sensor}/{axis}: {values.shape}")
            columns.extend(stat(values, axis=1) for stat in (np.mean, np.std, np.min, np.max))
        result = np.column_stack(columns)
        if not np.isfinite(result).all():
            raise ValueError(f"Non-finite features in {split}/{sensor}")
        return result

    labels = read_array(f"y_{split}", dtype=int)
    subjects = read_array(f"subject_{split}", dtype=int)
    if labels.shape != (expected_size,) or subjects.shape != labels.shape:
        raise ValueError(f"Unexpected label or subject count for {split}")
    if not np.array_equal(np.unique(labels), np.arange(1, len(LABELS) + 1)):
        raise ValueError(f"Unexpected class IDs for {split}")
    if len(np.unique(subjects)) != expected_subjects:
        raise ValueError(f"Unexpected subject count for {split}")
    return Split(features("total_acc"), features("body_gyro"), labels, subjects)


def load_data(source):
    with open_dataset(source) as read:
        train = load_split(read, "train", 7352, 21)
        test = load_split(read, "test", 2947, 9)
    if np.intersect1d(train.subjects, test.subjects).size:
        raise ValueError("Train and test subject IDs overlap")
    return train, test


def download_data(destination):
    if destination.exists():
        with open_dataset(destination) as read:
            with read("train/y_train.txt"), read("test/y_test.txt"):
                pass
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = None
    try:
        with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as file:
            scratch = Path(file.name)
            with urlopen(UCI_URL, timeout=60) as response:
                shutil.copyfileobj(response, file)
        with open_dataset(scratch) as read:
            with read("train/y_train.txt"), read("test/y_test.txt"):
                pass
        scratch.replace(destination)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)
    return True


def archive_sha256(source):
    if source.is_dir():
        return None
    with source.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
