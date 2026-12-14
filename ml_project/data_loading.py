"""Data loading and session-aware splitting for MPU6050 gesture datasets."""

import csv
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
from typing import List, Tuple, Dict, Optional

from .preprocessing import encode_classes_y


HEADER = ["ax_z", "ay_z", "az_z", "gx_z", "gy_z", "gz_z"]
GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]

# Racine du projet (le dossier qui contient data_acquisition/ et ml_project/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_csv_files(data_dir: Path) -> Dict[str, List[np.ndarray]]:
    """Load all CSV files from the data directory.

    Returns a dict mapping gesture class name to a list of raw data arrays.
    Each array has shape (n_timesteps, 6) for the 6 IMU axes.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    gesture_data = defaultdict(list)
    files = sorted(f for f in data_dir.glob("*.csv") if f.is_file())

    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                continue
            # Validate header
            if header != HEADER:
                # Try to skip non-standard headers
                pass

            rows = []
            for row in reader:
                if len(row) >= 6:
                    try:
                        vals = [float(x) for x in row[:6]]
                        rows.append(vals)
                    except ValueError:
                        continue

            if rows:
                data_array = np.array(rows)  # shape (n_timesteps, 6)
                # Extract gesture class from filename: ludovic_gesture_001.csv
                parts = filepath.stem.split("_")
                if len(parts) >= 2:
                    gesture = parts[1]
                    if gesture in GESTURE_CLASSES:
                        gesture_data[gesture].append(data_array)

    return dict(gesture_data)


def create_sequences(
    gesture_data: Dict[str, List[np.ndarray]],
    sequence_length: int,
    stride: int = 1,
) -> Tuple[List[np.ndarray], List[int], Dict[str, int], List[str]]:
    """Create overlapping sequences from gesture data.

    Args:
        gesture_data: Dict mapping gesture class to list of raw data arrays.
        sequence_length: Number of timesteps per sequence.
        stride: Step size between consecutive sequences (in timesteps).

    Returns:
        X: List of sequences, each shape (sequence_length, 6)
        y: List of class indices
        class_to_idx: Mapping from class name to index (ordre fixe GESTURE_CLASSES)
        groups: Identifiant de l'enregistrement source de chaque séquence
            (utilisé pour un split sans fuite de données).
    """
    X = []
    y = []
    groups = []

    # Mapping fixe : l'ordre des sorties du modèle ne dépend plus de l'ordre
    # d'itération des fichiers/dossiers.
    class_to_idx = {cls: i for i, cls in enumerate(GESTURE_CLASSES)}

    for gesture_class, recordings in gesture_data.items():
        if gesture_class not in class_to_idx:
            # Classe inconnue : on l'ignore plutôt que de décaler les indices.
            continue

        idx_class = class_to_idx[gesture_class]

        for recording_idx, recording in enumerate(recordings):
            n_timesteps = recording.shape[0]
            group = f"{gesture_class}_{recording_idx:04d}"

            if n_timesteps < sequence_length:
                # Compléter les enregistrements courts (et ne pas les perdre).
                padded = np.pad(
                    recording,
                    ((sequence_length - n_timesteps, 0), (0, 0)),
                    mode="constant",
                )
                X.append(padded)
                y.append(idx_class)
                groups.append(group)
            else:
                # Extract overlapping sequences
                for start in range(0, n_timesteps - sequence_length + 1, stride):
                    seq = recording[start : start + sequence_length]
                    X.append(seq)
                    y.append(idx_class)
                    groups.append(group)

    return X, y, class_to_idx, groups


def split_by_session(
    X: List[np.ndarray],
    y: List[int],
    groups: List[str],
    test_ratio: float = 0.2,
    validation_ratio: float = 0.1,
    random_state: int = 42,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Split data by session (recording file) rather than by individual windows.

    Toutes les fenêtres issues d'un même enregistrement vont dans le même split,
    ce qui évite la fuite de données entre train/validation/test.

    Returns:
        ((X_train, y_train), (X_val, y_val), (X_test, y_test))
    """
    X_array = np.asarray(X)
    y_array = np.asarray(y)
    groups_array = np.asarray(groups)

    if len(X_array) == 0:
        empty = np.empty((0,), dtype=np.float32)
        return (empty, empty), (empty, empty), (empty, empty)

    if len(groups_array) != len(X_array):
        raise ValueError("'groups' doit avoir la même longueur que X.")

    rng = np.random.default_rng(random_state)
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for cls in np.unique(y_array):
        cls_mask = y_array == cls
        cls_groups = np.array(sorted(set(groups_array[cls_mask].tolist())))
        rng.shuffle(cls_groups)

        n = len(cls_groups)
        if n >= 3:
            n_test = max(1, int(round(n * test_ratio)))
            n_val = max(1, int(round(n * validation_ratio)))
            # Garder au moins un enregistrement pour l'entraînement.
            while n_test + n_val >= n:
                if n_test > n_val:
                    n_test -= 1
                else:
                    n_val -= 1
        else:
            n_test = 0
            n_val = 0

        test_groups = set(cls_groups[:n_test].tolist())
        val_groups = set(cls_groups[n_test : n_test + n_val].tolist())
        train_groups = set(cls_groups[n_test + n_val :].tolist())

        for group in test_groups:
            test_idx.extend(np.where((y_array == cls) & (groups_array == group))[0].tolist())
        for group in val_groups:
            val_idx.extend(np.where((y_array == cls) & (groups_array == group))[0].tolist())
        for group in train_groups:
            train_idx.extend(np.where((y_array == cls) & (groups_array == group))[0].tolist())

    # Filet de sécurité si un split est vide (très petit dataset).
    if not val_idx and train_idx:
        val_idx.append(train_idx.pop())
    if not test_idx and train_idx:
        test_idx.append(train_idx.pop())

    train_idx = np.array(sorted(train_idx), dtype=int)
    val_idx = np.array(sorted(val_idx), dtype=int)
    test_idx = np.array(sorted(test_idx), dtype=int)

    return (
        (X_array[train_idx], y_array[train_idx]),
        (X_array[val_idx], y_array[val_idx]),
        (X_array[test_idx], y_array[test_idx]),
    )


def load_dataset(
    data_dir: str = "data_acquisition/data",
    sequence_length: int = 50,
    stride: int = 10,
    test_ratio: float = 0.2,
    validation_ratio: float = 0.1,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]]:
    """Load the full dataset and return train/val/test splits.

    Returns:
        dict with keys 'X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test',
        'class_to_idx', 'idx_to_class', 'n_classes', 'n_features'
    """
    # Résoudre le dossier de données même si le script est lancé d'un autre cwd.
    data_path = Path(data_dir)
    if not data_path.is_absolute() and not data_path.is_dir():
        candidate = PROJECT_ROOT / data_path
        if candidate.is_dir():
            data_path = candidate

    # Load raw data
    gesture_data = load_csv_files(data_path)

    # Create sequences
    X, y, class_to_idx, groups = create_sequences(gesture_data, sequence_length, stride)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    n_classes = len(class_to_idx)
    n_features = 6  # ax, ay, az, gx, gy, gz

    # y contient déjà les indices de classe (mapping fixe GESTURE_CLASSES).
    y_encoded = np.array(y, dtype=np.int64)

    # Split by session/recording (aucune fenêtre d'un même fichier dans 2 splits)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_by_session(
        X, y_encoded, groups, test_ratio, validation_ratio
    )
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    print(f"Dataset loaded:")
    print(f"  Classes: {n_classes} ({', '.join(GESTURE_CLASSES)})")
    print(f"  Features: {n_features} (accel + gyro axes)")
    print(f"  Sequence length: {sequence_length}")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val: {len(X_val)} samples")
    print(f"  Test: {len(X_test)} samples")
    print(f"  Class distribution - Train: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"  Class distribution - Val: {dict(zip(*np.unique(y_val, return_counts=True)))}")
    print(f"  Class distribution - Test: {dict(zip(*np.unique(y_test, return_counts=True)))}")

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "n_classes": n_classes,
        "n_features": n_features,
    }
