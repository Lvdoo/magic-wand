#!/usr/bin/env python
"""Importe les jeux de donnees externes dans le dataset canonique du projet.

Le pipeline d'entrainement (``ml_project/data_loading.py``) lit les CSV a la
racine de ``data_acquisition/data`` et attend :

- un fichier par repetition, nomme ``<personne>_<classe>_<nnn>.csv`` ;
- 200 lignes (2 s a 100 Hz) ;
- 6 colonnes ``ax_z, ay_z, az_z, gx_z, gy_z, gz_z`` (z-score par fichier) ;
- une classe parmi ``bruit, cercle, eclair, expe, huit, triangle``.

Ce script convertit les dossiers ``aude/``, ``charlotte/``, ``jolann/``,
``mahel/``, ``oscar/``, ``paco/``, ``romain/`` et ``valentin/`` vers ce format.
Il ne touche pas aux fichiers ``ludovic_*`` deja presents.

Choix appliques :

- 300 Hz -> 100 Hz par moyenne de groupes de 3 echantillons (aude) ;
- donnees brutes ramenees a +-2 g / +-250 deg/s (plages du firmware live) ;
- z-score par fichier, comme l'interface d'acquisition et le firmware ;
- orientation harmonisee : rotation fixe pour Charlotte (Y vers le haut),
  alignement de la gravite initiale sur +Z pour Oscar et Mahel ;
- seules les acquisitions *reelles* sont importees quand les metadonnees
  permettent de distinguer reel et synthetique (romain, oscar, mahel,
  valentin). Maxime est exclu : pas de metadonnees de provenance.

Usage :
    python ml_project/import_external_data.py
    python ml_project/import_external_data.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data_acquisition" / "data"
CANON_HEADER = ["ax_z", "ay_z", "az_z", "gx_z", "gy_z", "gz_z"]
CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
TARGET_LEN = 200
ACCEL_CLIP = 2.0
GYRO_CLIP = 250.0
MANIFEST = DATA_ROOT / "imported_external.json"

AXIS_NAMES = {
    "ax": ["ax_z", "ax", "ax_g"],
    "ay": ["ay_z", "ay", "ay_g"],
    "az": ["az_z", "az", "az_g"],
    "gx": ["gx_z", "gx", "gx_dps"],
    "gy": ["gy_z", "gy", "gy_dps"],
    "gz": ["gz_z", "gz", "gz_dps"],
}


# ---------------------------------------------------------------------------
# Lecture / ecriture CSV
# ---------------------------------------------------------------------------
def _read_rows(path: Path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.reader(f))


def load_axes(path: Path) -> np.ndarray:
    """Lit les 6 axes d'un CSV, quel que soit son en-tete."""
    rows = _read_rows(path)
    if not rows:
        raise ValueError("fichier vide")
    header = [h.strip() for h in rows[0]]
    indices = []
    for axis in ("ax", "ay", "az", "gx", "gy", "gz"):
        idx = next((header.index(name) for name in AXIS_NAMES[axis] if name in header), None)
        if idx is None:
            raise ValueError(f"colonne {axis} introuvable dans {path.name} ({header})")
        indices.append(idx)

    body = [row for row in rows[1:] if row and len(row) > max(indices)]
    data = np.array([[float(row[i]) for i in indices] for row in body], dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 6 or len(data) == 0:
        raise ValueError(f"donnees invalides dans {path.name}")
    return data


def resample_100hz(data: np.ndarray) -> np.ndarray:
    """Ramene une repetition a 200 echantillons (100 Hz sur 2 s)."""
    n = len(data)
    if n == TARGET_LEN:
        return data
    if n % 3 == 0 and n // 3 == TARGET_LEN:
        # 300 Hz -> 100 Hz : moyenne de chaque groupe de 3 (filtre passe-bas).
        return data.reshape(TARGET_LEN, 3, 6).mean(axis=1)
    # 198/199 lignes (paco/romain) ou autre longueur : interpolation lineaire.
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, TARGET_LEN)
    return np.column_stack([np.interp(dst, src, data[:, i]) for i in range(6)])


def clip_live_ranges(data: np.ndarray) -> np.ndarray:
    """Ecrête aux plages du firmware live (+-2 g / +-250 deg/s)."""
    out = data.copy()
    out[:, :3] = np.clip(out[:, :3], -ACCEL_CLIP, ACCEL_CLIP)
    out[:, 3:] = np.clip(out[:, 3:], -GYRO_CLIP, GYRO_CLIP)
    return out


def zscore_per_file(data: np.ndarray) -> np.ndarray:
    mean = data.mean(axis=0)
    std = data.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return (data - mean) / std


def write_canonical(path: Path, data: np.ndarray) -> None:
    if data.shape != (TARGET_LEN, 6):
        raise ValueError(f"forme inattendue {data.shape} pour {path.name}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CANON_HEADER)
        for row in data:
            writer.writerow([f"{value:.6f}" for value in row])


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------
def rotation_from_to(source: np.ndarray, target: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Rotation minimale qui amene le vecteur ``source`` sur ``target``."""
    a = source / np.linalg.norm(source)
    b = target / np.linalg.norm(target)
    v = np.cross(a, b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    s = np.linalg.norm(v)
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        # 180 degres : choisir un axe perpendiculaire quelconque.
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis = axis / np.linalg.norm(axis)
        return _rodrigues(axis, math.pi)
    axis = v / s
    return _rodrigues(axis, math.acos(c))


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


ROT_X90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def apply_rotation(data: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    out = data.copy()
    out[:, :3] = out[:, :3] @ rotation.T
    out[:, 3:] = out[:, 3:] @ rotation.T
    return out


# ---------------------------------------------------------------------------
# Metadonnees de provenance / normalisation
# ---------------------------------------------------------------------------
def provenance_set(path: Path, column: str, value: str, file_column: str) -> set[str]:
    """Renvoie les chemins relatifs (avec /) dont la colonne vaut ``value``."""
    result = set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get(column, "").strip().lower() == value:
                result.add(row[file_column].strip().replace("\\", "/"))
    return result


def load_global_stats(json_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)
    mean = np.array([payload["mean"][axis] for axis in ("ax", "ay", "az", "gx", "gy", "gz")])
    std = np.array([payload["std"][axis] for axis in ("ax", "ay", "az", "gx", "gy", "gz")])
    return mean, std


def load_valentin_stats(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8-sig")))
    if not rows:
        raise ValueError("normalization_stats.csv vide")
    row = rows[0]
    mean = np.array([float(row[f"moy_{axis}"]) for axis in ("ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps")])
    std = np.array([float(row[f"ect_{axis}"]) for axis in ("ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps")])
    return mean, std


def load_mahel_stats(csv_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Stats par fichier : {chemin relatif: (mean(6), std(6))}."""
    by_file: dict[str, dict[str, tuple[float, float]]] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["file"].strip().replace("\\", "/")
            by_file.setdefault(key, {})[row["axis"].strip()] = (float(row["mean"]), float(row["std"]))
    stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, axes in by_file.items():
        mean = np.array([axes[axis][0] for axis in ("ax", "ay", "az", "gx", "gy", "gz")])
        std = np.array([axes[axis][1] for axis in ("ax", "ay", "az", "gx", "gy", "gz")])
        stats[key] = (mean, std)
    return stats


# ---------------------------------------------------------------------------
# Description des sources
# ---------------------------------------------------------------------------
@dataclass
class Source:
    person: str
    base: Path
    normalization: str  # raw | global | per_file_stats | already_zscore
    orientation: str  # identity | rot_x90 | align
    provenance: str | None = None  # romain | oscar | mahel | valentin
    clip: bool = True
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    per_file_stats: dict[str, tuple[np.ndarray, np.ndarray]] | None = None


def build_sources() -> list[Source]:
    paco_norm = load_global_stats(DATA_ROOT / "paco" / "normalized" / "normalization.json")
    valentin_norm = load_valentin_stats(DATA_ROOT / "valentin" / "normalization_stats.csv")
    mahel_stats = load_mahel_stats(DATA_ROOT / "mahel" / "normalization_stats.csv")
    return [
        Source("jolann", DATA_ROOT / "jolann", "already_zscore", "identity", clip=False),
        Source("charlotte", DATA_ROOT / "charlotte", "raw", "rot_x90"),
        Source("paco", DATA_ROOT / "paco" / "100hz" / "classes", "raw", "identity"),
        Source("romain", DATA_ROOT / "romain" / "100hz" / "classes", "raw", "identity", provenance="romain"),
        Source(
            "oscar",
            DATA_ROOT / "oscar" / "classes",
            "global",
            "align",
            provenance="oscar",
            mean=paco_norm[0],
            std=paco_norm[1],
        ),
        Source(
            "mahel",
            DATA_ROOT / "mahel",
            "per_file_stats",
            "align",
            provenance="mahel",
            per_file_stats=mahel_stats,
        ),
        Source(
            "valentin",
            DATA_ROOT / "valentin",
            "global",
            "identity",
            provenance="valentin",
            mean=valentin_norm[0],
            std=valentin_norm[1],
        ),
        Source("aude", DATA_ROOT / "aude" / "classes", "raw", "identity"),
    ]


def class_from_filename(path: Path) -> str | None:
    for token in path.stem.split("_"):
        if token in CLASSES:
            return token
    return None


def class_from_parent(path: Path) -> str | None:
    name = path.parent.name
    return name if name in CLASSES else None


def iter_source_files(source: Source) -> Iterable[tuple[Path, str]]:
    """Parcourt les CSV de la source et renvoie (chemin, classe)."""
    if source.person == "jolann":
        # Fichiers plats : jolann_<classe>_<nnn>.csv
        for path in sorted(source.base.glob("*.csv")):
            cls = class_from_filename(path)
            if cls:
                yield path, cls
        return
    for cls in CLASSES:
        folder = source.base / cls
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.csv")):
            yield path, cls


def provenance_for(source: Source) -> set[str]:
    if source.provenance == "romain":
        return provenance_set(
            DATA_ROOT / "romain" / "classes" / "correspondance.csv", "origine", "reel", "fichier"
        )
    if source.provenance == "oscar":
        return provenance_set(
            DATA_ROOT / "oscar" / "classes" / "correspondance.csv", "origine", "reel", "fichier"
        )
    if source.provenance == "mahel":
        return provenance_set(
            DATA_ROOT / "mahel" / "metadata.csv", "source_type", "real", "file"
        )
    if source.provenance == "valentin":
        return provenance_set(
            DATA_ROOT / "valentin" / "metadata.csv", "type", "reel", "fichier"
        )
    return set()


def relative_key(source: Source, path: Path) -> str:
    return path.relative_to(source.base).as_posix()


def to_raw(source: Source, path: Path, data: np.ndarray) -> np.ndarray:
    if source.normalization == "raw":
        return data
    if source.normalization == "already_zscore":
        return data
    if source.normalization == "global":
        assert source.mean is not None and source.std is not None
        return data * source.std + source.mean
    if source.normalization == "per_file_stats":
        assert source.per_file_stats is not None
        key = relative_key(source, path)
        if key not in source.per_file_stats:
            raise ValueError(f"stats introuvables pour {key}")
        mean, std = source.per_file_stats[key]
        return data * std + mean
    raise ValueError(f"normalisation inconnue: {source.normalization}")


def prepare(source: Source, path: Path) -> np.ndarray:
    data = load_axes(path)
    data = to_raw(source, path, data)
    data = resample_100hz(data)
    if source.clip:
        data = clip_live_ranges(data)
    return data


def compute_alignment(source: Source, files: list[tuple[Path, str]]) -> tuple[np.ndarray, str]:
    """Rotation commune a la source, a partir de la gravite initiale mediane."""
    vectors = []
    for path, cls in files:
        if cls == "bruit":
            continue
        try:
            data = prepare(source, path)
        except Exception:
            continue
        g = data[:30].mean(axis=0)[:3]
        norm = np.linalg.norm(g)
        if norm > 0.3:  # au moins 0.3 g : signe d'une gravite exploitable
            vectors.append(g / norm)
    if not vectors:
        return np.eye(3), "identite (gravite non exploitable)"
    median = np.median(np.array(vectors), axis=0)
    rotation = rotation_from_to(median)
    angle = math.degrees(math.acos(float(np.clip(median[2], -1.0, 1.0))))
    return rotation, f"alignee ({angle:.0f} deg)"


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------
def remove_previous_outputs() -> None:
    if not MANIFEST.exists():
        return
    try:
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    for entry in payload.get("files", []):
        path = DATA_ROOT / entry["output"]
        if path.exists():
            path.unlink()


def import_all(dry_run: bool = False) -> dict:
    sources = build_sources()
    if not dry_run:
        remove_previous_outputs()

    manifest_files = []
    summary: dict[str, dict[str, int]] = {}
    errors = []
    skipped = {}

    for source in sources:
        files = list(iter_source_files(source))
        if source.provenance:
            allowed = provenance_for(source)
            files = [(p, cls) for p, cls in files if relative_key(source, p) in allowed]
            skipped[source.person] = "synthetiques exclus via metadonnees"

        rotation = np.eye(3)
        rotation_note = "identite"
        if source.orientation == "rot_x90":
            rotation, rotation_note = ROT_X90, "rotation X +90 deg"
        elif source.orientation == "align":
            rotation, rotation_note = compute_alignment(source, files)

        counters: dict[str, int] = {}
        for path, cls in files:
            try:
                data = prepare(source, path)
                data = apply_rotation(data, rotation)
                data = zscore_per_file(data)
                index = counters.get(cls, 0) + 1
                counters[cls] = index
                output = f"{source.person}_{cls}_{index:03d}.csv"
                if not dry_run:
                    write_canonical(DATA_ROOT / output, data)
                manifest_files.append(
                    {
                        "output": output,
                        "person": source.person,
                        "class": cls,
                        "source": relative_key(source, path),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{source.person}: {path.name}: {exc}")

        summary[source.person] = counters
        print(
            f"{source.person:<10} {sum(counters.values()):4d} fichiers  "
            f"{dict(sorted(counters.items()))}  orientation={rotation_note}"
        )

    if errors:
        print("\nErreurs :")
        for error in errors[:20]:
            print("  -", error)
        if len(errors) > 20:
            print(f"  ... {len(errors) - 20} autres")

    total = sum(sum(counts.values()) for counts in summary.values())
    print(f"\nTotal importe : {total} fichiers")
    for person, reason in skipped.items():
        print(f"  {person}: {reason}")

    if not dry_run:
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "note": "Fichiers derives generes par ml_project/import_external_data.py",
            "total": total,
            "sources": summary,
            "files": manifest_files,
        }
        MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Manifeste : {MANIFEST}")

    return {"total": total, "summary": summary, "errors": errors}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Importe les jeux externes au format canonique.")
    parser.add_argument("--dry-run", action="store_true", help="Affiche le resultat sans ecrire.")
    args = parser.parse_args(argv)
    import_all(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
