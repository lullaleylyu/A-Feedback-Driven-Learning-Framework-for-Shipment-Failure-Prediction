"""Output helpers for package artifacts."""
from pathlib import Path
import json
import shutil
import zipfile


def ensure_output_dirs(output_dir: str | Path) -> Path:
    out = Path(output_dir)
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, payload: dict) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)


def zip_project(project_dir: str | Path, zip_path: str | Path) -> None:
    project_dir = Path(project_dir)
    zip_path = Path(zip_path)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for full in project_dir.rglob('*'):
            if full.is_file() and full.resolve() != zip_path.resolve():
                z.write(full, full.relative_to(project_dir))


def copy_if_exists(src: str | Path, dst: str | Path) -> None:
    src, dst = Path(src), Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
