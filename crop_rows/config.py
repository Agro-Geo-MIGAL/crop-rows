"""Config file for image parameters and run parameters."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

IMAGE_KEYS = (
    "lambda0",
    "delta",
    "sigma_factor",
    "k",
    "fft_iters",
    "period_low",
    "period_high",
    "tile_periods",
    "n_ov",
    "phase_width_factor",
    "max_width_factor",
    "vote_threshold",
    "max_gap",
    "tau",
)

IMAGE_DEFAULTS = {
    "lambda0": None,
    "delta": 1e-6,
    "sigma_factor": 0.1,
    "k": 2,
    "fft_iters": 5,
    "period_low": 0.8,
    "period_high": 1.2,
    "tile_periods": 10,
    "n_ov": 3,
    "phase_width_factor": 0.1,
    "max_width_factor": 0.2,
    "vote_threshold": 0.5,
    "max_gap": 10,
    "tau": 0.1,
}

RUN_DEFAULTS = {
    "input_dir": "images",
    "output_dir": "runs/demo",
    "jobs": 6,
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


class ConfigError(ValueError):
    """The config file is missing a required value or has an invalid one."""


@dataclass
class ImageParams:
    lambda0: float
    delta: float
    sigma_factor: float
    k: int
    fft_iters: int
    period_low: float
    period_high: float
    tile_periods: float
    n_ov: int
    phase_width_factor: float
    max_width_factor: float
    vote_threshold: float
    max_gap: int
    tau: float
    annotations: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunPlan:
    input_dir: Path
    output_dir: Path
    jobs: int
    images: list[tuple[Path, ImageParams]]
    resolved: dict


def template() -> dict:
    return {
        "run": dict(RUN_DEFAULTS),
        "image": dict(IMAGE_DEFAULTS),
        "per_image": {},
    }


def write_template(path: Path) -> None:
    path = Path(path)
    if path.exists():
        raise ConfigError(f"Config file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(template(), indent=2) + "\n", encoding="utf-8")


def load_run_plan(path: Path) -> RunPlan:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Config file is not valid JSON: {path}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Config file must contain a JSON object.")

    base = path.parent
    run = _section(raw, "run", RUN_DEFAULTS)
    image = _section(raw, "image", IMAGE_DEFAULTS)
    per_image = raw.get("per_image", {})
    if per_image is None:
        per_image = {}
    if not isinstance(per_image, dict):
        raise ConfigError('"per_image" must be an object keyed by file name.')

    input_dir = _resolve(base, run.get("input_dir", RUN_DEFAULTS["input_dir"]))
    output_dir = _resolve(base, run.get("output_dir", RUN_DEFAULTS["output_dir"]))
    jobs = _positive_int(run.get("jobs", RUN_DEFAULTS["jobs"]), "run.jobs")
    if not input_dir.is_dir():
        raise ConfigError(f"Input directory not found: {input_dir}")

    paths = discover_images(input_dir)
    if not paths:
        raise ConfigError(f"No images found in {input_dir}")

    known = {p.name for p in paths}
    unknown = sorted(set(per_image) - known)
    if unknown:
        names = ", ".join(unknown)
        raise ConfigError(f"per_image names do not match files in the input directory: {names}")

    images: list[tuple[Path, ImageParams]] = []
    resolved_images = {}
    for image_path in paths:
        override = per_image.get(image_path.name, {})
        if not isinstance(override, dict):
            raise ConfigError(f"per_image['{image_path.name}'] must be an object.")
        params = _image_params(image, override, image_path.name, base)
        images.append((image_path, params))
        resolved_images[image_path.name] = params.to_dict()

    resolved = {
        "run": {
            "input_dir": str(input_dir),
            "output_dir": str(output_dir),
            "jobs": jobs,
        },
        "images": resolved_images,
    }
    return RunPlan(input_dir, output_dir, jobs, images, resolved)


def discover_images(input_dir: Path) -> list[Path]:
    paths = [
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(paths, key=lambda p: p.name)


def _section(raw: dict, name: str, defaults: dict) -> dict:
    value = raw.get(name, {})
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ConfigError(f'"{name}" must be a JSON object.')
    merged = dict(defaults)
    unknown = sorted(set(value) - set(defaults))
    if unknown:
        keys = ", ".join(unknown)
        raise ConfigError(f'Unknown {name} keys: {keys}')
    merged.update(value)
    return merged


def _image_params(shared: dict, override: dict, name: str, base: Path) -> ImageParams:
    values = dict(shared)
    annotations = override.get("annotations")
    extra = dict(override)
    extra.pop("annotations", None)
    unknown = sorted(set(extra) - set(IMAGE_KEYS))
    if unknown:
        keys = ", ".join(unknown)
        raise ConfigError(f"Unknown per_image keys for {name}: {keys}")
    values.update(extra)
    if values.get("lambda0") is None:
        raise ConfigError(
            f"lambda0 is required. Set image.lambda0 or per_image['{name}'].lambda0."
        )
    lambda0 = _positive_float(values["lambda0"], f"lambda0 for {name}")
    period_low = _positive_float(values["period_low"], "period_low")
    period_high = _positive_float(values["period_high"], "period_high")
    if period_low >= period_high:
        raise ConfigError("period_low must be smaller than period_high.")
    vote = float(values["vote_threshold"])
    if not 0.0 <= vote <= 1.0:
        raise ConfigError("vote_threshold must be between 0 and 1.")
    annotation_path = None
    if annotations not in (None, ""):
        annotation_path = str(_resolve(base, annotations))
        if not Path(annotation_path).is_file():
            raise ConfigError(f"Annotation file not found for {name}: {annotation_path}")
    return ImageParams(
        lambda0=lambda0,
        delta=_positive_float(values["delta"], "delta"),
        sigma_factor=_positive_float(values["sigma_factor"], "sigma_factor"),
        k=_positive_int(values["k"], "k"),
        fft_iters=_positive_int(values["fft_iters"], "fft_iters"),
        period_low=period_low,
        period_high=period_high,
        tile_periods=_positive_float(values["tile_periods"], "tile_periods"),
        n_ov=_positive_int(values["n_ov"], "n_ov"),
        phase_width_factor=_nonnegative_float(values["phase_width_factor"], "phase_width_factor"),
        max_width_factor=_nonnegative_float(values["max_width_factor"], "max_width_factor"),
        vote_threshold=vote,
        max_gap=_positive_int(values["max_gap"], "max_gap"),
        tau=_positive_float(values["tau"], "tau"),
        annotations=annotation_path,
    )


def _resolve(base: Path, value) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _positive_float(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a positive number.") from exc
    if not number > 0:
        raise ConfigError(f"{label} must be a positive number.")
    return number


def _nonnegative_float(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a non-negative number.") from exc
    if number < 0:
        raise ConfigError(f"{label} must be a non-negative number.")
    return number


def _positive_int(value, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be a positive integer.") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ConfigError(f"{label} must be a positive integer.")
    if number < 1:
        raise ConfigError(f"{label} must be a positive integer.")
    return number
