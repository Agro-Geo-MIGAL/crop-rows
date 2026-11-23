"""Run the methods on one image, and on a directory of images."""

from __future__ import annotations

import csv
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from crop_rows.alignment import align_mask, map_points
from crop_rows.config import ImageParams, RunPlan
from crop_rows.fs_retry import retry_fs, unlink_quiet
from crop_rows.lines import consensus_profile, extract_lines, local_maxima
from crop_rows.meter import ProcessGroupMeter, RunMeter
from crop_rows.progress import Progress, ProgressScreen
from crop_rows.periodic import periodic_consensus
from crop_rows.projective import regularize_lines
from crop_rows.quality import accepted_rate, assess
from crop_rows.soil_mask import StageError, soil_mask
from crop_rows.visualize import (
    line_points,
    rotated_rgb,
    save_lines_overlay,
    save_mask,
    save_mask_overlay,
    save_profile,
    save_vote,
)


def run_plan(plan: RunPlan) -> list[dict]:
    plan.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(plan.output_dir / "config.json", plan.resolved)
    names = folder_names([path for path, _params in plan.images])
    tasks = []
    for (path, params), folder in zip(plan.images, names):
        tasks.append({
            "path": str(path),
            "out_dir": str(plan.output_dir / folder),
            "params": params.to_dict(),
        })
    watched = [(Path(task["path"]).name, Path(task["out_dir"]) / "progress.json") for task in tasks]
    screen = ProgressScreen(watched)
    screen.start()
    try:
        simultaneous = None
        if plan.jobs == 1 or len(tasks) == 1:
            results = []
            for task in tasks:
                results.append(process_one(task))
                _write_run_info(plan, results, None)
        else:
            results = []
            with ProcessPoolExecutor(max_workers=plan.jobs) as pool:
                futures = [pool.submit(process_one, task) for task in tasks]
                group = ProcessGroupMeter(lambda: list(pool._processes))
                for future in as_completed(futures):
                    results.append(future.result())
                    _write_run_info(plan, results, None)
                simultaneous = group.finish()
            results.sort(key=lambda item: item["image"])
        _write_summary(plan.output_dir / "summary.csv", results)
        _write_run_info(plan, results, simultaneous)
        return results
    finally:
        screen.stop()
        for _image, progress_path in watched:
            # Cleanup must not crash a finished run when the NAS blips.
            unlink_quiet(progress_path, missing_ok=True)
            unlink_quiet(
                progress_path.with_name(progress_path.name + ".tmp"),
                missing_ok=True,
            )


STAGE_ORDER = (
    "load",
    "soil_mask",
    "global_alignment",
    "periodic_fit",
    "line_extraction",
    "projective",
    "quality",
    "final",
)


def process_one(task: dict) -> dict:
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        return run_image(Path(task["path"]), ImageParams(**task["params"]), out_dir)
    except Exception as exc:  # noqa: BLE001 - one image must not stop the batch
        summary = _blank_summary(Path(task["path"]).name, str(exc))
        Progress(out_dir / "progress.json", summary["image"], len(STAGE_ORDER)).fail(str(exc))
        _write_json(out_dir / "error.json", {"error": str(exc), "traceback": traceback.format_exc()})
        _keep_saved_times(out_dir, summary)
        _write_json(out_dir / "summary.json", summary)
        return summary


def run_image(path: Path, params: ImageParams, out_dir: Path) -> dict:
    summary, completed = _resume_state(path, params, out_dir)
    progress = Progress(out_dir / "progress.json", path.name, len(STAGE_ORDER))
    stored = _read_json(out_dir / "summary.json")
    if "final" in completed and stored and stored.get("stages", {}).get("final", {}).get("completed"):
        progress.mark_done(stored.get("S_M"), stored.get("runtime_s"))
        return stored

    meter = RunMeter(summary.get("stages") or {})
    rgb = None
    mask = None
    rotated = None
    align_info = None
    display = None
    consensus = None
    lambda_bar = summary.get("lambda_bar")
    detected = None
    regularized = None
    projective_info = None
    try:
        if "load" not in completed:
            _show_stage(progress, "load")
            meter.stage("load")
            rgb = read_rgb(path)
            summary["height"], summary["width"] = int(rgb.shape[0]), int(rgb.shape[1])
            _commit(out_dir, summary, meter)
        else:
            rgb = read_rgb(path)
            summary["height"], summary["width"] = int(rgb.shape[0]), int(rgb.shape[1])

        if "soil_mask" not in completed:
            _show_stage(progress, "soil_mask")
            meter.stage("soil_mask")
            mask, soil_info = soil_mask(rgb, params)
            _save_soil(out_dir, rgb, mask, soil_info)
            _commit(out_dir, summary, meter)
        else:
            mask = _load_array(out_dir / "01_soil_mask" / "mask.npy")

        if "global_alignment" not in completed:
            _show_stage(progress, "global_alignment")
            meter.stage("global_alignment")
            rotated, align_info = align_mask(mask, params, on_step=progress.step)
            profile = align_info.pop("profile")
            summary["theta_rad"] = align_info["theta_rad"]
            display = rotated_rgb(rgb, align_info["theta_rad"])
            _save_alignment(out_dir, rotated, display, profile, align_info)
            _commit(out_dir, summary, meter)
        else:
            rotated = _load_array(out_dir / "02_global_alignment" / "rotated_mask.npy")
            display = _load_array(out_dir / "02_global_alignment" / "rotated_rgb.npy")
            align_info = _read_json(out_dir / "02_global_alignment" / "result.json")
            summary["theta_rad"] = align_info["theta_rad"]

        if "periodic_fit" not in completed:
            _show_stage(progress, "periodic_fit")
            meter.stage("periodic_fit")
            consensus, vote, periodic_info = periodic_consensus(rotated, params, on_step=progress.step)
            _save_periodic(out_dir, consensus, vote, periodic_info)
            lambda_bar = periodic_info["lambda_bar"]
            summary["lambda_bar"] = lambda_bar
            _commit(out_dir, summary, meter)
        else:
            consensus = _load_array(out_dir / "03_periodic_fit" / "consensus.npy")
            lambda_bar = _read_json(out_dir / "03_periodic_fit" / "result.json")["lambda_bar"]
            summary["lambda_bar"] = lambda_bar

        if "line_extraction" not in completed:
            _show_stage(progress, "line_extraction")
            meter.stage("line_extraction")
            detected = extract_lines(consensus, lambda_bar, params)
            _save_detected(out_dir, display, consensus, detected)
            _commit(out_dir, summary, meter)
        else:
            detected = _read_json(out_dir / "04_line_extraction" / "lines.json")

        if "projective" not in completed:
            _show_stage(progress, "projective")
            meter.stage("projective")
            regularized, projective_info = regularize_lines(detected, rgb.shape[0], rgb.shape[1])
            _save_projective(out_dir, rgb, regularized, projective_info, align_info["theta_rad"])
            _commit(out_dir, summary, meter)
        else:
            regularized = _read_json(out_dir / "05_projective" / "lines.json")
            projective_info = _read_json(out_dir / "05_projective" / "result.json")

        if "quality" not in completed:
            _show_stage(progress, "quality")
            meter.stage("quality")
            quality = assess(
                rotated,
                regularized,
                lambda_bar,
                params.tau,
                align_info["theta_rad"],
                params.annotations,
            )
            _save_quality(out_dir, rgb, regularized, quality, align_info["theta_rad"])
            summary["S_M"] = quality["S_M"]
            summary["S_tag"] = quality["S_tag"]
            summary["accepted"] = quality["accepted"]
            summary["n_rows"] = len(regularized)
            summary["n_detected"] = len(detected)
            summary["error"] = quality["error"]
            _commit(out_dir, summary, meter)

        if "final" not in completed:
            _show_stage(progress, "final")
            meter.stage("final")
            _save_final(out_dir, rgb, regularized, align_info["theta_rad"], summary, projective_info)
            _commit(out_dir, summary, meter)
        progress.mark_done(summary.get("S_M"), summary.get("runtime_s"))
    except StageError as exc:
        summary["accepted"] = 0
        summary["error"] = str(exc)
        progress.fail(str(exc))
        _write_json(out_dir / "error.json", {"error": str(exc)})
        _keep_saved_times(out_dir, summary)
        _write_json(out_dir / "summary.json", summary)
    finally:
        meter.stop()
    return summary


def _show_stage(progress: Progress, name: str) -> None:
    progress.begin(name, STAGE_ORDER.index(name) + 1)


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode not in ("RGB", "RGBA"):
            raise StageError(f"Expected an RGB image, got mode {image.mode}.")
        rgb = np.array(image.convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise StageError("Expected an RGB image.")
    return rgb


def folder_names(paths: list[Path]) -> list[str]:
    stems = [path.stem for path in paths]
    names = []
    for path, stem in zip(paths, stems):
        if stems.count(stem) == 1:
            names.append(stem)
        else:
            names.append(path.name.replace(".", "_"))
    return names


def _save_soil(out_dir, rgb, mask, info) -> None:
    stage = out_dir / "01_soil_mask"
    stage.mkdir(parents=True, exist_ok=True)
    _save_array(stage / "mask.npy", mask)
    save_mask(stage / "mask.png", mask)
    save_mask_overlay(stage / "overlay.png", rgb, mask)
    _write_json(stage / "result.json", info)


def _save_alignment(out_dir, rotated, display, profile, info) -> None:
    stage = out_dir / "02_global_alignment"
    stage.mkdir(parents=True, exist_ok=True)
    _save_array(stage / "rotated_mask.npy", rotated)
    _save_array(stage / "rotated_rgb.npy", display)
    save_mask(stage / "rotated_mask.png", rotated)
    save_profile(stage / "profile.png", profile)
    _write_json(stage / "result.json", info)


def _save_periodic(out_dir, consensus, vote, info) -> None:
    stage = out_dir / "03_periodic_fit"
    stage.mkdir(parents=True, exist_ok=True)
    _save_array(stage / "consensus.npy", consensus)
    save_mask(stage / "consensus.png", consensus)
    save_vote(stage / "vote.png", vote)
    fields = ["tile_y", "tile_x", "kept", "theta_rad", "lambda_t", "phi", "w", "r", "omega"]
    _write_csv(stage / "tiles.csv", info["tiles"], fields)
    public = {key: value for key, value in info.items() if key != "tiles"}
    _write_json(stage / "result.json", public)


def _save_detected(out_dir, display, consensus, lines) -> None:
    stage = out_dir / "04_line_extraction"
    stage.mkdir(parents=True, exist_ok=True)
    save_lines_overlay(stage / "overlay.png", display, lines)
    _write_json(stage / "lines.json", lines)
    _write_csv(stage / "lines.csv", lines, ["index", "x_c", "tan_theta", "peak", "y_c"])
    profile = consensus_profile(consensus)
    _write_json(stage / "result.json", {
        "n_lines": len(lines),
        "n_peaks": len(local_maxima(profile)),
    })


def _save_projective(out_dir, rgb, lines, info, angle_rad) -> None:
    stage = out_dir / "05_projective"
    stage.mkdir(parents=True, exist_ok=True)
    save_lines_overlay(stage / "overlay.png", rgb, lines, angle_rad=angle_rad)
    _write_json(stage / "lines.json", lines)
    _write_csv(
        stage / "lines.csv",
        lines,
        ["index", "x_c", "tan_theta", "y_c", "reconstructed"],
    )
    _write_json(stage / "result.json", {**info, "n_lines": len(lines)})


def _save_quality(out_dir, rgb, lines, quality, angle_rad) -> None:
    stage = out_dir / "06_quality"
    stage.mkdir(parents=True, exist_ok=True)
    run_xy = quality.pop("_run_xy", None)
    save_lines_overlay(stage / "overlay.png", rgb, lines, angle_rad=angle_rad, run_centers=run_xy)
    _write_json(stage / "result.json", quality)


def _save_final(out_dir, rgb, lines, angle_rad, summary, projective_info) -> None:
    stage = out_dir / "final"
    stage.mkdir(parents=True, exist_ok=True)
    save_lines_overlay(stage / "overlay.png", rgb, lines, angle_rad=angle_rad)
    _write_csv(
        stage / "rows_rotated.csv",
        lines,
        ["index", "x_c", "tan_theta", "y_c", "reconstructed"],
    )
    original = [_original_row(line, rgb.shape, angle_rad) for line in lines]
    _write_csv(
        stage / "rows_original.csv",
        original,
        ["index", "x1", "y1", "x2", "y2", "reconstructed"],
    )
    _write_json(stage / "summary.json", {**summary, "projective": projective_info})


def _original_row(line, shape, angle_rad) -> dict:
    height, width = shape[:2]
    xs, ys = line_points(line, height, width)
    row = {
        "index": line["index"],
        "x1": None,
        "y1": None,
        "x2": None,
        "y2": None,
        "reconstructed": line["reconstructed"],
    }
    if len(xs) < 2:
        return row
    mapped_x, mapped_y = map_points(
        [xs[0], xs[-1]], [ys[0], ys[-1]], angle_rad, (height, width), forward=False
    )
    row.update(x1=float(mapped_x[0]), y1=float(mapped_y[0]), x2=float(mapped_x[1]), y2=float(mapped_y[1]))
    return row


def _blank_summary(image: str, error: str | None) -> dict:
    return {
        "image": image,
        "source": None,
        "theta_rad": None,
        "lambda_bar": None,
        "n_rows": None,
        "n_detected": None,
        "S_M": None,
        "S_tag": None,
        "accepted": 0,
        "error": error,
    }


def _write_summary(path: Path, results: list[dict]) -> None:
    fields = [
        "image", "theta_rad", "lambda_bar", "n_rows", "n_detected",
        "S_M", "S_tag", "accepted", "runtime_s", "peak_rss_mib", "mean_rss_mib", "error",
    ]
    _write_csv(path, results, fields)
    rate = accepted_rate([item["accepted"] for item in results])
    _write_json(path.with_suffix(".json"), {"n_images": len(results), "accepted_rate": rate})


def _write_run_info(plan: RunPlan, results: list[dict], simultaneous: dict | None) -> None:
    previous = _read_json(plan.output_dir / "run_info.json") or {}
    payload = {
        "jobs": plan.jobs,
        "n_images_finished": len(results),
        "runtime_s": _batch_runtime(results, plan.jobs),
        "images": [_image_run_info(result) for result in results],
    }
    if plan.jobs > 1:
        payload.update(_simultaneous_memory(previous, simultaneous))
    _write_json(plan.output_dir / "run_info.json", payload)


def _batch_runtime(results: list[dict], jobs: int) -> float:
    times = [float(item["runtime_s"]) for item in results if item.get("runtime_s") is not None]
    if not times:
        return 0.0
    if jobs > 1:
        return round(max(times), 3)
    return round(sum(times), 3)


def _simultaneous_memory(previous: dict, simultaneous: dict | None) -> dict:
    peak = None if simultaneous is None else simultaneous.get("simultaneous_peak_rss_mib")
    mean = None if simultaneous is None else simultaneous.get("simultaneous_mean_rss_mib")
    old_peak = previous.get("simultaneous_peak_rss_mib")
    if old_peak is not None and (peak is None or old_peak > peak):
        peak = old_peak
        if mean is None:
            mean = previous.get("simultaneous_mean_rss_mib")
    if peak is None and mean is None:
        return {}
    return {
        "simultaneous_peak_rss_mib": peak,
        "simultaneous_mean_rss_mib": mean,
    }


def _image_run_info(summary: dict) -> dict:
    stages = summary.get("stages")
    return {
        "image": summary.get("image"),
        "width": summary.get("width"),
        "height": summary.get("height"),
        "lambda0": summary.get("lambda0"),
        "runtime_s": summary.get("runtime_s"),
        "peak_rss_mib": summary.get("peak_rss_mib"),
        "mean_rss_mib": summary.get("mean_rss_mib"),
        "sample_interval_s": summary.get("sample_interval_s"),
        "next_stage": _next_stage(stages or {}),
        "stages": stages,
        "error": summary.get("error"),
    }


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    def _persist() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _csv_value(row.get(key)) for key in fields})

    retry_fs(_persist, what=f"csv {path}")


def _csv_value(value):
    value = _to_json(value)
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    return value


def _resume_state(path: Path, params: ImageParams, out_dir: Path) -> tuple[dict, set[str]]:
    summary = _blank_summary(path.name, None)
    summary["source"] = str(path)
    summary["lambda0"] = params.lambda0
    info = _read_json(out_dir / "run_info.json") or {}
    saved_lambda = info.get("lambda0")
    if saved_lambda is not None and float(saved_lambda) != float(params.lambda0):
        return summary, set()
    stages = info.get("stages") or {}
    kept = {}
    for name in STAGE_ORDER:
        record = stages.get(name) or {}
        if not record.get("completed"):
            break
        if not _stage_ready(out_dir, name, path):
            break
        kept[name] = record
    summary["stages"] = kept
    summary["width"] = info.get("width")
    summary["height"] = info.get("height")
    for key in ("runtime_s", "peak_rss_mib", "mean_rss_mib", "sample_interval_s"):
        if key in info:
            summary[key] = info[key]
    stored = _read_json(out_dir / "summary.json") or {}
    if "quality" in kept:
        for key in ("theta_rad", "lambda_bar", "S_M", "S_tag", "accepted", "n_rows", "n_detected", "error"):
            summary[key] = stored.get(key)
    elif "periodic_fit" in kept:
        summary["theta_rad"] = stored.get("theta_rad")
        summary["lambda_bar"] = stored.get("lambda_bar")
    elif "global_alignment" in kept:
        summary["theta_rad"] = stored.get("theta_rad")
    return summary, set(kept)


def _stage_ready(out_dir: Path, name: str, source: Path) -> bool:
    required = {
        "load": [source],
        "soil_mask": [out_dir / "01_soil_mask" / "mask.npy"],
        "global_alignment": [
            out_dir / "02_global_alignment" / "rotated_mask.npy",
            out_dir / "02_global_alignment" / "rotated_rgb.npy",
            out_dir / "02_global_alignment" / "result.json",
        ],
        "periodic_fit": [
            out_dir / "03_periodic_fit" / "consensus.npy",
            out_dir / "03_periodic_fit" / "result.json",
        ],
        "line_extraction": [out_dir / "04_line_extraction" / "lines.json"],
        "projective": [
            out_dir / "05_projective" / "lines.json",
            out_dir / "05_projective" / "result.json",
        ],
        "quality": [out_dir / "06_quality" / "result.json"],
        "final": [out_dir / "final" / "rows_rotated.csv", out_dir / "summary.json"],
    }
    return all(item.is_file() for item in required[name])


def _commit(out_dir: Path, summary: dict, meter: RunMeter) -> None:
    meter.close_stage()
    summary.update(meter.report())
    summary["next_stage"] = _next_stage(summary.get("stages") or {})
    _write_json(out_dir / "run_info.json", _image_run_info(summary))
    _write_json(out_dir / "summary.json", summary)


def _keep_saved_times(out_dir: Path, summary: dict) -> None:
    info = _read_json(out_dir / "run_info.json")
    if not info:
        return
    for key in ("runtime_s", "peak_rss_mib", "mean_rss_mib", "sample_interval_s", "stages", "width", "height", "lambda0"):
        if key in info:
            summary[key] = info[key]


def _next_stage(stages: dict) -> str | None:
    done = {name for name, record in stages.items() if record.get("completed")}
    for name in STAGE_ORDER:
        if name not in done:
            return name
    return None


def _save_array(path: Path, values: np.ndarray) -> None:
    payload = np.asanyarray(values)

    def _persist() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.save(handle, payload)
        temporary.replace(path)

    retry_fs(_persist, what=f"array {path}")


def _load_array(path: Path) -> np.ndarray:
    return retry_fs(lambda: np.load(path), what=f"load {path}")


def _read_json(path: Path):
    def _load():
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    return retry_fs(_load, what=f"json {path}")


def _write_json(path: Path, payload) -> None:
    text = json.dumps(_to_json(payload), indent=2) + "\n"

    def _persist() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)

    retry_fs(_persist, what=f"json {path}")


def _to_json(value):
    if isinstance(value, dict):
        return {str(key): _to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return _to_json(value.tolist())
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value
