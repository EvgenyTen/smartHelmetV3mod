from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import CAMERA_IDS
from .spherical_mapping import load_camera_map

# Calibration.jpg uses the opposite longitude and starts near yaw 339 deg.
CALIB_SHIFT_PX = 1806
FISHEYE_BORDER_PX = 24
FEATHER_WIDTH_PX = 56
DETAIL_SIGMA = 9.0
REFERENCE_WIDTH = 1920
SEAM_SEARCH_WIDTH = 1080


def as_array(value):
    return value.get() if hasattr(value, "get") else np.asarray(value)


def orient_to_calibration(image: np.ndarray, shift_px: int = CALIB_SHIFT_PX) -> np.ndarray:
    """Match the longitude direction and start yaw of Calibration.jpg."""
    width = image.shape[1]
    rolled = int(round(shift_px * width / 1920.0)) % max(width, 1)
    return np.roll(cv2.flip(image, 1), rolled, axis=1)


def restore_column_from_camera(
    panorama: np.ndarray,
    camera_image: np.ndarray,
    coverage: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
) -> np.ndarray:
    """Keep a column from the camera that still shows its top."""
    gray = cv2.cvtColor(camera_image, cv2.COLOR_BGR2GRAY)
    region = np.zeros(gray.shape, bool)
    region[y0:y1, x0:x1] = True
    mask = np.zeros(gray.shape, np.uint8)
    mask[region & (coverage > 0) & (gray > 115)] = 255
    scale = max(panorama.shape[1] / float(REFERENCE_WIDTH), 1.0)
    close_w = max(9, int(round(9 * scale)) | 1)
    close_h = max(21, int(round(21 * scale)) | 1)
    dilate = max(11, int(round(11 * scale)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, close_h)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    mask[coverage == 0] = 0
    if int((mask > 0).sum()) < int(round(800 * scale * scale)):
        return panorama
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    weight = np.clip(dist / (8.0 * scale), 0.0, 1.0)[..., None]
    mixed = panorama.astype(np.float32) * (1.0 - weight) + camera_image.astype(np.float32) * weight
    return np.clip(mixed, 0, 255).astype(np.uint8)


def _resize_inverse_map(mapping: dict[str, np.ndarray], panorama_size: tuple[int, int]):
    width, height = panorama_size
    inverse_x = mapping["inverse_x"]
    inverse_y = mapping["inverse_y"]
    coverage = mapping.get("coverage", inverse_x >= 0)
    if inverse_x.shape != (height, width):
        valid = inverse_x >= 0
        inverse_x = cv2.resize(np.where(valid, inverse_x, 0), (width, height), interpolation=cv2.INTER_LINEAR)
        inverse_y = cv2.resize(np.where(valid, inverse_y, 0), (width, height), interpolation=cv2.INTER_LINEAR)
        coverage = cv2.resize(coverage.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        inverse_x = np.where(coverage, inverse_x, -1).astype(np.float32)
        inverse_y = np.where(coverage, inverse_y, -1).astype(np.float32)
    else:
        coverage = coverage > 0
    return inverse_x.astype(np.float32), inverse_y.astype(np.float32), coverage


def warp_calibrated_maps(
    images: dict[str, np.ndarray],
    maps_dir: str | Path,
    panorama_size: tuple[int, int],
    border_px: int = FISHEYE_BORDER_PX,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    maps_dir = Path(maps_dir)
    warped, masks = {}, {}
    for camera in CAMERA_IDS:
        map_path = maps_dir / f"{camera}_map.npz"
        if not map_path.exists():
            raise FileNotFoundError(f"Missing pre-calculated spherical map: {map_path}")
        mapping = load_camera_map(map_path)
        inverse_x, inverse_y, coverage = _resize_inverse_map(mapping, panorama_size)
        source = images[camera]
        height, width = source.shape[:2]
        if "meta_image_size" in mapping:
            cached_width, cached_height = (
                int(value) for value in np.asarray(mapping["meta_image_size"]).ravel()[:2]
            )
            if (cached_width, cached_height) != (width, height):
                inverse_x = inverse_x.copy()
                inverse_y = inverse_y.copy()
                valid_x = inverse_x >= 0
                valid_y = inverse_y >= 0
                inverse_x[valid_x] *= (width - 1) / max(cached_width - 1, 1)
                inverse_y[valid_y] *= (height - 1) / max(cached_height - 1, 1)
        inside = (
            coverage
            & (inverse_x >= border_px)
            & (inverse_y >= border_px)
            & (inverse_x < width - 1 - border_px)
            & (inverse_y < height - 1 - border_px)
        )
        warped[camera] = cv2.remap(source, inverse_x, inverse_y, cv2.INTER_LINEAR)
        masks[camera] = inside.astype(np.uint8) * 255
    return warped, masks


def compensate_and_find_seams(
    warped: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    adaptive_seam: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    frames = [warped[camera] for camera in CAMERA_IDS]
    coverage = [masks[camera] for camera in CAMERA_IDS]
    corners = [(0, 0)] * len(frames)
    # Block gains are estimated on a bounded grid; full 4320 maps exhaust memory.
    gain_scale = min(1.0, REFERENCE_WIDTH / float(frames[0].shape[1]))
    if gain_scale < 1.0:
        gain_frames = [cv2.resize(frame, None, fx=gain_scale, fy=gain_scale, interpolation=cv2.INTER_AREA) for frame in frames]
        gain_masks = [cv2.resize(mask, None, fx=gain_scale, fy=gain_scale, interpolation=cv2.INTER_NEAREST) for mask in coverage]
    else:
        gain_frames, gain_masks = frames, coverage
    compensator = cv2.detail_BlocksGainCompensator(32, 32)
    compensator.feed(corners, gain_frames, gain_masks)
    corrected = []
    full_size = (frames[0].shape[1], frames[0].shape[0])
    for index, image in enumerate(frames):
        if gain_scale < 1.0:
            small = gain_frames[index].copy()
            compensator.apply(index, corners[index], small, gain_masks[index])
            gain = small.astype(np.float32) / np.maximum(gain_frames[index].astype(np.float32), 1.0)
            gain = cv2.resize(gain, full_size, interpolation=cv2.INTER_LINEAR)
            frame = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            frame[coverage[index] == 0] = image[coverage[index] == 0]
        else:
            frame = image.copy()
            compensator.apply(index, corners[index], frame, coverage[index])
        corrected.append(frame)

    if adaptive_seam:
        # Search seams on a bounded grid, then lift the ownership back to the panorama.
        width = corrected[0].shape[1]
        scale = min(0.5, SEAM_SEARCH_WIDTH / float(width))
        small_frames = [cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for frame in corrected]
        small_masks = [cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) for mask in coverage]
        finder = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
        found = finder.find(
            [cv2.UMat(frame.astype(np.float32)) for frame in small_frames],
            corners,
            [cv2.UMat(mask.copy()) for mask in small_masks],
        )
        height, width = coverage[0].shape
        seam_masks = []
        for index, mask in enumerate(found):
            upsampled = cv2.resize(as_array(mask), (width, height), interpolation=cv2.INTER_NEAREST)
            seam_masks.append(np.where(coverage[index] > 0, upsampled, 0).astype(np.uint8))
    else:
        seam_masks = [mask.copy() for mask in coverage]
        owner = np.full(coverage[0].shape, -1, np.int16)
        best = np.full(coverage[0].shape, -1.0, np.float32)
        for index, mask in enumerate(coverage):
            weight = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
            take = (mask > 0) & (weight > best)
            owner[take] = index
            best[take] = weight[take]
        seam_masks = [((owner == index).astype(np.uint8) * 255) for index in range(len(coverage))]
    return corrected, seam_masks, coverage


def feather_blend(
    corrected: list[np.ndarray],
    seam_masks: list[np.ndarray],
    coverage_masks: list[np.ndarray],
    width_px: int = FEATHER_WIDTH_PX,
) -> np.ndarray:
    """Blend a band around graph-cut seams and keep the interior of each camera."""
    height, width = corrected[0].shape[:2]
    owner = np.full((height, width), -1, np.int16)
    for index, mask in enumerate(seam_masks):
        owner[mask > 0] = index

    acc = np.zeros((height, width), np.float32)
    mix = np.zeros((height, width, 3), np.float32)
    for index, frame in enumerate(corrected):
        inside = seam_masks[index] > 0
        dist_in = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 3)
        dist_out = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 3)
        weight = np.zeros((height, width), np.float32)
        weight[inside] = np.clip(dist_in[inside] / float(width_px), 0.0, 1.0)
        near = (~inside) & (coverage_masks[index] > 0) & (dist_out <= width_px) & (owner >= 0)
        weight[near] = np.clip(1.0 - dist_out[near] / float(width_px), 0.0, 1.0)
        mix += frame.astype(np.float32) * weight[..., None]
        acc += weight

    hard = np.zeros((height, width, 3), np.uint8)
    for index, frame in enumerate(corrected):
        hard[owner == index] = frame[owner == index]
    out = hard.astype(np.float32)
    valid = acc > 1e-4
    out[valid] = mix[valid] / acc[valid, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def compose_panorama(
    corrected: list[np.ndarray],
    seam_masks: list[np.ndarray],
    coverage: list[np.ndarray],
    feather_width_px: int = FEATHER_WIDTH_PX,
    detail_sigma: float = DETAIL_SIGMA,
) -> np.ndarray:
    feather = feather_blend(corrected, seam_masks, coverage, feather_width_px)
    hard = np.zeros_like(feather)
    for frame, mask in zip(corrected, seam_masks):
        hard[mask > 0] = frame[mask > 0]
    hard_f = hard.astype(np.float32)
    feather_f = feather.astype(np.float32)
    return np.clip(
        hard_f - cv2.GaussianBlur(hard_f, (0, 0), detail_sigma) + cv2.GaussianBlur(feather_f, (0, 0), detail_sigma),
        0,
        255,
    ).astype(np.uint8)


def finish_calibrated_panorama(
    panorama: np.ndarray,
    corrected: list[np.ndarray],
    coverage: list[np.ndarray],
    restore_columns: bool = True,
    shift_px: int = CALIB_SHIFT_PX,
) -> np.ndarray:
    panorama = orient_to_calibration(panorama, shift_px)
    if not restore_columns:
        return panorama
    height, width = panorama.shape[:2]
    scale_x = width / 1920.0
    scale_y = height / 960.0
    cameras = {camera: index for index, camera in enumerate(CAMERA_IDS)}
    restores = (
        ("C4", 70, 250, 170, 760),
        ("C3", 600, 740, 160, 760),
    )
    for camera, x0, x1, y0, y1 in restores:
        index = cameras[camera]
        camera_image = orient_to_calibration(corrected[index], shift_px)
        camera_coverage = orient_to_calibration(coverage[index], shift_px)
        panorama = restore_column_from_camera(
            panorama,
            camera_image,
            camera_coverage,
            int(round(x0 * scale_x)),
            int(round(x1 * scale_x)),
            int(round(y0 * scale_y)),
            int(round(y1 * scale_y)),
        )
    return panorama


def stitch_from_warped(
    warped: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    adaptive_seam: bool = True,
    restore_columns: bool = True,
    feather_width_px: int = FEATHER_WIDTH_PX,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    corrected, seam_masks, coverage = compensate_and_find_seams(warped, masks, adaptive_seam)
    scale = corrected[0].shape[1] / float(REFERENCE_WIDTH)
    panorama = compose_panorama(
        corrected,
        seam_masks,
        coverage,
        max(1, int(round(feather_width_px * scale))),
        DETAIL_SIGMA * scale,
    )
    panorama = finish_calibrated_panorama(panorama, corrected, coverage, restore_columns)
    return panorama, corrected, seam_masks


def stitch_calibrated(
    images: dict[str, np.ndarray],
    maps_dir: str | Path,
    panorama_size: tuple[int, int],
    adaptive_seam: bool = True,
    restore_columns: bool = True,
    border_px: int = FISHEYE_BORDER_PX,
    feather_width_px: int = FEATHER_WIDTH_PX,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    warped, masks = warp_calibrated_maps(images, maps_dir, panorama_size, border_px)
    panorama, corrected, seam_masks = stitch_from_warped(
        warped, masks, adaptive_seam, restore_columns, feather_width_px
    )
    return panorama, warped, masks, corrected, seam_masks
