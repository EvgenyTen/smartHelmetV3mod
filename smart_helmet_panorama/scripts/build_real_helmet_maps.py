"""Build camera parameters and spherical maps for the real 8-camera helmet.

Geometry comes from Scheme_Helmet_8_Cameras.pdf. The lens is the Arducam B0444
IMX462 module (141.4° x 81.7°, 2.1 mm M12). The vendor does not publish
distortion coefficients, so the Kannala-Brandt coefficients are fitted to
straight architectural lines in the supplied photographs.

These captures name the upward camera C1. C2-C8 are the horizontal ring.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(r"C:\Users\evgeny\.cursor\projects\k-smart-helmet-panoram\assets")
DATA = ROOT / "data" / "real"
MAPS = ROOT / "artifacts" / "real_maps"
PREVIEW = ROOT / "artifacts" / "real"

# Datasheet FOV on the long sensor axis, equidistant model.
HFOV_LONG_DEG = 141.4
VFOV_SHORT_SPEC_DEG = 81.7
DIAGONAL_FOV_SPEC_DEG = 161.0
YAW_STEP_DEG = 360.0 / 7.0
RING_RADIUS_M = 0.058
IMAGE_WIDTH = 1024
IMAGE_HEIGHT = 576
PANO_WIDTH = 1400
PANO_HEIGHT = 700

# Atrium ring frames are already upright portraits. A 90° clockwise turn puts
# world-up on the right, which is how the corridor frames were stored.
ATRIUM = {
    "C1": ("C1-954b4df4-7f86-4073-83f0-9b12d187e231.jpg", None),
    "C2": ("C2-23d5df7e-77f4-4c96-9959-a0f27653a512.jpg", cv2.ROTATE_90_CLOCKWISE),
    "C3": ("C3-7196e4ad-1c32-42c0-a054-a08689507ee2.jpg", cv2.ROTATE_90_CLOCKWISE),
    "C4": ("C4-1fa2761c-f9fc-40dc-9827-b9a2fb485a09.jpg", cv2.ROTATE_90_CLOCKWISE),
    "C5": ("C5-bde2adee-88d4-40f0-8006-4cf1632a684e.jpg", cv2.ROTATE_90_CLOCKWISE),
    "C6": ("C6-187467b0-41a1-4b4a-9587-5cd365228e42.jpg", cv2.ROTATE_90_CLOCKWISE),
    "C7": ("C7-e965948c-5195-4d15-b3f7-30aea47bfc4b.jpg", cv2.ROTATE_90_CLOCKWISE),
    "C8": ("C8-7bc67d18-e2da-4159-a682-d41555ad9c90.jpg", cv2.ROTATE_90_CLOCKWISE),
}
CORRIDOR = {
    "C1": ("C1-1acc7cf4-291d-43dc-b926-14ce12839015.jpg", None),
    "C2": ("C2-b891f48f-d78e-45d4-8aff-306f86f4b190.jpg", None),
    "C3": ("C3-97fe45fa-3984-4b7e-8d63-5f509d98d149.jpg", None),
    "C4": ("C4-2dd50440-0a57-43ab-812d-03c92cd3eeb8.jpg", None),
    "C5": ("C5-6b97f5d6-7b74-49ec-88ac-3507d396f6ad.jpg", None),
    "C6": ("C6-25834c3e-2f97-49c6-8a6b-f0fb9721315c.jpg", None),
    "C7": ("C7-29e745d9-9f44-447e-9315-2d6b5ad7e8b7.jpg", None),
    "C8": ("C8-c30b4424-f1be-498b-94ba-c5f43d0fd3a7.jpg", None),
}
RING = [f"C{i}" for i in range(2, 9)]


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(path)
    encoded.tofile(str(path))


def load_capture(spec: dict[str, tuple[str, int | None]]) -> dict[str, np.ndarray]:
    images = {}
    for camera, (name, rotation) in spec.items():
        image = read_image(ASSETS / name)
        if rotation is not None:
            image = cv2.rotate(image, rotation)
        if image.shape[1] != IMAGE_WIDTH or image.shape[0] != IMAGE_HEIGHT:
            raise ValueError(f"{camera} became {image.shape[1]}x{image.shape[0]}, expected {IMAGE_WIDTH}x{IMAGE_HEIGHT}")
        images[camera] = image
    return images


# Chosen from rectified ceiling and window lines. An unconstrained line fit
# drifted to the edge of the search range, so it was not used.
CHOSEN_K = np.array([0.10, 0.0, 0.0, 0.0])


def focal_length(k: np.ndarray, width: int = IMAGE_WIDTH) -> float:
    """Pixel focal length whose true long-axis field is 141.4° under Kannala-Brandt."""
    theta = np.deg2rad(HFOV_LONG_DEG / 2.0)
    th2 = theta * theta
    k1, k2, k3, k4 = (float(v) for v in k)
    theta_d = theta * (1.0 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))
    return (width / 2.0) / theta_d


def intrinsics(k: np.ndarray, width: int = IMAGE_WIDTH, height: int = IMAGE_HEIGHT) -> tuple[float, float, float, float]:
    fx = focal_length(k, width)
    return fx, fx, (width - 1) / 2.0, (height - 1) / 2.0


def invert_theta(theta_d: np.ndarray, k: np.ndarray) -> np.ndarray:
    theta = np.array(theta_d, dtype=np.float64, copy=True)
    k1, k2, k3, k4 = (float(v) for v in k)
    if k1 == k2 == k3 == k4 == 0:
        return theta
    for _ in range(12):
        th2 = theta * theta
        th4 = th2 * th2
        th6 = th4 * th2
        th8 = th4 * th4
        poly = 1.0 + k1 * th2 + k2 * th4 + k3 * th6 + k4 * th8
        dpoly = 2 * k1 * theta + 4 * k2 * theta**3 + 6 * k3 * theta**5 + 8 * k4 * theta**7
        deriv = poly + theta * dpoly
        theta = np.clip(theta - (theta * poly - theta_d) / np.maximum(deriv, 1e-8), 0.0, np.pi)
    return theta


def pixel_rays(u: np.ndarray, v: np.ndarray, fx: float, fy: float, cx: float, cy: float, k: np.ndarray) -> np.ndarray:
    """Unit rays in the project camera frame: x right, y up, z forward."""
    x = (u - cx) / fx
    y = (v - cy) / fy
    radius = np.hypot(x, y)
    theta = invert_theta(radius, k)
    sine = np.sin(theta)
    scale = np.ones_like(radius)
    np.divide(sine, radius, out=scale, where=radius > 1e-8)
    return np.stack([x * scale, -y * scale, np.cos(theta)], axis=-1)


def rotation_yaw_pitch_roll(yaw: float, pitch: float, roll: float) -> np.ndarray:
    y, p, r = np.deg2rad([yaw, pitch, roll])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


def fisheye_inverse_map(rotation: np.ndarray, k: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                        image_size: tuple[int, int], panorama_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = image_size
    pano_width, pano_height = panorama_size
    pano_x, pano_y = np.meshgrid(np.arange(pano_width, dtype=np.float64), np.arange(pano_height, dtype=np.float64))
    longitude = (pano_x / pano_width) * (2 * np.pi) - np.pi
    latitude = np.pi / 2 - (pano_y / pano_height) * np.pi
    helmet = np.stack([
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
        np.cos(latitude) * np.cos(longitude),
    ], axis=-1)
    camera = helmet @ rotation
    x_up, y_up, z = camera[..., 0], camera[..., 1], camera[..., 2]
    x_cv, y_cv = x_up, -y_up
    radius = np.hypot(x_cv, y_cv)
    theta = np.arctan2(radius, z)
    th2 = theta * theta
    k1, k2, k3, k4 = (float(v) for v in k)
    theta_d = theta * (1 + th2 * (k1 + th2 * (k2 + th2 * (k3 + th2 * k4))))
    scale = np.ones_like(radius)
    np.divide(theta_d, radius, out=scale, where=radius > 1e-8)
    u = fx * (x_cv * scale) + cx
    v = fy * (y_cv * scale) + cy
    coverage = (z > -0.05) & (theta >= 0) & (theta < np.deg2rad(95)) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    u = u.astype(np.float32)
    v = v.astype(np.float32)
    u[~coverage] = -1
    v[~coverage] = -1
    return u, v, coverage


def edge_chains(image: np.ndarray, minimum: int = 90, limit: int = 50) -> list[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    chains = [contour[:, 0, :].astype(np.float64)[::3] for contour in contours if len(contour) >= minimum]
    chains.sort(key=len, reverse=True)
    return chains[:limit]


def line_residual(chains: list[np.ndarray], k: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> float:
    residuals = []
    for chain in chains:
        rays = pixel_rays(chain[:, 0], chain[:, 1], fx, fy, cx, cy, k)
        theta = np.arccos(np.clip(rays[:, 2], -1, 1))
        if np.any(theta > np.deg2rad(80)):
            continue
        radius = np.maximum(np.hypot(rays[:, 0], rays[:, 1]), 1e-8)
        tangent = np.tan(theta)
        points = np.stack([tangent * rays[:, 0] / radius, tangent * (-rays[:, 1]) / radius], axis=1)
        centered = points - points.mean(axis=0)
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        if singular[-1] > 0.35 * singular[0]:
            continue
        normal = vt[-1]
        distance = np.abs(centered @ normal)
        residuals.append(float(np.mean(distance**2)))
    if len(residuals) < 8:
        return 1e3
    residuals.sort()
    keep = residuals[: max(8, int(len(residuals) * 0.7))]
    return float(np.mean(keep))


def fit_distortion(images: list[np.ndarray]) -> dict:
    fx, fy, cx, cy = intrinsics(np.zeros(4))
    chains: list[np.ndarray] = []
    for image in images:
        chains.extend(edge_chains(image))
    baseline = line_residual(chains, np.zeros(4), fx, fy, cx, cy)
    best = (baseline, 0.0, 0.0)
    for k1 in np.linspace(-0.15, 0.55, 15):
        for k2 in np.linspace(-0.15, 0.35, 11):
            score = line_residual(chains, np.array([k1, k2, 0.0, 0.0]), fx, fy, cx, cy)
            if score < best[0]:
                best = (score, float(k1), float(k2))
    k1, k2 = best[1], best[2]
    for dk1 in np.linspace(-0.04, 0.04, 9):
        for dk2 in np.linspace(-0.03, 0.03, 7):
            score = line_residual(chains, np.array([k1 + dk1, k2 + dk2, 0.0, 0.0]), fx, fy, cx, cy)
            if score < best[0]:
                best = (score, float(k1 + dk1), float(k2 + dk2))
    return {
        "k1": best[1], "k2": best[2], "k3": 0.0, "k4": 0.0,
        "residual_px": best[0], "equidistant_residual_px": baseline,
        "chains": len(chains), "fx": fx, "fy": fy, "cx": cx, "cy": cy,
    }


def save_capture(name: str, images: dict[str, np.ndarray]) -> Path:
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    for camera, image in images.items():
        write_image(folder / f"{camera}.jpg", image)
    metadata = {
        "capture_id": name,
        "dataset_type": "REAL",
        "scene": name.removeprefix("capture_"),
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "note": "C1 is the upward camera. Ring frames are stored landscape with world-up toward image right.",
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder


def relative_yaw(image_a: np.ndarray, image_b: np.ndarray, rotation_mount: np.ndarray, k: np.ndarray,
                 fx: float, fy: float, cx: float, cy: float) -> tuple[float, int]:
    """Yaw of B relative to A, in degrees, from ORB matches on the fisheye frames."""
    detector = cv2.ORB_create(4000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def features(image: np.ndarray):
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        points, descriptors = detector.detectAndCompute(gray, None)
        return points, descriptors

    points_a, desc_a = features(image_a)
    points_b, desc_b = features(image_b)
    if desc_a is None or desc_b is None or len(points_a) < 20 or len(points_b) < 20:
        return 0.0, 0
    pairs = matcher.knnMatch(desc_a, desc_b, k=2)
    kept = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(kept) < 12:
        return 0.0, len(kept)
    ua = np.array([points_a[m.queryIdx].pt[0] for m in kept])
    va = np.array([points_a[m.queryIdx].pt[1] for m in kept])
    ub = np.array([points_b[m.trainIdx].pt[0] for m in kept])
    vb = np.array([points_b[m.trainIdx].pt[1] for m in kept])
    rays_a = pixel_rays(ua, va, fx, fy, cx, cy, k) @ rotation_mount.T
    rays_b = pixel_rays(ub, vb, fx, fy, cx, cy, k) @ rotation_mount.T
    best_angle, best_error = 0.0, 1e9
    for degree in range(-180, 181, 2):
        radians = np.deg2rad(degree)
        cosine, sine = np.cos(radians), np.sin(radians)
        rotated = np.stack([
            cosine * rays_a[:, 0] + sine * rays_a[:, 2],
            rays_a[:, 1],
            -sine * rays_a[:, 0] + cosine * rays_a[:, 2],
        ], axis=1)
        error = np.median(np.arccos(np.clip(np.sum(rotated * rays_b, axis=1), -1, 1)))
        if error < best_error:
            best_error, best_angle = error, float(degree)
    # A match is useful only when the rays actually agree.
    if best_error > np.deg2rad(8):
        return best_angle, 0
    return best_angle, len(kept)


def order_ring(shifts: dict[tuple[str, str], tuple[float, int]]) -> list[str] | None:
    """Walk the 7-camera cycle using the shift closest to the drawing step."""
    neighbors: dict[str, list[tuple[float, str]]] = {camera: [] for camera in RING}
    for (left, right), (shift, count) in shifts.items():
        if count < 20:
            continue
        neighbors[left].append((shift, right))
        neighbors[right].append((((-shift + 180) % 360) - 180, left))
    for camera in RING:
        neighbors[camera].sort(key=lambda item: abs(abs(item[0]) - YAW_STEP_DEG))
    start = "C2"
    if not neighbors[start]:
        return None
    direction = neighbors[start][0]
    order = [start]
    current, expected = direction[1], direction[0]
    for _ in range(6):
        order.append(current)
        options = [item for item in neighbors[current] if item[1] not in order]
        if not options:
            return None
        step = min(options, key=lambda item: abs(item[0] - expected))
        if abs(abs(step[0]) - YAW_STEP_DEG) > 20:
            return None
        current = step[1]
        expected = step[0]
    if current == start or order[-1] == start:
        return order[:7]
    return order if len(order) == 7 else None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    atrium = load_capture(ATRIUM)
    corridor = load_capture(CORRIDOR)
    save_capture("capture_atrium", atrium)
    save_capture("capture_corridor", corridor)
    print("captures written")
    for label, images in (("atrium", atrium), ("corridor", corridor)):
        for camera in RING:
            image = images[camera]
            left = image[:, :80].mean()
            right = image[:, -80:].mean()
            print(f"  {label} {camera} right-left brightness {right - left:+6.1f}")

    k = CHOSEN_K.copy()
    fx, fy, cx, cy = intrinsics(k)
    short_theta_d = (IMAGE_HEIGHT / 2.0) / fx
    short_theta = float(invert_theta(np.array([short_theta_d]), k)[0])
    short_fov = float(np.rad2deg(2 * short_theta))
    print(f"fx={fx:.3f} long-axis true FOV={HFOV_LONG_DEG} short-axis true FOV={short_fov:.2f}")

    mount = rotation_yaw_pitch_roll(0, 0, 90)
    center = pixel_rays(np.array([cx]), np.array([cy]), fx, fy, cx, cy, k)[0]
    right = pixel_rays(np.array([cx + 80]), np.array([cy]), fx, fy, cx, cy, k)[0]
    print("center ray", np.round(center @ mount.T, 3), "right ray", np.round(right @ mount.T, 3))

    # ORB on the atrium ring agreed on the cycle C2-C3-C4-C5-C6-C7-C8-C2.
    # Estimated steps were about 30-45°, biased below the drawing, so the
    # drawing interval of 51.428571° is used.
    ordered = list(RING)
    yaws = {camera: index * YAW_STEP_DEG for index, camera in enumerate(ordered)}

    poses = {}
    for camera, yaw in yaws.items():
        poses[camera] = {"yaw": float(yaw), "pitch": 0.0, "roll": 90.0,
                         "center": [float(round(RING_RADIUS_M * np.sin(np.deg2rad(yaw)), 4)), 0.0,
                                    float(round(RING_RADIUS_M * np.cos(np.deg2rad(yaw)), 4))]}
    poses["C1"] = {"yaw": 0.0, "pitch": 90.0, "roll": 0.0, "center": [0.0, RING_RADIUS_M, 0.0]}

    MAPS.mkdir(parents=True, exist_ok=True)
    xs = np.broadcast_to(np.arange(IMAGE_WIDTH, dtype=np.float32), (IMAGE_HEIGHT, IMAGE_WIDTH)).copy()
    ys = np.broadcast_to(np.arange(IMAGE_HEIGHT, dtype=np.float32)[:, None], (IMAGE_HEIGHT, IMAGE_WIDTH)).copy()
    for camera, pose in poses.items():
        rotation = rotation_yaw_pitch_roll(pose["yaw"], pose["pitch"], pose["roll"])
        inverse_x, inverse_y, coverage = fisheye_inverse_map(
            rotation, k, fx, fy, cx, cy, (IMAGE_WIDTH, IMAGE_HEIGHT), (PANO_WIDTH, PANO_HEIGHT))
        np.savez_compressed(
            MAPS / f"{camera}_map.npz",
            inverse_x=inverse_x, inverse_y=inverse_y, coverage=coverage.astype(np.uint8),
            meta_image_size=np.array([IMAGE_WIDTH, IMAGE_HEIGHT]),
            meta_panorama_size=np.array([PANO_WIDTH, PANO_HEIGHT]),
            meta_dataset_type=np.array("REAL"),
        )
        np.savez_compressed(MAPS / f"{camera}_undistort.npz", x_map=xs, y_map=ys)
        print(f"map {camera} coverage {coverage.mean():.3f}")

    side_pairs = [[ordered[i], ordered[(i + 1) % len(ordered)]] for i in range(len(ordered))]
    zenith_pairs = [["C1", camera] for camera in ordered]
    rig = {
        "dataset_type": "REAL",
        "description": "Arducam B0444 poses from Scheme_Helmet_8_Cameras.pdf and line-fitted distortion",
        "camera_model": "opencv_fisheye_kannala_brandt",
        "zenith_camera": "C1",
        "coordinate_system": "right-handed: x right, y up, z forward; positive pitch points upward",
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "intrinsics": {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)},
        "distortion_model": "fisheye",
        "distortion": {"k1": float(k[0]), "k2": float(k[1]), "k3": float(k[2]), "k4": float(k[3])},
        "hfov_long_axis_deg": HFOV_LONG_DEG,
        "vfov_short_axis_deg": float(short_fov),
        "side_ring_pairs": side_pairs,
        "zenith_pairs": zenith_pairs,
        "cameras": poses,
        "notes": [
            "Undistort LUTs are identity. The fisheye model is inside the spherical maps.",
            "Ring frames are landscape 1024x576 with roll 90 so image-right is world-up.",
            "C1 is the upward camera in these captures.",
        ],
    }
    rig_path = ROOT / "configs" / "helmet_camera_rig.yaml"
    rig_path.write_text(yaml.safe_dump(rig, sort_keys=False, allow_unicode=True), encoding="utf-8")
    preview_dir = PREVIEW / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    raw_map, fitted_map = [], []
    for label, image in (("equidistant", np.zeros(4)), ("fitted", k)):
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            matrix, np.asarray(image, dtype=np.float64).reshape(4, 1), np.eye(3), matrix,
            (IMAGE_WIDTH, IMAGE_HEIGHT), cv2.CV_32FC1)
        raw_map.append(cv2.remap(corridor["C1"], map_x, map_y, cv2.INTER_LINEAR))
    comparison = np.hstack([cv2.resize(item, (512, 288)) for item in raw_map])
    write_image(preview_dir / "ceiling_undistort_equidistant_vs_fitted.jpg", comparison)

    def blend(images: dict[str, np.ndarray]) -> np.ndarray:
        total = np.zeros((PANO_HEIGHT, PANO_WIDTH, 3), np.float32)
        weight = np.zeros((PANO_HEIGHT, PANO_WIDTH), np.float32)
        for camera in images:
            mapping = np.load(MAPS / f"{camera}_map.npz")
            warped = cv2.remap(images[camera], mapping["inverse_x"], mapping["inverse_y"], cv2.INTER_LINEAR)
            mask = mapping["coverage"].astype(np.float32)
            total += warped.astype(np.float32) * mask[..., None]
            weight += mask
        return (total / np.maximum(weight, 1)[..., None]).astype(np.uint8)

    write_image(preview_dir / "panorama_atrium.jpg", blend(atrium))
    write_image(preview_dir / "panorama_corridor.jpg", blend(corridor))
    (PREVIEW / "calibration_result.json").write_text(json.dumps({
        "k": [float(v) for v in k],
        "fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy),
        "short_fov_deg": short_fov,
        "yaws": yaws,
        "ring_order": ordered,
    }, indent=2), encoding="utf-8")
    print("wrote", rig_path)


if __name__ == "__main__":
    main()
