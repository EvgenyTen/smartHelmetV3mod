# Real Helmet Camera Parameters

Geometry source: `Scheme_Helmet_8_Cameras.pdf`.
Optics source: Arducam B0444 module, Sony IMX462 STARVIS, M12 2G5P lens.
Manufacturer page: [Arducam B0444](https://www.arducam.com/2mp-imx462-color-ultra-low-light-starvis-camera-module-with-141h-wide-angle-m12-lens-for-raspberry-pi.html).

Arducam does not publish distortion coefficients. Standard checkerboard calibration tools cannot be applied to these 16 frames because they contain no calibration target. The coefficient `k1` was estimated from straight ceiling lines and window frames in the images using the OpenCV fisheye (Kannala–Brandt) model.

File for `reconstruction.yaml`: `configs/helmet_camera_rig_calib.yaml`.
Maps: `artifacts/real_maps_calib/C1_map.npz` … `C8_map.npz` and the corresponding `*_undistort.npz` files.

## Sensor and Lens

| Parameter | Value |
| --- | --- |
| Sensor | Sony IMX462, 1/2.8″, 6.46 mm diagonal |
| Full resolution | 1920 × 1080 |
| Pixel size | 2.9 × 2.9 μm |
| Frames in this build | 1024 × 576 (same 16:9 aspect ratio, scale 1024/1920) |
| Rated focal length | 2.1 mm ± 5% |
| Aperture | F2.1 ± 10% |
| Rated field of view | 161° (diagonal) × 141.4° (horizontal) × 81.7° (vertical) |
| Shutter | Rolling shutter |
| IR filter | Built-in, visible light only |

The rated 2.1 mm focal length and 141.4° field of view cannot both be achieved with a purely equidistant model. At 2.1 mm, the horizontal field of view across the sensor width is approximately 152°. The maps use **141.4°** along the long side of the frame, as specified in the drawing and datasheet.

## Distortion

OpenCV fisheye model

```text
theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
```

`theta` is the ray angle from the optical axis in radians.

| Coefficient | Value |
| --- | --- |
| k1 | 0.10 |
| k2 | 0.0 |
| k3 | 0.0 |
| k4 | 0.0 |

The ceiling and window-frame images were rectified using k1 = 0, 0.06, 0.10, 0.14, and 0.20. At 0, lines still showed barrel distortion. At 0.20, pincushion distortion appeared. A value of 0.10 straightened the ceiling grid and window frames without distorting the center. Unconstrained fitting of k1 and k2 to contours reached the edge of the search range and was excluded from the maps because the images lack a calibration board and the minimum is unstable.

An unrestricted search produced k1 values around 0.3–0.6 with almost the same improvement in line residuals. The build retains k1 = 0.10.

## Intrinsic Parameters at 1024 × 576

The focal length was chosen so that the **true** field of view along the long side is 141.4° with k1 = 0.10.

| Parameter | Value |
| --- | --- |
| fx | 360.099 px |
| fy | 360.099 px |
| cx | 511.5 px |
| cy | 287.5 px |
| True field of view along the long side | 141.4° |
| True field of view along the short side | 86.7° |

The short-side field of view is 86.7°, compared with the rated 81.7°. A single radial coefficient cannot simultaneously match both rated angles and straighten the lines. The long side is fixed at 141.4° according to the drawing. At full resolution of 1920 × 1080, the same angles give fx = fy = 675.19 px, corresponding to an effective focal length of 1.96 mm. This is close to the rated 2.1 mm ± 5%.

For the ring cameras, the long side of the frame follows the world vertical (141.4°), and the short side follows the horizontal (86.7°). This gives a horizontal overlap between adjacent cameras of approximately 86.7° − 51.43° = 35.3°. The drawing labels the overlap as 30.272° using a field of view of 81.7°.

## Camera Layout from the Drawing

Seven cameras are arranged in a ring, with the eighth pointing upward.

| Quantity from the drawing | Value | Use |
| --- | --- | --- |
| Azimuth step | 51.428571° (360°/7) | Ring yaw |
| Horizontal field of view of the ring | 81.7° | Short side; 86.7° in the model |
| Adjacent overlap in the drawing | 30.272° | Derived from 81.7° − 51.429° |
| Vertical field of view of the ring | 141.4° | Long side, fixed |
| Top camera | Vertical axis, 141.4° left to right and 81.7° front to back | C1, pitch +90° |
| Ring radius | 58 mm | Camera centers |
| Blind zone on the floor | 52.3 cm | Excluded from the pose; footprint of the lower ray |
| Height in the drawing | 1.6 m | Distance from cameras to floor line, not a camera coordinate |

The labels 10°, 30.85°, and 60.7° are subdivisions of the half-fields of 40.85° and 70.7°. The sum 9.3° + 61.4° = 70.7° represents the upper half of the 141.4° field. The ring optical axes remain horizontal (pitch = 0). The lower ray is then 70.7° below the horizon and, at a height of 1.6 m, meets the floor approximately 0.56 m from the camera, close to the labeled blind zone of 52.3 cm.

The coordinate system matches the synthetic rig: x points right, y up, and z forward. Positive pitch points upward. Centers are in meters.

## Camera Directions

In these two captures, **C1** points toward the ceiling. C2–C8 form the ring, with yaw increasing clockwise as labeled. ORB matching on the atrium images confirmed the order. Stable matches occurred only between neighbors C2–C3–C4–C5–C6–C7–C8–C2. The estimated step of 30–45° was lower than the drawing value, so the maps use the drawing step of 51.428571°. Absolute yaw C2 = 0 only sets the rotation of the entire panorama.

| Camera | Yaw ° | Pitch ° | Roll ° | Center x, y, z, m |
| --- | --- | --- | --- | --- |
| C1 | 0 | 90 | 0 | 0, 0.058, 0 |
| C2 | 0 | 0 | 90 | 0, 0, 0.058 |
| C3 | 51.428571 | 0 | 90 | 0.0453, 0, 0.0362 |
| C4 | 102.857143 | 0 | 90 | 0.0565, 0, −0.0129 |
| C5 | 154.285714 | 0 | 90 | 0.0252, 0, −0.0523 |
| C6 | 205.714286 | 0 | 90 | −0.0252, 0, −0.0523 |
| C7 | 257.142857 | 0 | 90 | −0.0565, 0, −0.0129 |
| C8 | 308.571429 | 0 | 90 | −0.0453, 0, 0.0362 |

A roll of 90° for the ring means that world up points toward the right edge of the saved 1024 × 576 image. The corridor frames were captured this way. Portrait atrium frames were rotated 90° clockwise before saving to fit the same buffer. C1 was left unchanged. It looks upward, with the 141.4° long side running across the image width.

## Map Configuration

`reconstruction.yaml` specifies

```yaml
camera_config: configs/helmet_camera_rig_calib.yaml
maps_dir: artifacts/real_maps_calib
panorama:
  width: 4320
  height: 2160
stitch_pipeline: calibrated
```

The spherical map already includes the fisheye projection. The `*_undistort.npz` files contain identity mappings to avoid applying distortion correction twice. The maps were computed directly for a 4320 × 2160 panorama and 1920 × 1080 frames, without intermediate scaling from 1400 × 700.

The application accepts full 1920 × 1080 frames in both landscape and portrait orientations from the same sensor. Ring frames saved as 1080 × 1920 with the ceiling at the top are rotated 90° clockwise into the landscape orientation used by the maps before stitching. This is how `E:\real\154241sorted` is loaded. The GUI builds the panorama using the same pipeline, including exposure compensation, seam placement, feather blending, and the orientation of `Calibration.jpg`.

The synthetic maps in `artifacts/maps` were not overwritten.
