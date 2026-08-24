#!/usr/bin/env python3
"""Run a YOLO HEF model on a webcam with a Raspberry Pi AI HAT+.

This is the Hailo-8L counterpart of ``webcam_ncnn.py``.  Inference and the
YOLO NMS post-process run on the AI HAT; OpenCV is only used for the camera,
image preparation, drawing, and optional video recording.

Press q or Esc to quit, and s to save a snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Sequence

try:
    from camera_tuning import camera_settings
except ModuleNotFoundError as exc:
    if exc.name != "camera_tuning":
        raise

    class _BasicCameraSettings:
        """Fallbacks that keep webcam inference independent of camera_tuning."""

        @staticmethod
        def add_camera_config_argument(parser: argparse.ArgumentParser) -> None:
            return None

        @staticmethod
        def preload_camera_config(
            parser: argparse.ArgumentParser,
            backend: str,
        ) -> None:
            return None

        @staticmethod
        def attach_camera_config(args: argparse.Namespace, config: object) -> None:
            args._camera_config_data = None

        @staticmethod
        def camera_device_path(device: str | int) -> Path | None:
            text = str(device)
            if text.isdecimal():
                return Path(f"/dev/video{text}")
            path = Path(text).expanduser()
            return path if str(path).startswith("/dev/video") else None

        @staticmethod
        def apply_v4l2_profile(
            capture: object,
            args: argparse.Namespace,
        ) -> dict[str, str]:
            return {}

        @staticmethod
        def failed_settings(results: object) -> dict[str, str]:
            return {}

    camera_settings = _BasicCameraSettings()
    CAMERA_TUNING_AVAILABLE = False
else:
    CAMERA_TUNING_AVAILABLE = True


def configure_local_display() -> None:
    """Connect an SSH or VS Code terminal to an active local Linux X11 desktop."""
    if not sys.platform.startswith("linux") or os.environ.get("DISPLAY"):
        return

    for display_number in (0, 1):
        if Path(f"/tmp/.X11-unix/X{display_number}").exists():
            os.environ["DISPLAY"] = f":{display_number}"
            xauthority = Path.home() / ".Xauthority"
            if xauthority.is_file():
                os.environ.setdefault("XAUTHORITY", str(xauthority))
            break


# OpenCV Qt reads DISPLAY while it is imported, so configure it first.
configure_local_display()

try:
    import cv2
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing OpenCV. Activate the PBL_test conda environment first."
    ) from exc

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing NumPy. Activate the PBL_test conda environment first."
    ) from exc

try:
    from hailo_platform import (
        Device,
        FormatType,
        HEF,
        HailoRTException,
        HailoSchedulingAlgorithm,
        VDevice,
    )
    from hailo_platform.pyhailort.pyhailort import FormatOrder
except (ImportError, ModuleNotFoundError) as exc:
    raise SystemExit(
        "Missing pyHailoRT. Run this program inside the PBL_test conda environment."
    ) from exc


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_DIR = Path("/home/wu/exp_hailo11/weights")
DEFAULT_MODEL = DEFAULT_WEIGHTS_DIR / "best_hailo8l.hef"
DEFAULT_LABELS = DEFAULT_WEIGHTS_DIR / "best_hailo8l_labels.json"
REQUIRED_EXCLUDED_TARGET_LABELS = frozenset(
    {
        "heavy triangle",
        "light triangle",
    }
)
COLORS = (
    (0, 190, 0),
    (0, 0, 255),
    (0, 210, 255),
    (255, 120, 0),
    (200, 0, 200),
    (255, 180, 40),
    (190, 110, 255),
    (80, 210, 150),
)
WINDOW_NAME = "best_hailo8l.hef | Hailo-8L YOLO webcam inference"
TARGET_WINDOW_NAME = "Control target | object selected for output"
DISPLAY_SIZE = (1280, 960)
TARGET_DISPLAY_SIZE = (600, 450)
INFERENCE_TIMEOUT_MS = 10_000
DEFAULT_TARGET_OUTPUT_FPS = 10.0
DEFAULT_UART_BAUD = 115_200
DEFAULT_UART_PORT = "/dev/ttyAMA0"
DEFAULT_UART_READY_DELAY_SECONDS = 0.0
UART_RECEIVE_BUFFER_LIMIT = 8_192
DEFAULT_ALIGN_THRESHOLD_PX = 20.0
# Distance stopping is handled by the robot's front ultrasonic sensor.
DEFAULT_STOP_AREA_THRESHOLD = 0
DEFAULT_STOP_HEIGHT_THRESHOLD = 0
DEFAULT_TARGET_LOCK_MAX_SHIFT_PX = 120.0
DEFAULT_TARGET_LOCK_MISSED_FRAMES = 5
TARGET_LOCK_MIN_IOU = 0.05
# High-contrast BGR colors for the target overlay.  The outline and text make
# the selected object identifiable without relying on color alone.
SELECTED_TARGET_COLOR = (0, 255, 255)
SELECTED_TARGET_OUTLINE_COLOR = (0, 0, 0)
EXCLUDED_TARGET_COLOR = (0, 0, 210)
EXCLUDED_TARGET_OUTLINE_COLOR = (0, 0, 0)
# Show the camera at its original brightness by default.
DEFAULT_BRIGHTNESS = 1.0


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    input_name: str
    output_name: str
    input_height: int
    input_width: int
    input_channels: int
    class_count: int
    max_boxes_per_class: int


@dataclass(frozen=True)
class TargetSelection:
    detection_index: int
    class_id: int
    confidence: float
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    area: int
    height: int
    horizontal_offset_px: float
    horizontal_error: float
    center_distance: float


@dataclass
class TargetTracker:
    """Keep reporting the same physical object until its lock expires."""

    max_center_shift_px: float
    max_missed_frames: int
    min_iou: float = TARGET_LOCK_MIN_IOU
    locked_bbox: np.ndarray | None = None
    locked_class_id: int | None = None
    missed_frames: int = 0

    def clear(self) -> None:
        self.locked_bbox = None
        self.locked_class_id = None
        self.missed_frames = 0

    def _acquire(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_shape: Sequence[int],
    ) -> TargetSelection | None:
        target = select_nearest_target(boxes, scores, class_ids, frame_shape)
        if target is None:
            return None
        self.locked_bbox = boxes[target.detection_index].astype(
            np.float32,
            copy=True,
        )
        self.locked_class_id = target.class_id
        self.missed_frames = 0
        return target

    def _miss_or_reacquire(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_shape: Sequence[int],
    ) -> TargetSelection | None:
        self.missed_frames += 1
        if self.missed_frames <= self.max_missed_frames:
            return None
        self.clear()
        return self._acquire(boxes, scores, class_ids, frame_shape)

    def update(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        frame_shape: Sequence[int],
    ) -> TargetSelection | None:
        if self.locked_bbox is None or self.locked_class_id is None:
            return self._acquire(boxes, scores, class_ids, frame_shape)
        if not len(boxes):
            return self._miss_or_reacquire(
                boxes,
                scores,
                class_ids,
                frame_shape,
            )

        reference = self.locked_bbox
        reference_center = np.array(
            [
                (reference[0] + reference[2]) / 2.0,
                (reference[1] + reference[3]) / 2.0,
            ],
            dtype=np.float32,
        )
        centers = np.column_stack(
            (
                (boxes[:, 0] + boxes[:, 2]) / 2.0,
                (boxes[:, 1] + boxes[:, 3]) / 2.0,
            )
        )
        center_shifts = np.linalg.norm(centers - reference_center, axis=1)
        overlaps = box_iou(reference, boxes)
        acceptable = (overlaps >= self.min_iou) | (
            center_shifts <= self.max_center_shift_px
        )
        if not np.any(acceptable):
            return self._miss_or_reacquire(
                boxes,
                scores,
                class_ids,
                frame_shape,
            )

        reference_area = max(
            0.0,
            float((reference[2] - reference[0]) * (reference[3] - reference[1])),
        )
        box_areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
            0.0,
            boxes[:, 3] - boxes[:, 1],
        )
        maximum_areas = np.maximum(reference_area, box_areas)
        area_ratios = np.divide(
            np.minimum(reference_area, box_areas),
            maximum_areas,
            out=np.zeros_like(box_areas),
            where=maximum_areas > 0,
        )
        distance_scores = 1.0 - np.clip(
            center_shifts / self.max_center_shift_px,
            0.0,
            1.0,
        )
        match_scores = 0.60 * overlaps + 0.25 * distance_scores + 0.15 * area_ratios
        match_scores[~acceptable] = -1.0
        index = int(np.argmax(match_scores))

        target = target_from_index(
            boxes,
            scores,
            class_ids,
            frame_shape,
            index,
            class_id_override=self.locked_class_id,
        )
        self.locked_bbox = boxes[index].astype(np.float32, copy=True)
        self.missed_frames = 0
        return target


@dataclass(frozen=True)
class UartPortInfo:
    device: str
    description: str
    hardware_id: str
    auto_candidate: bool
    reason: str


class UartOutput:
    """Newline-delimited ASCII target messages over a pyserial UART."""

    def __init__(self, port: Path, baud: int) -> None:
        try:
            import serial
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "UART output requires pyserial. Install it with: pip install pyserial"
            ) from exc

        self.port = port.expanduser()
        self.baud = baud
        self._serial_exception = serial.SerialException
        try:
            self._connection = serial.Serial(
                port=str(self.port),
                baudrate=baud,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0,
                write_timeout=0.5,
            )
        except (serial.SerialException, OSError) as exc:
            raise RuntimeError(
                f"Could not open UART {self.port} at {baud} baud: {exc}"
            ) from exc
        self._receive_buffer = bytearray()

    def send(self, message: str) -> None:
        payload = f"{message}\n".encode("ascii")
        try:
            written = self._connection.write(payload)
            self._connection.flush()
        except (self._serial_exception, OSError) as exc:
            raise RuntimeError(f"UART write failed on {self.port}: {exc}") from exc
        if written != len(payload):
            raise RuntimeError(
                f"UART short write on {self.port}: {written}/{len(payload)} bytes"
            )

    def receive_lines(self) -> tuple[str, ...]:
        """Read complete newline-delimited Due messages without blocking video."""
        try:
            waiting = self._connection.in_waiting
            if waiting:
                self._receive_buffer.extend(self._connection.read(waiting))
        except (self._serial_exception, OSError) as exc:
            raise RuntimeError(f"UART read failed on {self.port}: {exc}") from exc

        lines: list[str] = []
        while True:
            newline = self._receive_buffer.find(b"\n")
            if newline < 0:
                break
            raw_line = bytes(self._receive_buffer[:newline])
            del self._receive_buffer[: newline + 1]
            decoded = raw_line.rstrip(b"\r").decode("utf-8", errors="replace")
            if decoded:
                lines.append(decoded)

        if len(self._receive_buffer) > UART_RECEIVE_BUFFER_LIMIT:
            del self._receive_buffer[:-UART_RECEIVE_BUFFER_LIMIT]
        return tuple(lines)

    def close(self) -> None:
        if self._connection.is_open:
            self._connection.close()


def scan_uart_ports() -> tuple[UartPortInfo, ...]:
    """List serial ports and mark only safe Arduino/GPIO candidates for auto-use."""
    try:
        from serial.tools import list_ports
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "UART scanning requires pyserial. Install it with: pip install pyserial"
        ) from exc

    ports: list[UartPortInfo] = []
    seen_devices: set[str] = set()
    for port in sorted(list_ports.comports(), key=lambda item: item.device):
        device = str(port.device)
        seen_devices.add(device)
        metadata = " ".join(
            str(value or "")
            for value in (
                port.description,
                port.manufacturer,
                port.product,
                port.hwid,
            )
        ).lower()
        is_usb_serial = device.startswith(("/dev/ttyACM", "/dev/ttyUSB"))
        looks_like_adapter = any(
            keyword in metadata
            for keyword in ("arduino", "ch340", "ch341", "cp210", "ftdi", "usb serial")
        )
        auto_candidate = is_usb_serial or looks_like_adapter
        reason = (
            "USB Arduino/serial adapter"
            if auto_candidate
            else "not auto-selected; specify this port explicitly if intentional"
        )
        ports.append(
            UartPortInfo(
                device=device,
                description=str(port.description or "n/a"),
                hardware_id=str(port.hwid or "n/a"),
                auto_candidate=auto_candidate,
                reason=reason,
            )
        )

    gpio_uart = Path("/dev/serial0")
    if gpio_uart.exists() and str(gpio_uart) not in seen_devices:
        ports.append(
            UartPortInfo(
                device=str(gpio_uart),
                description="Raspberry Pi primary GPIO UART",
                hardware_id=str(gpio_uart.resolve()),
                auto_candidate=True,
                reason="Raspberry Pi /dev/serial0 alias",
            )
        )
    return tuple(sorted(ports, key=lambda port: port.device))


def print_uart_scan(ports: Sequence[UartPortInfo]) -> None:
    if not ports:
        print("UART scan: no serial devices found")
        return
    print("UART scan:")
    for port in ports:
        status = "candidate" if port.auto_candidate else "ignored"
        print(
            f"  [{status}] {port.device} | {port.description} | "
            f"{port.hardware_id} | {port.reason}"
        )


def resolve_uart_port(specification: str) -> Path | None:
    """Resolve an explicit UART path or conservatively auto-select one port."""
    normalized = specification.strip().lower()
    if normalized in {"off", "none", "disabled"}:
        return None
    if normalized != "auto":
        return Path(specification).expanduser()

    ports = scan_uart_ports()
    candidates = tuple(port for port in ports if port.auto_candidate)
    if len(candidates) == 1:
        selected = candidates[0]
        print(f"UART auto-selected: {selected.device} | {selected.reason}")
        return Path(selected.device)

    print_uart_scan(ports)
    if not candidates:
        print(
            "Warning: UART auto-scan found no safe Arduino/GPIO candidate; "
            "continuing with terminal target output only.",
            file=sys.stderr,
        )
    else:
        print(
            "Warning: UART auto-scan found multiple candidates; use "
            "--uart /dev/DEVICE to choose one. Continuing without UART.",
            file=sys.stderr,
        )
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use a Hailo-8L HEF YOLO model for real-time webcam detection."
    )
    parser.add_argument(
        "--model",
        "--hef",
        dest="model",
        type=Path,
        default=DEFAULT_MODEL,
        help="HAILO8L .hef model path",
    )
    parser.add_argument(
        "--camera",
        default="0",
        help="Camera index (for example 0) or a video/device path",
    )
    parser.add_argument("--width", type=int, default=640, help="Camera width")
    parser.add_argument("--height", type=int, default=480, help="Camera height")
    parser.add_argument("--camera-fps", type=int, default=30, help="Camera FPS")
    parser.add_argument(
        "--camera-format",
        choices=("mjpg", "yuyv", "auto"),
        default="auto",
        help="Camera pixel format",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.65,
        help=(
            "Additional confidence filter after the HEF's compiled confidence "
            "threshold"
        ),
    )
    parser.add_argument("--max-det", type=int, default=100, help="Max detections per frame")
    parser.add_argument(
        "--brightness",
        type=float,
        default=DEFAULT_BRIGHTNESS,
        help=(
            "Brightness gain for the displayed/recorded video; below 1.0 darkens "
            f"an over-exposed picture, 1.0 keeps it unchanged (default: {DEFAULT_BRIGHTNESS})"
        ),
    )
    parser.add_argument(
        "--target-output-fps",
        type=float,
        default=DEFAULT_TARGET_OUTPUT_FPS,
        help="TARGET terminal/UART output rate; use 0 to disable",
    )
    parser.add_argument(
        "--align-threshold-px",
        type=float,
        default=DEFAULT_ALIGN_THRESHOLD_PX,
        help=(
            "Horizontal deadband in camera pixels; offsets inside this range are "
            "treated as aligned"
        ),
    )
    parser.add_argument(
        "--stop-area-threshold",
        type=int,
        default=DEFAULT_STOP_AREA_THRESHOLD,
        help=(
            "Stop and grip when target bounding-box area reaches this many "
            "camera pixels; disabled by default because ultrasonic handles distance"
        ),
    )
    parser.add_argument(
        "--stop-height-threshold",
        type=int,
        default=DEFAULT_STOP_HEIGHT_THRESHOLD,
        help=(
            "Stop and grip when target bounding-box height reaches this many "
            "camera pixels; disabled by default because ultrasonic handles distance"
        ),
    )
    parser.add_argument(
        "--target-lock-max-shift-px",
        type=float,
        default=DEFAULT_TARGET_LOCK_MAX_SHIFT_PX,
        help=(
            "Maximum per-frame target-center movement used to keep the same "
            "object locked"
        ),
    )
    parser.add_argument(
        "--target-lock-missed-frames",
        type=int,
        default=DEFAULT_TARGET_LOCK_MISSED_FRAMES,
        help=(
            "Keep the current target lock for this many missed frames before "
            "selecting a new nearest object"
        ),
    )
    parser.add_argument(
        "--uart",
        "--uart-port",
        dest="uart_port",
        default=DEFAULT_UART_PORT,
        help=(
            "GPIO UART device, 'auto' to scan, or 'off' to disable; defaults "
            "to Raspberry Pi 5 UART0 on GPIO 14/15 (/dev/ttyAMA0)"
        ),
    )
    parser.add_argument(
        "--uart-baud",
        type=int,
        default=DEFAULT_UART_BAUD,
        help=f"UART baud rate (default: {DEFAULT_UART_BAUD})",
    )
    parser.add_argument(
        "--no-terminal-target",
        action="store_true",
        help="Send target data to UART without also printing each line",
    )
    parser.add_argument(
        "--list-uart",
        action="store_true",
        help="List detected serial devices and exit without opening one",
    )
    parser.add_argument(
        "--names",
        default=None,
        help=(
            "JSON label file, one-name-per-line label file, or comma-separated "
            f"class names (default: {DEFAULT_LABELS})"
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "v4l2"),
        default="v4l2",
        help="OpenCV camera backend; v4l2 is useful on Linux/Raspberry Pi",
    )
    parser.add_argument("--save", type=Path, help="Optional output video path (.mp4)")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Do not open a window (use Ctrl-C to stop)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after this many frames; 0 means unlimited",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate the HEF, labels, and Hailo device, then exit",
    )
    camera_settings.add_camera_config_argument(parser)
    loaded_camera_config = camera_settings.preload_camera_config(parser, "v4l2")
    args = parser.parse_args()
    camera_settings.attach_camera_config(args, loaded_camera_config)

    if args.width <= 0 or args.height <= 0 or args.camera_fps <= 0:
        parser.error("--width, --height and --camera-fps must be positive")
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1")
    if args.max_det <= 0 or args.max_frames < 0:
        parser.error("--max-det must be positive; --max-frames cannot be negative")
    if not 0.0 < args.brightness <= 4.0:
        parser.error("--brightness must be greater than 0 and at most 4.0")
    if args.target_output_fps < 0:
        parser.error("--target-output-fps cannot be negative")
    if args.align_threshold_px < 0:
        parser.error("--align-threshold-px cannot be negative")
    if args.stop_area_threshold < 0 or args.stop_height_threshold < 0:
        parser.error("stop area/height thresholds cannot be negative")
    if args.target_lock_max_shift_px <= 0:
        parser.error("--target-lock-max-shift-px must be positive")
    if args.target_lock_missed_frames < 0:
        parser.error("--target-lock-missed-frames cannot be negative")
    if args.uart_baud <= 0:
        parser.error("--uart-baud must be positive")
    return args


def inspect_hef(model_path: Path) -> ModelInfo:
    """Read and validate the parts of a HEF needed by this application."""
    path = model_path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HEF model not found: {path}")

    hef = HEF(str(path))
    inputs = hef.get_input_vstream_infos()
    outputs = hef.get_output_vstream_infos()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(
            "This program requires a HEF with exactly one input and one output; "
            f"found {len(inputs)} input(s) and {len(outputs)} output(s)."
        )

    input_info = inputs[0]
    output_info = outputs[0]
    if len(input_info.shape) != 3 or input_info.shape[2] != 3:
        raise RuntimeError(
            f"Expected an NHWC three-channel input, got {input_info.shape}."
        )
    if input_info.format.type != FormatType.UINT8:
        raise RuntimeError(
            f"Expected a UINT8 HEF input, got {input_info.format.type}."
        )
    if output_info.format.order != FormatOrder.HAILO_NMS_BY_CLASS:
        raise RuntimeError(
            "The HEF must contain Hailo NMS-by-class post-processing; "
            f"got {output_info.format.order}."
        )

    nms_shape = output_info.nms_shape
    height, width, channels = map(int, input_info.shape)
    return ModelInfo(
        path=path,
        input_name=input_info.name,
        output_name=output_info.name,
        input_height=height,
        input_width=width,
        input_channels=channels,
        class_count=int(nms_shape.number_of_classes),
        max_boxes_per_class=int(nms_shape.max_bboxes_per_class),
    )


def normalize_label(name: str) -> str:
    """Normalize a model label for exact, case-insensitive policy matching."""
    return " ".join(name.casefold().split())


def labels_from_json(path: Path, expected_count: int) -> tuple[str, ...]:
    """Load a label array and remove one conventional background placeholder."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid label JSON {path}: {exc}") from exc

    raw_labels = document.get("labels") if isinstance(document, dict) else document
    if not isinstance(raw_labels, list) or not all(
        isinstance(label, str) for label in raw_labels
    ):
        raise RuntimeError(
            f"Label JSON {path} must contain a string array named 'labels'."
        )

    names = tuple(label.strip() for label in raw_labels if label.strip())
    placeholder_names = {"background", "unlabeled", "unknown"}
    if (
        len(names) == expected_count + 1
        and normalize_label(names[0]) in placeholder_names
    ):
        names = names[1:]
    return names


def load_names(specification: str | None, expected_count: int) -> tuple[str, ...]:
    """Load labels from JSON, a line file, or a comma-separated value."""
    candidate = (
        DEFAULT_LABELS
        if specification is None
        else Path(specification).expanduser()
    )
    if candidate.is_file():
        if candidate.suffix.casefold() == ".json":
            names = labels_from_json(candidate, expected_count)
        else:
            names = tuple(
                line.strip()
                for line in candidate.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )
    elif specification is not None and (
        "," in specification or expected_count == 1
    ):
        names = tuple(
            name.strip() for name in specification.split(",") if name.strip()
        )
    else:
        raise FileNotFoundError(
            f"Label file not found: {candidate}. "
            "You can also pass comma-separated names."
        )

    if len(names) != expected_count:
        raise RuntimeError(
            f"The HEF contains {expected_count} classes, but --names supplied "
            f"{len(names)} labels. Use labels in the exact model class order."
        )
    return names


def excluded_target_class_ids(names: Sequence[str]) -> frozenset[int]:
    """Resolve every required do-not-grip label and fail closed if one is absent."""
    class_ids_by_name = {
        normalize_label(name): class_id for class_id, name in enumerate(names)
    }
    missing = REQUIRED_EXCLUDED_TARGET_LABELS.difference(class_ids_by_name)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise RuntimeError(
            "Target safety configuration is incomplete; required excluded "
            f"label(s) not found: {missing_text}"
        )
    return frozenset(
        class_ids_by_name[label] for label in REQUIRED_EXCLUDED_TARGET_LABELS
    )


def filter_target_candidates(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    excluded_class_ids: Collection[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove penalty objects before nearest-target selection and tracking."""
    if not len(class_ids) or not excluded_class_ids:
        return boxes, scores, class_ids
    eligible = ~np.isin(class_ids, tuple(excluded_class_ids))
    return boxes[eligible], scores[eligible], class_ids[eligible]


def scan_hailo_devices() -> list[str]:
    """Return PCIe Hailo device identifiers visible to HailoRT."""
    try:
        return [str(device_id) for device_id in Device.scan()]
    except HailoRTException as exc:
        raise RuntimeError(f"Could not scan for the Hailo device: {exc}") from exc


def no_device_message() -> str:
    return (
        "找不到 Hailo 裝置（/dev/hailo0 尚未就緒）。請先執行：\n"
        f"  cd {ROOT}\n"
        "  sudo ./install_hailo_driver_ubuntu.sh\n"
        "安裝完成後重新開機，再執行 --check。"
    )


class HailoYolo:
    """A reusable one-frame HailoRT inference session."""

    def __init__(self, model: ModelInfo) -> None:
        self.model = model
        self._vdevice: VDevice | None = None
        self._config_context = None
        self._configured_model = None
        self._infer_model = None

        try:
            params = VDevice.create_params()
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
            params.group_id = "SHARED"
            self._vdevice = VDevice(params)
            self._infer_model = self._vdevice.create_infer_model(str(model.path))
            self._infer_model.set_batch_size(1)
            self._infer_model.input(model.input_name).set_format_type(FormatType.UINT8)
            self._infer_model.output(model.output_name).set_format_type(FormatType.FLOAT32)
            self._config_context = self._infer_model.configure()
            self._configured_model = self._config_context.__enter__()
            self._configured_model.set_scheduler_priority(0)
        except Exception:
            self.close()
            raise

    def infer(self, tensor: np.ndarray) -> list[np.ndarray]:
        expected_shape = (
            self.model.input_height,
            self.model.input_width,
            self.model.input_channels,
        )
        if tensor.shape != expected_shape or tensor.dtype != np.uint8:
            raise ValueError(
                f"Hailo input must be UINT8 {expected_shape}, got "
                f"{tensor.dtype} {tensor.shape}."
            )
        if self._configured_model is None or self._infer_model is None:
            raise RuntimeError("The Hailo inference session is closed.")

        output_shape = self._infer_model.output(self.model.output_name).shape
        output_buffer = np.empty(output_shape, dtype=np.float32)
        bindings = self._configured_model.create_bindings(
            input_buffers={self.model.input_name: np.ascontiguousarray(tensor)},
            output_buffers={self.model.output_name: output_buffer},
        )
        self._configured_model.wait_for_async_ready(
            timeout_ms=INFERENCE_TIMEOUT_MS,
            frames_count=1,
        )
        self._configured_model.run([bindings], INFERENCE_TIMEOUT_MS)
        return bindings.output(self.model.output_name).get_buffer()

    def close(self) -> None:
        if self._config_context is not None:
            self._config_context.__exit__(None, None, None)
            self._config_context = None
            self._configured_model = None
        if self._vdevice is not None:
            self._vdevice.release()
            self._vdevice = None

    def __enter__(self) -> "HailoYolo":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def letterbox(
    image: np.ndarray,
    output_height: int,
    output_width: int,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize with unchanged aspect ratio and pad to the HEF input shape."""
    height, width = image.shape[:2]
    scale = min(output_height / height, output_width / width)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))

    if (resized_width, resized_height) != (width, height):
        image = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )

    pad_width = output_width - resized_width
    pad_height = output_height - resized_height
    left = pad_width // 2
    top = pad_height // 2
    padded = np.full(
        (output_height, output_width, 3),
        (114, 114, 114),
        dtype=np.uint8,
    )
    padded[top : top + resized_height, left : left + resized_width] = image
    return padded, scale, (left, top)


def preprocess(
    frame: np.ndarray,
    model: ModelInfo,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    padded, scale, padding = letterbox(
        frame,
        model.input_height,
        model.input_width,
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8), scale, padding


def normalize_nms_output(
    output: object,
    class_count: int,
) -> list[np.ndarray]:
    """Normalize pyHailoRT's per-class or TF-like NMS representation."""
    if isinstance(output, (list, tuple)):
        classes = list(output)
    else:
        array = np.asarray(output)
        if array.dtype == object and array.ndim == 1:
            classes = list(array)
        elif array.ndim == 3 and array.shape[0] == class_count:
            if array.shape[1] == 5:
                classes = [array[index].T for index in range(class_count)]
            elif array.shape[2] == 5:
                classes = [array[index] for index in range(class_count)]
            else:
                raise RuntimeError(f"Unexpected Hailo NMS output shape: {array.shape}")
        else:
            raise RuntimeError(f"Unexpected Hailo NMS output shape: {array.shape}")

    if len(classes) != class_count:
        raise RuntimeError(
            f"Hailo returned {len(classes)} class outputs; expected {class_count}."
        )

    normalized: list[np.ndarray] = []
    for detections in classes:
        array = np.asarray(detections, dtype=np.float32)
        if array.size == 0:
            normalized.append(np.empty((0, 5), dtype=np.float32))
            continue
        if array.ndim == 1 and array.size % 5 == 0:
            array = array.reshape(-1, 5)
        if array.ndim != 2 or array.shape[1] < 5:
            raise RuntimeError(f"Unexpected per-class detection shape: {array.shape}")
        normalized.append(array[:, :5])
    return normalized


def postprocess(
    output: object,
    original_shape: Sequence[int],
    model: ModelInfo,
    scale: float,
    padding: tuple[int, int],
    conf_threshold: float,
    max_detections: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter the HEF NMS result and map normalized boxes to the camera frame."""
    per_class = normalize_nms_output(output, model.class_count)
    all_boxes: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_classes: list[np.ndarray] = []

    for class_id, detections in enumerate(per_class):
        if not len(detections):
            continue
        finite = np.isfinite(detections).all(axis=1)
        valid = finite & (detections[:, 4] > conf_threshold)
        detections = detections[valid]
        if not len(detections):
            continue

        # Hailo NMS boxes are normalized as [y_min, x_min, y_max, x_max].
        boxes = detections[:, [1, 0, 3, 2]].astype(np.float32, copy=True)
        boxes[:, [0, 2]] *= model.input_width
        boxes[:, [1, 3]] *= model.input_height
        all_boxes.append(boxes)
        all_scores.append(detections[:, 4].astype(np.float32, copy=False))
        all_classes.append(np.full(len(detections), class_id, dtype=np.int64))

    if not all_boxes:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int64),
        )

    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    class_ids = np.concatenate(all_classes)
    left, top = padding
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale

    height, width = original_shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)
    nonempty = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[nonempty]
    scores = scores[nonempty]
    class_ids = class_ids[nonempty]

    order = np.argsort(scores)[::-1][:max_detections]
    return boxes[order], scores[order], class_ids[order]


def box_iou(reference: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Return intersection-over-union between one box and every candidate."""
    intersection_x1 = np.maximum(reference[0], boxes[:, 0])
    intersection_y1 = np.maximum(reference[1], boxes[:, 1])
    intersection_x2 = np.minimum(reference[2], boxes[:, 2])
    intersection_y2 = np.minimum(reference[3], boxes[:, 3])
    intersection = np.maximum(0.0, intersection_x2 - intersection_x1) * np.maximum(
        0.0,
        intersection_y2 - intersection_y1,
    )
    reference_area = max(
        0.0,
        float((reference[2] - reference[0]) * (reference[3] - reference[1])),
    )
    box_areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0,
        boxes[:, 3] - boxes[:, 1],
    )
    union = reference_area + box_areas - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )


def target_from_index(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    frame_shape: Sequence[int],
    index: int,
    class_id_override: int | None = None,
) -> TargetSelection:
    """Build controller measurements for one selected detection."""
    frame_height = int(frame_shape[0])
    frame_width = int(frame_shape[1])
    image_center_x = (frame_width - 1) / 2.0
    image_center_y = (frame_height - 1) / 2.0
    half_width = max(frame_width / 2.0, 1.0)
    half_diagonal = max(np.hypot(frame_width, frame_height) / 2.0, 1.0)
    center_x_value = float((boxes[index, 0] + boxes[index, 2]) / 2.0)
    center_y_value = float((boxes[index, 1] + boxes[index, 3]) / 2.0)
    x1, y1, x2, y2 = np.rint(boxes[index]).astype(int)
    center_x = int(round(center_x_value))
    center_y = int(round(center_y_value))
    horizontal_offset_px = center_x_value - image_center_x
    horizontal_error = float(
        np.clip(horizontal_offset_px / half_width, -1.0, 1.0)
    )
    center_distance = float(
        np.hypot(
            center_x_value - image_center_x,
            center_y_value - image_center_y,
        )
        / half_diagonal
    )
    bbox_height = max(0, y2 - y1)
    return TargetSelection(
        detection_index=index,
        class_id=(
            int(class_ids[index])
            if class_id_override is None
            else class_id_override
        ),
        confidence=float(scores[index]),
        bbox=(x1, y1, x2, y2),
        center=(center_x, center_y),
        area=max(0, (x2 - x1) * (y2 - y1)),
        height=bbox_height,
        horizontal_offset_px=horizontal_offset_px,
        horizontal_error=horizontal_error,
        center_distance=center_distance,
    )


def select_nearest_target(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    frame_shape: Sequence[int],
) -> TargetSelection | None:
    """Use the largest detection box as the nearest monocular-camera target."""
    if not len(boxes):
        return None

    box_areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0,
        boxes[:, 3] - boxes[:, 1],
    )
    if float(np.max(box_areas)) <= 0:
        return None

    frame_height = int(frame_shape[0])
    frame_width = int(frame_shape[1])
    image_center = np.array(
        [(frame_width - 1) / 2.0, (frame_height - 1) / 2.0],
        dtype=np.float32,
    )
    centers = np.column_stack(
        (
            (boxes[:, 0] + boxes[:, 2]) / 2.0,
            (boxes[:, 1] + boxes[:, 3]) / 2.0,
        )
    )
    center_distances = np.linalg.norm(centers - image_center, axis=1)
    # Area is the depth proxy. Center distance and confidence only break ties.
    index = max(
        range(len(boxes)),
        key=lambda candidate: (
            float(box_areas[candidate]),
            -float(center_distances[candidate]),
            float(scores[candidate]),
        ),
    )
    return target_from_index(
        boxes,
        scores,
        class_ids,
        frame_shape,
        index,
    )


def target_control_state(
    target: TargetSelection,
    align_threshold_px: float,
    stop_area_threshold: int,
    stop_height_threshold: int,
) -> tuple[str, int]:
    """Map target measurements to the lower controller's motion state."""
    area_reached = (
        stop_area_threshold > 0 and target.area >= stop_area_threshold
    )
    height_reached = (
        stop_height_threshold > 0 and target.height >= stop_height_threshold
    )
    if area_reached or height_reached:
        return "STOP_GRIP", 0
    if target.horizontal_offset_px > align_threshold_px:
        return "TURN_RIGHT", 0
    if target.horizontal_offset_px < -align_threshold_px:
        return "TURN_LEFT", 0
    return "FORWARD_X_POSITIVE", 1


def format_target_output(
    target: TargetSelection | None,
    align_threshold_px: float,
    stop_area_threshold: int,
    stop_height_threshold: int,
    excluded_class_ids: Collection[int] = (),
) -> str:
    """Build one stable CSV control line for terminal and UART output."""
    if target is None or target.class_id in excluded_class_ids:
        return "NO_TARGET"
    state, forward_x = target_control_state(
        target,
        align_threshold_px,
        stop_area_threshold,
        stop_height_threshold,
    )
    return (
        f"TARGET,{target.class_id},{target.horizontal_offset_px:+.1f},"
        f"{target.horizontal_error:+.3f},{target.area},{target.height},"
        f"{forward_x:+d},{state},{target.confidence:.3f}"
    )


def apply_brightness(frame: np.ndarray, gain: float) -> np.ndarray:
    """Scale pixel intensities so an over-exposed picture looks darker."""
    if gain == 1.0:
        return frame
    return cv2.convertScaleAbs(frame, alpha=gain, beta=0.0)


def draw_detections(
    frame: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    names: Sequence[str],
    excluded_class_ids: Collection[int] = (),
) -> None:
    line_width = max(2, round(sum(frame.shape[:2]) / 700))
    font_scale = max(0.5, line_width / 3)
    frame_width = frame.shape[1]
    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = np.rint(box).astype(int)
        class_index = int(class_id)
        excluded = class_index in excluded_class_ids
        color = (
            EXCLUDED_TARGET_COLOR
            if excluded
            else COLORS[class_index % len(COLORS)]
        )
        label_prefix = "EXCLUDED: " if excluded else ""
        label = f"{label_prefix}{names[class_index]} {score:.2f}"
        if excluded:
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                EXCLUDED_TARGET_OUTLINE_COLOR,
                line_width + 4,
                cv2.LINE_AA,
            )
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_width, cv2.LINE_AA)
        if excluded:
            for start, end in (
                ((x1, y1), (x2, y2)),
                ((x1, y2), (x2, y1)),
            ):
                cv2.line(
                    frame,
                    start,
                    end,
                    EXCLUDED_TARGET_OUTLINE_COLOR,
                    line_width + 3,
                    cv2.LINE_AA,
                )
                cv2.line(
                    frame,
                    start,
                    end,
                    color,
                    line_width,
                    cv2.LINE_AA,
                )
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            max(1, line_width - 1),
        )
        label_x = int(np.clip(x1, 0, max(0, frame_width - text_width - 4)))
        label_y = max(y1, text_height + baseline + 4)
        cv2.rectangle(
            frame,
            (label_x, label_y - text_height - baseline - 4),
            (label_x + text_width + 4, label_y),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label,
            (label_x + 2, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, line_width - 1),
            cv2.LINE_AA,
        )


def draw_selected_target(
    frame: np.ndarray,
    target: TargetSelection | None,
    names: Sequence[str],
) -> None:
    """Draw an unmistakable overlay around the currently tracked target."""
    if target is None:
        label = "NO TARGET OUTPUT"
        font_scale = max(0.7, sum(frame.shape[:2]) / 1_600)
        thickness = max(2, round(sum(frame.shape[:2]) / 700))
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
        )
        cv2.rectangle(
            frame,
            (8, 8),
            (28 + text_width, 28 + text_height + baseline),
            SELECTED_TARGET_OUTLINE_COLOR,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label,
            (18, 20 + text_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return

    frame_height, frame_width = frame.shape[:2]
    x1, y1, x2, y2 = target.bbox
    x1 = int(np.clip(x1, 0, frame_width - 1))
    y1 = int(np.clip(y1, 0, frame_height - 1))
    x2 = int(np.clip(x2, 0, frame_width - 1))
    y2 = int(np.clip(y2, 0, frame_height - 1))
    center_x = int(np.clip(target.center[0], 0, frame_width - 1))
    center_y = int(np.clip(target.center[1], 0, frame_height - 1))
    image_center = ((frame_width - 1) // 2, (frame_height - 1) // 2)

    line_width = max(3, round(sum(frame.shape[:2]) / 500))
    outline_width = line_width + 4
    cv2.line(
        frame,
        image_center,
        (center_x, center_y),
        SELECTED_TARGET_OUTLINE_COLOR,
        line_width + 3,
        cv2.LINE_AA,
    )
    cv2.line(
        frame,
        image_center,
        (center_x, center_y),
        SELECTED_TARGET_COLOR,
        line_width,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        SELECTED_TARGET_OUTLINE_COLOR,
        outline_width,
        cv2.LINE_AA,
    )
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        SELECTED_TARGET_COLOR,
        line_width,
        cv2.LINE_AA,
    )

    marker_radius = max(8, line_width * 3)
    cv2.circle(
        frame,
        (center_x, center_y),
        marker_radius,
        SELECTED_TARGET_OUTLINE_COLOR,
        line_width + 3,
        cv2.LINE_AA,
    )
    cv2.circle(
        frame,
        (center_x, center_y),
        marker_radius,
        SELECTED_TARGET_COLOR,
        line_width,
        cv2.LINE_AA,
    )

    class_name = (
        names[target.class_id]
        if 0 <= target.class_id < len(names)
        else f"class {target.class_id}"
    )
    label = f"OUTPUT: {class_name} {target.confidence:.2f}"
    font_scale = max(0.65, line_width / 3.0)
    text_thickness = max(2, line_width - 1)
    (text_width, text_height), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_thickness,
    )
    available_text_width = max(1, frame_width - 32)
    if text_width > available_text_width:
        font_scale = max(
            0.45,
            font_scale * available_text_width / text_width,
        )
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_thickness,
        )
    label_height = text_height + baseline + 12
    label_width = text_width + 16
    label_x = int(np.clip(x1, 0, max(0, frame_width - label_width)))
    label_y = y1 - 8
    if label_y - label_height < 0:
        label_y = min(frame_height - 1, y1 + label_height + 8)
    label_top = max(0, label_y - label_height)
    label_bottom = min(frame_height - 1, label_y)
    label_right = min(frame_width - 1, label_x + label_width)
    cv2.rectangle(
        frame,
        (label_x, label_top),
        (label_right, label_bottom),
        SELECTED_TARGET_OUTLINE_COLOR,
        cv2.FILLED,
    )
    cv2.rectangle(
        frame,
        (label_x, label_top),
        (label_right, label_bottom),
        SELECTED_TARGET_COLOR,
        line_width,
        cv2.LINE_AA,
    )
    text_y = max(text_height, label_bottom - baseline - 6)
    cv2.putText(
        frame,
        label,
        (label_x + 8, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        SELECTED_TARGET_COLOR,
        text_thickness,
        cv2.LINE_AA,
    )


def open_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    if not CAMERA_TUNING_AVAILABLE:
        print(
            "Warning: optional camera_tuning package not found; "
            "using basic OpenCV camera settings.",
            file=sys.stderr,
        )
    device_path = camera_settings.camera_device_path(args.camera)
    source: int | str = str(device_path) if device_path is not None else args.camera
    if args.backend == "v4l2":
        capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open camera {args.camera!r}. Try --camera 1 or --backend auto."
        )

    if args.camera_format != "auto":
        fourcc = "MJPG" if args.camera_format == "mjpg" else "YUYV"
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    capture.set(cv2.CAP_PROP_FPS, args.camera_fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    settings_result = camera_settings.apply_v4l2_profile(capture, args)
    failures = camera_settings.failed_settings(settings_result)
    if failures:
        print(f"Warning: unsupported camera controls: {failures}", file=sys.stderr)
    return capture


def create_writer(
    path: Path,
    capture: cv2.VideoCapture,
    frame: np.ndarray,
) -> cv2.VideoWriter:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {path}")
    return writer


def print_model_info(model: ModelInfo, names: Sequence[str]) -> None:
    print(f"HEF: {model.path}")
    print(
        f"Input: {model.input_name} | "
        f"{model.input_width}x{model.input_height} RGB UINT8"
    )
    print(
        f"Output: {model.output_name} | Hailo NMS | "
        f"classes={model.class_count} | labels={len(names)}"
    )
    print(f"Labels: {', '.join(names)}")


def main() -> int:
    args = parse_args()
    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    engine: HailoYolo | None = None
    uart: UartOutput | None = None
    frame_count = 0
    smooth_fps = 0.0
    last_target_output = float("-inf")
    target_tracker = TargetTracker(
        max_center_shift_px=args.target_lock_max_shift_px,
        max_missed_frames=args.target_lock_missed_frames,
    )

    try:
        if args.list_uart:
            print_uart_scan(scan_uart_ports())
            return 0

        resolved_uart_port = resolve_uart_port(args.uart_port)
        if resolved_uart_port is not None and args.target_output_fps == 0:
            raise RuntimeError(
                "UART output requires --target-output-fps greater than 0"
            )

        model = inspect_hef(args.model)
        names = load_names(args.names, model.class_count)
        excluded_class_ids = excluded_target_class_ids(names)
        print_model_info(model, names)
        excluded_description = ", ".join(
            f"{class_id}={names[class_id]}"
            for class_id in sorted(excluded_class_ids)
        )
        print(
            "Target safety: never select or output excluded classes: "
            f"{excluded_description}"
        )

        devices = scan_hailo_devices()
        if not devices:
            raise RuntimeError(no_device_message())
        print(f"Hailo device: {', '.join(devices)}")
        if resolved_uart_port is not None:
            uart = UartOutput(resolved_uart_port, args.uart_baud)
            if DEFAULT_UART_READY_DELAY_SECONDS > 0:
                time.sleep(DEFAULT_UART_READY_DELAY_SECONDS)
            uart.send("NO_TARGET")
            print(
                f"GPIO UART: {uart.port} | {uart.baud} baud | 8N1 | "
                "Arduino Due Serial1"
            )
            print("Due feedback: incoming Serial1.println() lines use 'DUE>'")
        if args.check:
            print("Environment check: OK")
            return 0

        engine = HailoYolo(model)
        capture = open_camera(args)
        print(
            f"Camera: {args.camera} | inference: Raspberry Pi AI HAT+ | "
            f"brightness x{args.brightness:.2f}"
        )
        print(
            "Target CSV: TARGET,class_id,horizontal_offset_px,"
            "horizontal_offset_normalized,area_px2,height_px,"
            "forward_x,state,confidence"
        )
        if args.stop_area_threshold == 0 and args.stop_height_threshold == 0:
            print(
                f"Control: align=+/-{args.align_threshold_px:g}px | "
                "distance stop=external ultrasonic sensor"
            )
        else:
            print(
                f"Control thresholds: align=+/-{args.align_threshold_px:g}px | "
                f"stop area={args.stop_area_threshold}px2 | "
                f"stop height={args.stop_height_threshold}px"
            )
        print(
            "Target selection: exclude penalty classes first, select the largest "
            "remaining box (nearest depth proxy), then keep the same object "
            f"locked for {args.target_lock_missed_frames} missed frame(s)"
        )
        if not args.no_display:
            print(
                "Windows: all detections | output target only; "
                "keys: q/Esc = quit, s = save snapshot"
            )
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, *DISPLAY_SIZE)
            cv2.moveWindow(WINDOW_NAME, 0, 0)
            cv2.namedWindow(TARGET_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TARGET_WINDOW_NAME, *TARGET_DISPLAY_SIZE)
            cv2.moveWindow(TARGET_WINDOW_NAME, DISPLAY_SIZE[0], 0)

        while True:
            started = time.perf_counter()
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError("Camera stopped returning frames")

            tensor, scale, padding = preprocess(frame, model)
            output = engine.infer(tensor)
            boxes, scores, class_ids = postprocess(
                output,
                frame.shape,
                model,
                scale,
                padding,
                args.conf,
                args.max_det,
            )
            target_boxes, target_scores, target_class_ids = (
                filter_target_candidates(
                    boxes,
                    scores,
                    class_ids,
                    excluded_class_ids,
                )
            )
            target = target_tracker.update(
                target_boxes,
                target_scores,
                target_class_ids,
                frame.shape,
            )
            if args.target_output_fps > 0:
                target_output_interval = 1.0 / args.target_output_fps
                if started - last_target_output >= target_output_interval:
                    target_message = format_target_output(
                        target,
                        args.align_threshold_px,
                        args.stop_area_threshold,
                        args.stop_height_threshold,
                        excluded_class_ids,
                    )
                    if not args.no_terminal_target:
                        print(target_message, flush=True)
                    if uart is not None:
                        uart.send(target_message)
                    last_target_output = started

            if uart is not None:
                for due_message in uart.receive_lines():
                    print(f"DUE> {due_message}", flush=True)

            # Darken only what is shown or recorded; inference already ran on the
            # untouched camera frame, so detection accuracy is unaffected.
            frame = apply_brightness(frame, args.brightness)
            target_frame = frame.copy()
            draw_detections(
                frame,
                boxes,
                scores,
                class_ids,
                names,
                excluded_class_ids,
            )
            draw_selected_target(target_frame, target, names)

            elapsed = max(time.perf_counter() - started, 1e-9)
            current_fps = 1.0 / elapsed
            smooth_fps = (
                current_fps
                if smooth_fps == 0
                else 0.9 * smooth_fps + 0.1 * current_fps
            )
            cv2.putText(
                frame,
                f"FPS {smooth_fps:.1f} | objects {len(boxes)} | "
                f"excluded {len(boxes) - len(target_boxes)}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (50, 255, 50),
                2,
                cv2.LINE_AA,
            )

            if args.save:
                if writer is None:
                    writer = create_writer(args.save, capture, frame)
                writer.write(frame)

            frame_count += 1
            if args.max_frames and frame_count >= args.max_frames:
                break

            if not args.no_display:
                display_frame = cv2.resize(
                    frame,
                    DISPLAY_SIZE,
                    interpolation=cv2.INTER_CUBIC,
                )
                target_display_frame = cv2.resize(
                    target_frame,
                    TARGET_DISPLAY_SIZE,
                    interpolation=cv2.INTER_CUBIC,
                )
                cv2.imshow(WINDOW_NAME, display_frame)
                cv2.imshow(TARGET_WINDOW_NAME, target_display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    snapshot = ROOT / f"snapshot_hailo_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(snapshot), frame)
                    print(f"Saved snapshot: {snapshot}")

    except KeyboardInterrupt:
        print("\nStopped by user")
    except (FileNotFoundError, ValueError, RuntimeError, HailoRTException, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if uart is not None:
            try:
                uart.send("NO_TARGET")
            except RuntimeError:
                pass
            uart.close()
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if engine is not None:
            engine.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
