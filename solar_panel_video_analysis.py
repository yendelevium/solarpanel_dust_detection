import argparse
from contextlib import nullcontext
from csv import writer as csv_writer
from errno import EEXIST, ENOTEMPTY
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from video_summary import DEFAULT_DUST_THRESHOLD, VideoSummary

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "Solar Panel Videos" / "Clean Solar Panel 1.mp4"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "Output Video"


def configure_devices(tf):
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as error:
            print(f"Could not set GPU memory growth: {error}", file=sys.stderr)
    print(f"TensorFlow devices: {', '.join(gpu.name for gpu in gpus) or 'CPU'}")

# ---------------------------------------------------------
# Model Building Functions
# ---------------------------------------------------------

def build_inception_model():
    from tensorflow.keras.applications import InceptionV3
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    
    base_model = InceptionV3(weights=None, include_top=False, input_shape=(299, 299, 3))
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation="sigmoid", dtype="float32")(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer=Adam(5e-5), loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_resnet_model():
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    
    base_model = ResNet50(weights=None, include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation="sigmoid", dtype="float32")(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer=Adam(5e-5), loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_vgg_model():
    from tensorflow.keras.applications import VGG16
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    
    base_model = VGG16(weights=None, include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation="sigmoid", dtype="float32")(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer=Adam(5e-5), loss="binary_crossentropy", metrics=["accuracy"])
    return model

def build_densenet_model():
    from tensorflow.keras.applications import DenseNet121
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam
    
    base_model = DenseNet121(weights=None, include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation="sigmoid", dtype="float32")(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer=Adam(5e-5), loss="binary_crossentropy", metrics=["accuracy"])
    return model

# ---------------------------------------------------------
# Configuration for All Best Models
# ---------------------------------------------------------

MODELS_CONFIG = {
    "inception": {
        "build_fn": build_inception_model,
        "application": "inception_v3",
        "img_size": (299, 299),
        "weights_path": "best_inception_solar.keras",
    },
    "resnet": {
        "build_fn": build_resnet_model,
        "application": "resnet50",
        "img_size": (224, 224),
        "weights_path": "best_resnet_solar.keras",
    },
    "vgg": {
        "build_fn": build_vgg_model,
        "application": "vgg16",
        "img_size": (224, 224),
        "weights_path": "best_vgg_solar.keras",
    },
    "densenet": {
        "build_fn": build_densenet_model,
        "application": "densenet",
        "img_size": (224, 224),
        "weights_path": "best_densenet_solar.keras",
    }
}

# ---------------------------------------------------------
# Video Processing Core Logic
# ---------------------------------------------------------

def predict_on_roi(roi_img, model, preprocess_fn, img_size):
    """Return the sigmoid score for the Dusty class."""
    import cv2
    import numpy as np
    import tensorflow as tf

    rgb_roi = cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb_roi, img_size)
    input_tensor = preprocess_fn(tf.cast(np.expand_dims(resized, axis=0), tf.float32))
    return float(model.predict(input_tensor, verbose=0)[0][0])

def locate_solar_panel(frame):
    """Contours-based panel detection."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < 5000:
        return None
    x, y, width, height = cv2.boundingRect(largest_contour)
    if width <= 50 or height <= 50:
        return None
    return x, y, width, height

def process_video_headless(
    input_video_path, output_video_path, model, preprocess_fn, img_size, *,
    dust_threshold=DEFAULT_DUST_THRESHOLD, frame_csv=None,
):
    """Annotate decoded frames and publish the video after encoding finishes."""
    import cv2

    destination = Path(output_video_path)
    if destination.resolve() == Path(input_video_path).resolve():
        raise ValueError(f"Output video would replace the input: {destination}")

    cap = cv2.VideoCapture(str(input_video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open input video: {input_video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError(f"Input video has no positive frame rate: {input_video_path}")
        summary = VideoSummary(fps, dust_threshold)
        readable, frame = cap.read()
        if not readable:
            raise ValueError(f"Input video has no readable frames: {input_video_path}")
        height, width = frame.shape[:2]

        with TemporaryDirectory(dir=destination.parent) as temporary_dir:
            temporary_video = Path(temporary_dir) / destination.name
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(temporary_video), fourcc, fps, (width, height))
            try:
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create MP4 output: {destination}")
                frame_log = csv_writer(frame_csv) if frame_csv is not None else None
                if frame_log is not None:
                    frame_log.writerow(("frame_number", "time_seconds", "label", "dust_score"))
                print(f"Processing {input_video_path}...")
                start_time = time.monotonic()
                while readable:
                    if frame.shape[:2] != (height, width):
                        raise ValueError(f"Frame {summary.frames + 1} has unexpected dimensions")
                    bbox = locate_solar_panel(frame)
                    dust_score = None
                    if bbox is not None:
                        x, y, roi_width, roi_height = bbox
                        roi = frame[y:y + roi_height, x:x + roi_width]
                        dust_score = predict_on_roi(roi, model, preprocess_fn, img_size)
                    label = summary.record(dust_score)
                    if label is not None:
                        annotate_frame(frame, bbox, label, dust_score)
                    writer.write(frame)
                    if frame_log is not None:
                        timestamp = (summary.frames - 1) / fps
                        frame_log.writerow((summary.frames, f"{timestamp:.6f}", label or "Unclassified", dust_score))
                    if summary.frames % 300 == 0:
                        elapsed = time.monotonic() - start_time
                        print(f"Processed {summary.frames} frames ({elapsed:.1f}s elapsed)")
                    readable, frame = cap.read()
            finally:
                writer.release()

            if not temporary_video.is_file() or temporary_video.stat().st_size == 0:
                raise RuntimeError(f"Video encoder produced no output: {destination}")
            temporary_video.replace(destination)
    finally:
        cap.release()

    return summary.as_dict()


def annotate_frame(frame, bbox, label, dust_score):
    import cv2

    x, y, width, height = bbox
    color = (0, 0, 255) if label == "Dusty" else (0, 255, 0)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 3)
    title = f"{label} (dust {dust_score:.3f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), _ = cv2.getTextSize(title, font, 0.8, 2)
    cv2.rectangle(frame, (x, y), (x + text_width + 10, y + text_height + 10), color, -1)
    cv2.putText(frame, title, (x + 5, y + text_height + 5), font, 0.8, (255, 255, 255), 2)

# ---------------------------------------------------------
# Main Execution Hub
# ---------------------------------------------------------

def require_asset(path, description):
    with path.open("rb") as asset:
        header = asset.read(60)
    if not header:
        raise ValueError(f"{description} is empty: {path}")
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError(f"{description} is a Git LFS pointer: {path}. Fetch the asset with Git LFS.")


def load_model(tf, config, checkpoint):
    try:
        return tf.keras.models.load_model(checkpoint, compile=False)
    except (OSError, ValueError, TypeError) as model_error:
        model = config["build_fn"]()
        try:
            model.load_weights(checkpoint)
        except (OSError, ValueError, TypeError) as weights_error:
            raise RuntimeError(
                f"Failed to load {checkpoint} as a model ({model_error}) "
                f"or as weights ({weights_error})."
            ) from weights_error
        return model


def publish_result(staged_result, output_dir, name):
    """Publish the complete result together and preserve earlier runs."""
    index = 1
    while True:
        destination = output_dir / (name if index == 1 else f"{name}_{index}")
        if not destination.exists() and not destination.is_symlink():
            try:
                return staged_result.rename(destination)
            except OSError as error:
                if error.errno not in (EEXIST, ENOTEMPTY):
                    raise
        index += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify solar panel footage as Clean or Dusty.")
    parser.add_argument("video", nargs="?", type=Path, default=DEFAULT_INPUT, help="input video path")
    parser.add_argument(
        "--model", action="append", choices=MODELS_CONFIG,
        help="model to run (repeat to select several, defaults to all four)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="destination for videos and summaries (defaults to the repository's Output Video directory)",
    )
    parser.add_argument(
        "--dust-threshold", type=float, default=DEFAULT_DUST_THRESHOLD,
        help="label scores above this value Dusty (0 to 1, default: %(default)s)",
    )
    parser.add_argument(
        "--frame-csv", action="store_true", help="also record frame labels and scores in a CSV file",
    )
    args = parser.parse_args(argv)
    if not 0.0 <= args.dust_threshold <= 1.0:
        parser.error("--dust-threshold must be between 0 and 1")

    try:
        require_asset(args.video, "Input video")
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        import cv2
        import numpy as np
        import tensorflow as tf
    except ImportError as error:
        print(f"Could not import an inference dependency: {error}", file=sys.stderr)
        return 1

    print(f"TensorFlow {tf.__version__}, OpenCV {cv2.__version__}, NumPy {np.__version__}")
    configure_devices(tf)

    failed = False
    for name in dict.fromkeys(args.model or MODELS_CONFIG):
        config = MODELS_CONFIG[name]
        checkpoint = PROJECT_DIR / config["weights_path"]
        result_name = f"{args.video.stem}_{name}"
        try:
            require_asset(checkpoint, "Model checkpoint")
            model = load_model(tf, config, checkpoint)
            application = import_module(f"tensorflow.keras.applications.{config['application']}")
            with TemporaryDirectory(dir=args.output_dir) as temporary_dir:
                staged_result = Path(temporary_dir) / "result"
                staged_result.mkdir()
                video_output = staged_result / f"{result_name}.mp4"
                frame_csv = video_output.with_suffix(".csv")
                frame_log = frame_csv.open("w", encoding="utf-8", newline="") if args.frame_csv else nullcontext()
                with frame_log as stream:
                    summary = process_video_headless(
                        args.video, video_output, model, application.preprocess_input, config["img_size"],
                        dust_threshold=args.dust_threshold, frame_csv=stream,
                    )
                report = {
                    "model": name,
                    "input_video": str(args.video.resolve()),
                    "annotated_video": video_output.name,
                    **summary,
                }
                if args.frame_csv:
                    report["frame_csv"] = frame_csv.name
                video_output.with_suffix(".json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                destination = publish_result(staged_result, args.output_dir, result_name)

            counts = summary["frames"]
            print(
                f"{name}: {counts['classified']}/{counts['decoded']} frames classified "
                f"({counts['clean']} Clean, {counts['dusty']} Dusty). Results saved to {destination}"
            )
        except (ImportError, OSError, ValueError, RuntimeError, cv2.error) as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
