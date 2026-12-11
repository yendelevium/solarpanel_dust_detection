import argparse
from importlib import import_module
from pathlib import Path
import sys
import time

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
    """Prepares ROI for prediction."""
    import cv2
    import numpy as np
    import tensorflow as tf

    rgb_roi = cv2.cvtColor(roi_img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb_roi, img_size)
    input_tensor = preprocess_fn(tf.cast(np.expand_dims(resized, axis=0), tf.float32))
    pred = model.predict(input_tensor, verbose=0)[0][0]
    predicted_class = "Dusty" if pred > 0.5 else "Clean"
    confidence = pred if pred > 0.5 else 1.0 - pred
    return predicted_class, confidence

def locate_solar_panel(frame):
    """Contours-based panel detection."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    kernel = np.ones((5,5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
        
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest_contour = contours[0]
    
    if cv2.contourArea(largest_contour) < 5000: return None
        
    x, y, w, h = cv2.boundingRect(largest_contour)
    return (x, y, w, h)

def process_video_headless(input_video_path, output_video_path, model, preprocess_fn, img_size):
    """Processes video and saves output with tracking overlay."""
    import cv2

    cap = cv2.VideoCapture(input_video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    print(f"Processing {total_frames} frames from {input_video_path}...")
    start_time = time.time()
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
            
        bbox = locate_solar_panel(frame)
        if bbox:
            x, y, w, h = bbox
            roi = frame[y:y+h, x:x+w]
            if w > 50 and h > 50:
                label, confidence = predict_on_roi(roi, model, preprocess_fn, img_size)
                color = (0, 0, 255) # Red for Dusty
                if label == "Clean": color = (0, 255, 0) # Green for Clean

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                text = f"{label} ({confidence:.2f})"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                # Position background rectangle and text INSIDE the bounding box (top-left)
                cv2.rectangle(frame, (x, y), (x + tw + 10, y + th + 10), color, -1)
                cv2.putText(frame, text, (x + 5, y + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        out.write(frame)
        frame_count += 1
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            print(f"Processed {frame_count}/{total_frames} frames... ({elapsed:.2f}s elapsed)")

    cap.release()
    out.release()
    print(f"\nSaved result to: {output_video_path}")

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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify solar panel footage as Clean or Dusty.")
    parser.add_argument("video", nargs="?", type=Path, default=DEFAULT_INPUT, help="input video path")
    parser.add_argument(
        "--model", action="append", choices=MODELS_CONFIG,
        help="model to run (repeat to select several, defaults to all four)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="destination for annotated videos (defaults to the repository's Output Video directory)",
    )
    args = parser.parse_args(argv)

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
        destination = args.output_dir / f"{args.video.stem}_{name}.mp4"
        try:
            require_asset(checkpoint, "Model checkpoint")
            model = load_model(tf, config, checkpoint)
            application = import_module(f"tensorflow.keras.applications.{config['application']}")
            process_video_headless(
                str(args.video), str(destination), model, application.preprocess_input, config["img_size"]
            )
        except (ImportError, OSError, ValueError, RuntimeError, cv2.error) as error:
            print(f"{name}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
