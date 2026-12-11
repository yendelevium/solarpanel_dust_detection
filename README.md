# Solar Panel Dust Detection

The video analysis script finds a candidate panel in each frame with OpenCV and classifies the crop as **Clean** or **Dusty**. You can run the InceptionV3, ResNet50, VGG16, and DenseNet121 checkpoints separately or on the same clip. Each model's training notebook is included in the repository.

## Run an analysis

The script uses Python 3.10 or later, TensorFlow, NumPy, and OpenCV with MP4 support. The `best_*_solar.keras` checkpoints and sample MP4 files are stored in Git LFS. If your checkout contains LFS pointers, fetch the specific assets you need. This example fetches the VGG checkpoint and the transition clip.

```sh
git lfs pull --include="best_vgg_solar.keras,Solar Panel Videos/Clean to Dusty.mp4"
```

Run the script from the repository root with a sample clip or your own video path.

```sh
python solar_panel_video_analysis.py "Solar Panel Videos/Clean to Dusty.mp4" --model vgg --frame-csv
```

Repeat `--model` to compare selected checkpoints, or omit it to run all four. The default input is `Solar Panel Videos/Clean Solar Panel 1.mp4`. Use `--output-dir` to change the destination from the repository's `Output Video` directory. When several models are selected, successful results are saved even if another model fails. The command exits with a nonzero status when any selected model fails.

## Read the results

Each completed model run creates a folder such as `Output Video/Clean to Dusty_vgg/`. Reruns use a numbered suffix when that folder already exists. The model run contains these files.

| File | Contents |
| --- | --- |
| `Clean to Dusty_vgg.mp4` | Decoded video frames with the candidate box, label, and Dusty score on classified frames. The output contains video frames only. |
| `Clean to Dusty_vgg.json` | Classification counts and coverage, the Dusty fraction of classified frames, score range and mean, and temporal metrics. |
| `Clean to Dusty_vgg.csv` | Optional log with one row per decoded frame, including its frame number, approximate timestamp, label, and raw Dusty score. Unclassified frames have a blank score. |

Check the classified fraction before comparing Dusty counts. Each frame needs a qualifying contour crop before it can receive a score, so low coverage leaves more of the clip unevaluated. The Dusty fraction uses classified frames as its denominator and is `null` when no frames were classified.

The training notebooks use the class order `Clean`, `Dusty`. A score strictly above `--dust-threshold` is labeled Dusty. The default cutoff is `0.5`, and a score exactly at the cutoff is labeled Clean. The mean distance from the cutoff describes how close the classified scores were to the decision boundary. Treat scores as model outputs and use labeled footage to assess calibration and choose a cutoff. The same cutoff can yield different proportions of Clean and Dusty predictions across checkpoints.

The report counts label changes only between adjacent classified frames. Unclassified frames also break Dusty runs. Frame numbers start at 1, and timestamps start at 0 seconds. Times and run durations use the reported frame rate and are approximate for variable-frame-rate footage. Review short runs, gaps, and apparent transitions in the annotated video. The largest-contour heuristic can select background objects or lose the panel after changes in lighting or framing.

## Earlier benchmark

The previous project README reported these results after fine-tuning on a 512-image validation dataset. The throughput figures were reported on an RTX 4060. Treat them as historical figures, since the current reporting update does not include a fresh benchmark.

| Model | Reported Accuracy | Precision (Dusty) | Inference Speed | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **VGG16** | **86%** | **87%** | 15 FPS | Best for high-precision offline audits. |
| **ResNet50** | **86%** | 85% | **24 FPS** | Best balance for real-time monitoring. |
| **InceptionV3** | 85% | 84% | 20 FPS | Robust multi-scale feature capture. |
| **DenseNet121** | 84% | 81% | 22 FPS | Highest recall for early dust detection. |

Developed for the Neural Networks Case Study on Solar Panels.
