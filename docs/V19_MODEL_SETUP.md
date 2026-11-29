# VisionAssist V19 Model Setup

## Required object detector

The V19 production detector expects:

    models/yolo11s.pt

Expected SHA-256:

    85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5

The detector verifies the model file hash before loading.
A different model file must not be substituted silently.

## Obtain the model

Use the official Ultralytics YOLO11s detection weights
from the Ultralytics distribution.

Official project:
https://github.com/ultralytics/ultralytics

The exact downloaded file must match the expected hash.

If the hash differs, stop and review the model version.
Do not disable the integrity check.

## Verify the model on Windows

From the project root in PowerShell:

    Get-FileHash .\models\yolo11s.pt -Algorithm SHA256

## Runtime environment

The tested environment used:

- Windows 11
- Python 3.13.9
- PyTorch 2.14.0 CPU
- Ultralytics 8.4.157
- OpenCV 4.14.0
- Intel Core i5-10300H
- CPU inference with four PyTorch threads

These are tested environment details, not a complete
dependency lockfile.

The existing MiDaS, Ollama and Windows TTS dependencies
remain required for their respective pipeline components.

## Launch

Activate the existing Python virtual environment.

From the project root:

    python -m computer_vision.live_camera

Press SPACE to capture a frame.
Press Q to quit.

The first detector inference may take longer because
the model is initialized lazily.

## Confidence policy

Calling detect_objects(image_path) applies the optimized
class-specific confidence policy.

Calling detect_objects(image_path, confidence=0.50)
uses the explicitly supplied global threshold.

## Safety restrictions

This remains a restricted academic prototype.

Do not rely on its warnings for real-world mobility.
Movement authorization remains disabled.

## Reproducibility limitations

Model weights and local evaluation datasets are not
included in the public repository.

A complete fresh-install reproduction has not yet
been verified.
