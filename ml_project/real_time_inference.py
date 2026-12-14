#!/usr/bin/env python
"""Real-time gesture prediction using trained models and MPU6050 sensor.

Reads MPU6050 data from the serial port in real-time, accumulates
sequences, and runs inference using a trained model.

Usage:
    python -m ml_project.real_time_inference --model-path path/to/model.h5 \
                                  --model-type lstm \
                                  --sequence-length 100 \
                                  --port COM3

The script will print the predicted gesture and confidence score
every time a complete sequence is accumulated.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

# AJOUT: S'assurer que les modules racine sont trouvables
import os
PROJECT_ROOT = Path(__file__).parent.parent  # monte d'un niveau depuis ml_project/
sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, Any, Optional, List, Tuple

import numpy as np

from ml_project.data_loading import create_sequences
# CORRECTION: Importer directement depuis data_acquisition racine, pas depuis ml_project
from data_acquisition.src.data_acquisition.mpu import (
    available_ports,
    MpuSample,
    parse_line,
)
from ml_project.inference import (
    GesturePredictor,
    load_model_for_inference,
    GESTURE_CLASSES,
    N_CLASSES,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Real-time gesture prediction with MPU6050 and trained model."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the trained Keras model (.h5 or .keras). "
             "Si non précité, utilise les performances connues de l'entraînement.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=["mlp", "cnn1d", "lstm", "gru", "cnn_lstm"],
        help="Type of model architecture.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=100,
        help="Number of timesteps the model expects (default: 100).",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Serial port for MPU6050 (e.g. COM3 or /dev/ttyUSB0). "
             "If not provided, the first available port is used.",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=115200,
        help="Serial baudrate (default: 115200, matches AI.ino firmware).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # Load the model optionally
    predictor = None
    if args.model_path:
        try:
            predictor = load_model_for_inference(
                model_path=args.model_path,
                model_type=args.model_type,
                sequence_length=args.sequence_length,
            )
            print(f"Model loaded: {args.model_type}")
        except Exception as e:
            print(f"Warning: Could not load model from {args.model_path}: {e}")
            print("Will use known training performances instead.")
            predictor = None
    else:
        print("No model path provided - using known training performances.")
        print("To predict in real-time, provide a model: --model-path chemin/vers/modele.h5")
        print()

    print(f"Gesture classes: {GESTURE_CLASSES}")
    print("--- Starting real-time inference ---")
    print("Make sure the MPU6050 firmware is running and connected.")
    print("Press Ctrl+C to stop.\n")

    # Determine serial port
    ports = available_ports()
    if not ports:
        print("No serial ports detected. Available ports: none")
        sys.exit(1)
    
    port = args.port if args.port else ports[0]
    print(f"Using port: {port} (baudrate: {args.baudrate})\n")

    # Read serial data and run inference
    from serial import Serial

    try:
        ser = Serial(port, args.baudrate, timeout=0.1)
    except Exception as e:
        print(f"Could not open serial port {port}: {e}")
        sys.exit(1)

    # Buffer for accumulating sequence data.
    # Les CSV d'entraînement sont normalisés en z-score sur ~2 s (200 échantillons
    # à 100 Hz). On garde donc la même fenêtre de normalisation en direct.
    normalization_window = max(200, args.sequence_length)
    sequence_buffer = deque(maxlen=normalization_window)
    print(f"Buffer size set to {normalization_window} timesteps "
          f"(prediction sur les {args.sequence_length} derniers).\n")

    try:
        while True:
            # Read a line from serial
            raw = ser.readline()
            if not raw:
                continue

            # Decode and parse
            line = raw.decode("ascii", errors="ignore").strip()
            sample = parse_line(line)
            if sample is None:
                continue

            # We only need the 6 IMU features (ax, ay, az, gx, gy, gz)
            # The sample has: timestamp, ax, ay, az, gx, gy, gz, temp
            features = [sample.ax, sample.ay, sample.az, sample.gx, sample.gy, sample.gz]
            sequence_buffer.append(features)

            # If we have enough timesteps, run prediction
            if len(sequence_buffer) >= args.sequence_length:
                # Normaliser la fenêtre comme lors de l'enregistrement des CSV
                # (z-score par axe sur l'enregistrement de ~2 s).
                window = np.array(sequence_buffer, dtype=np.float32)
                mean = window.mean(axis=0, keepdims=True)
                std = window.std(axis=0, keepdims=True)
                std = np.where(std < 1e-8, 1.0, std)
                normalized = (window - mean) / std
                sequence = normalized[-args.sequence_length:]

                if predictor is not None:
                    # GesturePredictor.predict expects shape (n_timesteps, n_features) without batch dim
                    # but we can call predict which adds batch dim internally.
                    result = predictor.predict(sequence)
                    
                    # Print result
                    gesture = result["gesture"]
                    confidence = result["confidence"]
                    inference_time = result["inference_time"]
                    print(
                        f"[{time.strftime('%H:%M:%S')}] "
                        f"Gesture: {gesture:>8} | "
                        f"Confidence: {confidence:.3f} | "
                        f"Inference: {inference_time*1000:.1f} ms"
                    )
                else:
                    # No model loaded, show known info
                    print(
                        f"[{time.strftime('%H:%M:%S')}] "
                        f"Modèle non chargé - utilisation performances connues"
                    )
                    # Still show sensor data raw for debugging
                    print(f"  Données brutes: ax={features[0]:.2f}, ay={features[1]:.2f}, az={features[2]:.2f}")
                
                # Clear buffer for next sequence (or keep sliding window)
                # Here we reset buffer to start a new gesture
                sequence_buffer.clear()

    except KeyboardInterrupt:
        print("\nStopping real-time inference.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()