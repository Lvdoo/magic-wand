// Généré automatiquement par ml_project/export_esp32.py
// Ne pas modifier à la main. Paramètres lus dans le .tflite.
#pragma once

#define MODEL_NAME "cnn1d"
#define MODEL_SEQ_LEN 50
#define MODEL_N_FEATURES 6
#define MODEL_N_CLASSES 6
// Normalisation z-score calculée sur 2 s (200 échantillons à 100 Hz),
// puis on garde les 50 derniers (comme à l'entraînement).
#define MODEL_NORM_WINDOW 200

// Quantification de l'entrée : q = round(x / scale) + zero_point
#define MODEL_INPUT_SCALE 7.3744922876e-02f
#define MODEL_INPUT_ZERO_POINT -39
// Quantification de la sortie : x = (q - zero_point) * scale
#define MODEL_OUTPUT_SCALE 3.9062500000e-03f
#define MODEL_OUTPUT_ZERO_POINT -128

static const char *const MODEL_CLASS_NAMES[MODEL_N_CLASSES] = {"bruit", "cercle", "eclair", "expe", "huit", "triangle"};
