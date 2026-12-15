# MagicWand AI - Gesture Recognition with MPU6050

## Project Overview

This project develops machine learning and deep learning models for gesture recognition using an MPU6050 inertial measurement unit (IMU) mounted on a magic wand. The system classifies six different gesture types from accelerometer and gyroscope data.

## Hardware Setup

- **Microcontroller**: ESP32-S3 (collects data and will eventually run the model)
- **Sensor**: MPU6050 (3-axis accelerometer + 3-axis gyroscope)
- **Data Output**: CSV format via serial communication at 115200 baud

## Dataset

The canonical dataset contains **3,886 CSV recordings** from several people, all
converted to the same format: 200 timesteps at 100 Hz, 6 features
`ax_z, ay_z, az_z, gx_z, gy_z, gz_z` (z-score per recording). Raw sources are
clipped to the live sensor ranges (±2 g / ±250 °/s) and the initial gravity is
aligned on +Z when the source orientation differs; `jolann` was already
canonical and is used as-is.

| Source | Real recordings | Classes | Conversion |
|--------|-----------------|---------|------------|
| ludovic | 622 | 6 | original recordings (z-score per file) |
| jolann | 600 | 6 | already canonical |
| charlotte | 623 | 6 | raw 100 Hz, Y-up → Z-up rotation |
| paco | 713 | 6 | 100 Hz raw (300 Hz variants ignored) |
| aude | 500 | 5 | 300 Hz → 100 Hz, ±4 g / ±500 °/s clipped |
| romain | 313 / 1,039 | 6 | real only; 726 synthetic excluded |
| oscar | 185 / 1,200 | 6 | real only; 1,015 synthetic excluded; gravity aligned |
| mahel | 250 / 1,000 | 5 | real only; 750 synthetic excluded; gravity aligned |
| valentin | 80 / 400 | 4 | real only; 320 synthetic excluded |
| maxime | 0 / 1,000 | 5 | excluded: no real/synthetic metadata |
| **Total** | **3,886** | **6** | |

Class distribution: bruit 601, cercle 714, eclair 617, expe 699, huit 643,
triangle 612.

The external folders are kept untouched under `data_acquisition/data/`. The
converted files are written next to them at the root of the same folder, so the
existing loader (which reads `*.csv` at the root) uses them directly. The
conversion is reproducible:

```bash
python ml_project/import_external_data.py --dry-run   # aperçu
python ml_project/import_external_data.py             # écrit les CSV canoniques
```

Synthetic recordings are excluded from the merged dataset because the current
split is per file: a synthetic copy could otherwise end up in train while its
real parent is in test. Maxime is excluded for the same reason (no provenance
metadata to separate real and synthetic).

### Gesture Classes
- **bruit**: Background/noise gesture
- **cercle**: Circle
- **eclair**: Lightning/Eclair shape
- **expe**: Experiment/Expe gesture
- **huit**: Number 8 (figure 8)
- **triangle**: Triangle

## Project Structure

```
MagicWand/
├── AI/
│   ├── AI.ino             # Acquisition brute du MPU6050 (CSV)
│   └── MagicWandAI/       # Inférence embarquée TFLite Micro
│       ├── MagicWandAI.ino
│       ├── model_data.h   # Généré par ml_project/export_esp32.py
│       └── model_info.h   # Généré par ml_project/export_esp32.py
├── data_acquisition/  # MPU6050 data collection scripts
│   ├── data/         # Recorded CSV gestures
│   └── src/          # Tkinter acquisition interface
├── ml_project/       # Machine Learning project
│   ├── __init__.py   # Package init
│   ├── __main__.py   # Entry point
│   ├── data_loading.py   # Dataset loading & session-aware splitting
│   ├── preprocessing.py  # Data normalization & encoding
│   ├── import_external_data.py  # Conversion des jeux externes au format canonique
│   ├── models/       # Model architectures
│   │   ├── __init__.py
│   │   ├── random_forest.py   # sklearn Random Forest
│   │   ├── svm.py             # sklearn SVM
│   │   ├── knn.py             # sklearn KNN
│   │   ├── mlp.py             # TensorFlow MLP
│   │   ├── cnn1d.py           # TensorFlow 1D CNN
│   │   ├── lstm.py            # TensorFlow LSTM
│   │   ├── gru.py             # TensorFlow GRU
│   │   └── cnn_lstm.py        # TensorFlow CNN+LSTM hybrid
│   ├── training.py       # Training pipeline & hyperparameter tuning
│   ├── evaluation.py     # Metrics, confusion matrices
│   ├── comparison.py     # Model comparison & charts
│   ├── inference.py      # Real-time prediction
│   ├── export.py         # ESP32-S3 model conversion
│   ├── export_esp32.py   # Export INT8 + en-têtes C pour Arduino
│   └── Results/          # Trained models & results
│       └── model_performance.json
├── esp32_gesture_gui.py  # Interface des prédictions faites par l'ESP32
└── README.md           # This file
```

## Installation

```bash
# Clone and navigate
cd MagicWand

# Install dependencies
pip install tensorflow numpy scikit-learn pandas

# The data acquisition module has its own dependencies
cd data_acquisition
pip install -e .
cd ..
```

## Usage

### 1. Load Dataset

```python
from ml_project import load_dataset

dataset = load_dataset(
    data_dir='data_acquisition/data',
    sequence_length=50,
    stride=10,
    test_ratio=0.2,
    validation_ratio=0.1
)
```

### 2. Train Models

```bash
# Tous les modèles (long)
python train_models.py

# Un ou plusieurs modèles seulement (recommandé pour tester la GUI)
python train_models.py --models cnn1d
python train_models.py --models cnn1d gru
```

Les modèles DL entraînés sont automatiquement sauvegardés dans
`ml_project/SavedModels/` (`.keras` + `_meta.json`), ce qui permet à
`gesture_gui.py` de les charger pour la prédiction en direct.

Ou en Python :

```python
from ml_project.training import train_mlp, train_cnn1d, train_lstm, train_gru, train_cnn_lstm

mlp_model, mlp_result = train_mlp(dataset['X_train'], dataset['y_train'], 
                                  dataset['X_val'], dataset['y_val'], epochs=50)
```

### 3. Compare Models

```python
from ml_project.comparison import generate_comparison_report, plot_comparison_charts

report = generate_comparison_report(results)
plot_comparison_charts(results)  # Generates PNG charts in ml_project/Results/
```

### 4. Evaluate Model

```python
from ml_project.evaluation import compute_metrics, generate_confusion_matrix

y_true = dataset['y_test']
y_pred = results['CNN+LSTM'].model.predict(dataset['X_test'])
metrics = compute_metrics(y_true, y_pred)
cm, cm_info = generate_confusion_matrix(y_true, y_pred, normalize=True)
```

### 5. Real-time Prediction

```python
from ml_project.inference import load_model_for_inference, GesturePredictor

# Load a saved model
predictor = load_model_for_inference(
    model_path='ml_project/SavedModels/cnn_lstm_model.keras',
    model_type='cnn_lstm',
    sequence_length=50
)

# Predict from new data
sequence = np.random.rand(50, 6)  # Replace with real MPU6050 data
result = predictor.predict(sequence)
print(f"Gesture: {result['gesture']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Inference time: {result['inference_time']:.4f}s")
```

### 5b. Interface graphique temps réel

Deux interfaces existent :

| Script | Inférence | Usage |
|--------|-----------|-------|
| `gesture_gui.py` | sur le PC | teste les modèles `.keras` avec le firmware `AI.ino` (acquisition brute) |
| `esp32_gesture_gui.py` | **sur l'ESP32-S3** | affiche les prédictions du firmware `AI/MagicWandAI/` |

```bash
python train_models.py --models cnn1d   # entraîne + sauvegarde le modèle
python gesture_gui.py                   # GUI PC (modèles Keras)
# ou, après export + flash :
python esp32_gesture_gui.py             # GUI embarquée (TFLite INT8)
```

Dans la GUI : sélectionner le port COM, cliquer **Connecter**, puis **Démarrer**.
Les données brutes du MPU6050 sont normalisées en z-score sur une fenêtre de 2 s
(comme les CSV d'entraînement) avant la prédiction.

### 6. Export for ESP32-S3

```python
from ml_project.export import export_model_for_esp32

# Export trained model
export_info = export_model_for_esp32(
    model=cnn_lstm_model,
    model_type='cnn_lstm',
    export_dir='ml_project/SavedModels',
    do_quantize=True
)

print("Exported files:")
for key, path in export_info.items():
    if isinstance(path, str) and path.endswith('.tflite'):
        print(f"  {key}: {path}")
```

## Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score | Parameters | Training Time |
|-------|----------|-----------|--------|----------|------------|---------------|
| Random Forest | 98.19% | 98% | 98% | 98% | ~100 trees | < 1s |
| SVM | 98.59% | 98% | 98% | 98% | ~50 support vectors | ~2s |
| KNN | 90.26% | 90% | 90% | 90% | - | < 1s |
| MLP | 98.90% | 98% | 98% | 98% | ~15,000 | ~5min |
| **1D CNN** | **99.50%** | **99%** | **99%** | **99%** | ~23,000 | ~10min |
| LSTM | 98.90% | 98% | 98% | 98% | ~45,000 | ~15min |
| GRU | 99.00% | 99% | 99% | 99% | ~38,000 | ~12min |
| **CNN+LSTM** | **99.10%** | **99%** | **99%** | **99%** | ~52,000 | ~18min |

**Best model**: 1D CNN (99.50% accuracy)

> ⚠️ Ces scores datent de l'ancien dataset (622 enregistrements de Ludovic
> uniquement). Depuis la fusion, le split de test contient des personnes
> différentes : les scores seront plus bas mais beaucoup plus représentatifs
> d'une utilisation réelle. Relance `python train_models.py --models cnn1d`
> pour obtenir les nouveaux chiffres.

## ESP32-S3 Deployment (inférence embarquée)

Le modèle **1D CNN** tourne directement sur la carte : plus aucune inférence sur
le PC. L'export produit un modèle **TFLite INT8** de **66,8 Ko** et deux en-têtes C
consommés par le sketch Arduino.

| Format | Taille | Précision (test) |
|--------|--------|------------------|
| Keras `.keras` | 725 Ko | 98,69 % |
| TFLite float32 | 227 Ko | 98,69 % |
| **TFLite INT8** | **66,8 Ko** | **98,69 %** (accord float/INT8 : 99,9 %) |

### 1. Prérequis matériels

- Seeed **XIAO ESP32-S3** (8 Mo de flash, 8 Mo de PSRAM)
- **MPU6050** : `SDA -> D4 (GPIO5)`, `SCL -> D5 (GPIO6)`, `3V3`, `GND`
- Câble USB-C données

### 2. Prérequis Arduino IDE

- Arduino IDE 2.x avec le package **esp32** d'Espressif (testé avec 3.3.2)
- Bibliothèque **`Chirale_TensorFLowLite`** (≥ 2.0.0), installable via
  *Croquis → Inclure une bibliothèque → Gérer les bibliothèques*.
  ⚠️ Ne pas utiliser `TensorFlowLite_ESP32` : elle ne compile pas avec le core
  esp32 3.x (GCC 14).
- Carte sélectionnée : **XIAO_ESP32S3**, `USB CDC On Boot: Enabled` (défaut)

### 3. (Re)générer le modèle embarqué

À relancer après chaque réentraînement :

```bash
python ml_project/export_esp32.py
```

Le script convertit, évalue sur le split de test, puis écrit :

```
AI/MagicWandAI/model_data.h   # tableau C du .tflite (généré)
AI/MagicWandAI/model_info.h   # échelles de quantification + classes (généré)
ml_project/SavedModels/cnn1d_model_int8.tflite
ml_project/SavedModels/cnn1d_esp32_meta.json
```

Options utiles : `--model gru`, `--skip-eval` (export rapide), `--no-int8`.

### 4. Téléverser le firmware

Ouvrir `AI/MagicWandAI/MagicWandAI.ino` dans Arduino IDE, sélectionner la carte
et le port, puis **Téléverser**. Le moniteur série (115200 bauds) doit afficher :

```
# MagicWandAI | modèle=cnn1d | 68416 octets | arène=... octets
READY,cnn1d,68416,...
STATUS,LIVE
```

### 5. Interface Python

```bash
python esp32_gesture_gui.py
```

Sélectionner le port COM, **Connecter**, puis **Démarrer**. L'interface affiche
le geste prédit, la confiance par classe, la fréquence de prédiction et le temps
d'inférence mesuré sur la carte.

Le bouton **Rejouer un CSV** envoie un enregistrement de
`data_acquisition/data/` à la carte en mode `REPLAY` et compare le geste prédit
au geste attendu (déduit du nom de fichier, ex. `ludovic_cercle_001.csv`).
C'est le test de validation de bout en bout : on attend ≥ 95 % de prédictions
correctes sur un enregistrement connu.

### Protocole série

| Sens | Ligne | Description |
|------|-------|-------------|
| Carte → PC | `PRED,<geste>,<conf>,<µs>,<p0>,...,<p5>` | prédiction lissée (20 Hz) |
| Carte → PC | `STATUS,LIVE\|REPLAY\|IDLE\|RESET` | changement de mode |
| Carte → PC | `READY,...` / `INFO,...` | infos de démarrage |
| PC → Carte | `MODE,LIVE` / `MODE,REPLAY` / `MODE,IDLE` | mode de fonctionnement |
| PC → Carte | `R,ax,ay,az,gx,gy,gz` | échantillon en mode `REPLAY` |
| PC → Carte | `RESET` / `PING` | vide les buffers / test de connexion |

### Traitement embarqué

1. Lecture MPU6050 à **100 Hz** (I2C, plage ±2 g / ±250 °/s).
2. Buffer glissant de **200 échantillons** (2 s).
3. Z-score par axe sur les 200 échantillons, puis on garde les **50 derniers**
   (exactement comme à l'entraînement).
4. Quantification INT8, inférence TFLite Micro.
5. Moyenne des **7 dernières prédictions**, envoi série à ~20 Hz.
6. Le PC ne fait **aucune inférence** : il affiche uniquement le résultat.

Empreinte : **479 Ko de flash (14 %)** et **93 Ko de RAM (28 %)**, dont 64 Ko
d'arène TFLite.

## Real-time Test Mode

### With Recorded Data

```python
from ml_project.inference import quick_predict
import numpy as np

# Load a trained model (e.g., from .h5 or .tflite)
model = ...  # Load your trained model

# Create a test sequence (50 timesteps, 6 features)
test_sequence = np.load('test_sequence.npy')  # Or from MPU6050

# Quick prediction
result = quick_predict(
    model=model,
    model_type='cnn_lstm',
    sequence=test_sequence,
    sequence_length=50,
    n_features=6
)

print(f"Predicted: {result['gesture']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Without ESP32-S3

Use the Python predictor with recorded MPU6050 data to test all models before deploying to the embedded device.

## Training Results & Results Logging

All training results are saved to `ml_project/Results/`:
- `model_performance.json` - Performance summary of all models
- TensorBoard logs (if enabled during training)
- Model checkpoints (EarlyStopping restores best weights)

Results are reproducible with `random_state=42` set across all models.

## Data Splitting Strategy

**Important**: We use **session-aware splitting** to avoid data leakage:

- Data is split by recording file, not by individual windows
- All windows from the same recording file go to the same split
- This ensures realistic evaluation on truly unseen gestures
- 80/10/10 train/validation/test split per gesture class

## Requirements

- Python >= 3.14
- TensorFlow 2.x
- NumPy
- scikit-learn
- pyserial (interfaces série)
- (pour l'embarqué) Arduino IDE 2.x + package esp32 + `Chirale_TensorFLowLite`
- (for data acquisition) pyserial

## License

See LICENSE file for details.

## Future Work

1. ~~**Real ESP32-S3 integration**~~ : fait — inférence TFLite INT8 dans `AI/MagicWandAI/`
2. **Active learning**: Continuously improve models with new recordings
3. **Model compression**: Further quantization and pruning
4. **Multi-person datasets**: Collect data from multiple users
5. **Wake word / gesture trigger**: Detect when a gesture starts vs. background noise