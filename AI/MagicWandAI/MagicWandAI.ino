/*
 * MagicWandAI — reconnaissance de gestes embarquée sur XIAO ESP32-S3
 *
 * Le MPU6050 est lu à 100 Hz. Un buffer glissant de 200 échantillons (2 s) est
 * normalisé en z-score par axe, puis les 50 derniers échantillons sont envoyés
 * au modèle TFLite INT8. La prédiction est lissée sur 7 sorties et envoyée sur
 * le port série pour l'interface Python (esp32_gesture_gui.py).
 *
 * Prérequis Arduino IDE :
 *   - carte        : XIAO_ESP32S3 (package esp32 par Espressif)
 *   - bibliothèque : Chirale_TensorFLowLite >= 2.0.0
 *                    (compatible esp32 core 3.x / GCC 14)
 *   - câblage      : MPU6050 SDA -> D4 (GPIO5), SCL -> D5 (GPIO6), 3V3, GND
 *
 * Téléverser avec "USB CDC On Boot: Enabled" (réglage par défaut de la carte).
 *
 * Protocole série (115200 bauds) :
 *   Sortie : PRED,<geste>,<confiance>,<temps_us>,<p0>,...,<p5>
 *            STATUS,<LIVE|REPLAY|RESET>
 *            PONG
 *   Entrée : MODE,LIVE | MODE,REPLAY | MODE,IDLE | RESET | PING
 *            R,ax,ay,az,gx,gy,gz   (un échantillon en mode REPLAY)
 */

#include <Wire.h>
#include <math.h>
#include <string.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "model_info.h"

// ---------------------------------------------------------------------------
// Câblage XIAO ESP32-S3 <-> MPU6050
// ---------------------------------------------------------------------------
#define PIN_SDA 5  // D4
#define PIN_SCL 6  // D5

#define MPU6050_ADDR 0x68
#define ACCEL_LSB_PER_G 16384.0f  // +/- 2 g
#define GYRO_LSB_PER_DPS 131.0f   // +/- 250 deg/s

// ---------------------------------------------------------------------------
// Paramètres d'acquisition / d'inférence
// ---------------------------------------------------------------------------
static const uint32_t SAMPLE_PERIOD_US = 10000;  // 100 Hz
static const uint16_t PREDICT_EVERY = 5;         // ~20 prédictions/s
static const uint8_t SMOOTH_WINDOW = 7;          // même lissage que la GUI PC

// Arène TFLite (activations du modèle, pas les poids).
static const int kTensorArenaSize = 64 * 1024;
static uint8_t tensor_arena[kTensorArenaSize] __attribute__((aligned(16)));

// ---------------------------------------------------------------------------
// État
// ---------------------------------------------------------------------------
static float ring[MODEL_NORM_WINDOW][MODEL_N_FEATURES];
static uint16_t ring_head = 0;
static uint16_t ring_count = 0;

static float prob_hist[SMOOTH_WINDOW][MODEL_N_CLASSES];
static uint8_t prob_head = 0;
static uint8_t prob_count = 0;

static uint16_t since_predict = 0;
static bool replay_mode = false;
static bool paused = false;

static tflite::MicroInterpreter *interpreter = nullptr;
static TfLiteTensor *input_tensor = nullptr;
static TfLiteTensor *output_tensor = nullptr;

static char line_buf[192];
static size_t line_len = 0;

static uint32_t last_sample_us = 0;
static uint32_t last_mpu_error_ms = 0;

// ---------------------------------------------------------------------------
// MPU6050
// ---------------------------------------------------------------------------
static bool mpuWrite(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

static uint8_t mpuRead(uint8_t reg) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) {
    return 0xFF;
  }
  if (Wire.requestFrom(MPU6050_ADDR, (uint8_t)1, true) != 1) {
    return 0xFF;
  }
  return Wire.read();
}

static bool mpuInit() {
  if (mpuRead(0x75) != 0x68) {  // WHO_AM_I
    return false;
  }
  mpuWrite(0x6B, 0x00);  // sortie du mode sleep
  delay(50);
  mpuWrite(0x1A, 0x03);  // filtre passe-bas ~44 Hz
  mpuWrite(0x19, 0x09);  // 1 kHz / (1 + 9) = 100 Hz
  mpuWrite(0x1C, 0x00);  // accéléromètre +/- 2 g
  mpuWrite(0x1B, 0x00);  // gyroscope +/- 250 deg/s
  return true;
}

static bool mpuReadSample(float out[MODEL_N_FEATURES]) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  if (Wire.requestFrom(MPU6050_ADDR, (uint8_t)14, true) != 14) {
    return false;
  }

  uint8_t raw[14];
  for (uint8_t i = 0; i < 14; i++) {
    raw[i] = Wire.read();
  }

  int16_t ax = (int16_t)((raw[0] << 8) | raw[1]);
  int16_t ay = (int16_t)((raw[2] << 8) | raw[3]);
  int16_t az = (int16_t)((raw[4] << 8) | raw[5]);
  int16_t gx = (int16_t)((raw[8] << 8) | raw[9]);
  int16_t gy = (int16_t)((raw[10] << 8) | raw[11]);
  int16_t gz = (int16_t)((raw[12] << 8) | raw[13]);

  out[0] = ax / ACCEL_LSB_PER_G;
  out[1] = ay / ACCEL_LSB_PER_G;
  out[2] = az / ACCEL_LSB_PER_G;
  out[3] = gx / GYRO_LSB_PER_DPS;
  out[4] = gy / GYRO_LSB_PER_DPS;
  out[5] = gz / GYRO_LSB_PER_DPS;
  return true;
}

// ---------------------------------------------------------------------------
// Buffer et inférence
// ---------------------------------------------------------------------------
static void pushSample(const float value[MODEL_N_FEATURES]) {
  for (uint8_t f = 0; f < MODEL_N_FEATURES; f++) {
    ring[ring_head][f] = value[f];
  }
  ring_head = (ring_head + 1) % MODEL_NORM_WINDOW;
  if (ring_count < MODEL_NORM_WINDOW) {
    ring_count++;
  }
}

static void resetBuffers() {
  ring_head = 0;
  ring_count = 0;
  since_predict = 0;
  prob_head = 0;
  prob_count = 0;
}

static void predictAndPrint() {
  if (ring_count < MODEL_NORM_WINDOW) {
    return;
  }

  // Moyenne / écart-type par axe sur la fenêtre complète (2 s).
  float mean[MODEL_N_FEATURES] = {0};
  float mean_sq[MODEL_N_FEATURES] = {0};
  for (uint16_t i = 0; i < MODEL_NORM_WINDOW; i++) {
    for (uint8_t f = 0; f < MODEL_N_FEATURES; f++) {
      const float v = ring[i][f];
      mean[f] += v;
      mean_sq[f] += v * v;
    }
  }

  const float inv_n = 1.0f / (float)MODEL_NORM_WINDOW;
  float stddev[MODEL_N_FEATURES];
  for (uint8_t f = 0; f < MODEL_N_FEATURES; f++) {
    mean[f] *= inv_n;
    const float var = mean_sq[f] * inv_n - mean[f] * mean[f];
    stddev[f] = (var > 0.0f) ? sqrtf(var) : 0.0f;
    if (stddev[f] < 1e-6f) {
      stddev[f] = 1.0f;  // axe constant : évite la division par zéro
    }
  }

  const float in_scale = input_tensor->params.scale;
  const int32_t in_zero = input_tensor->params.zero_point;
  int8_t *dst = input_tensor->data.int8;

  // Les 50 derniers échantillons de la fenêtre, quantifiés en int8.
  for (uint16_t j = 0; j < MODEL_SEQ_LEN; j++) {
    const uint16_t src =
        (ring_head + MODEL_NORM_WINDOW - MODEL_SEQ_LEN + j) % MODEL_NORM_WINDOW;
    for (uint8_t f = 0; f < MODEL_N_FEATURES; f++) {
      const float z = (ring[src][f] - mean[f]) / stddev[f];
      int32_t q = (int32_t)lrintf(z / in_scale) + in_zero;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      dst[j * MODEL_N_FEATURES + f] = (int8_t)q;
    }
  }

  const uint32_t t_start = micros();
  const TfLiteStatus status = interpreter->Invoke();
  const uint32_t elapsed_us = micros() - t_start;

  if (status != kTfLiteOk) {
    Serial.println("# ERREUR : Invoke() a échoué");
    return;
  }

  // Déquantification de la sortie (le softmax est déjà dans le modèle).
  const float out_scale = output_tensor->params.scale;
  const int32_t out_zero = output_tensor->params.zero_point;

  float probs[MODEL_N_CLASSES];
  for (uint8_t k = 0; k < MODEL_N_CLASSES; k++) {
    probs[k] = ((float)output_tensor->data.int8[k] - (float)out_zero) * out_scale;
    if (probs[k] < 0.0f) probs[k] = 0.0f;
    if (probs[k] > 1.0f) probs[k] = 1.0f;
  }

  // Moyenne des SMOOTH_WINDOW dernières prédictions.
  for (uint8_t k = 0; k < MODEL_N_CLASSES; k++) {
    prob_hist[prob_head][k] = probs[k];
  }
  prob_head = (prob_head + 1) % SMOOTH_WINDOW;
  if (prob_count < SMOOTH_WINDOW) {
    prob_count++;
  }

  float smooth[MODEL_N_CLASSES] = {0};
  for (uint8_t i = 0; i < prob_count; i++) {
    for (uint8_t k = 0; k < MODEL_N_CLASSES; k++) {
      smooth[k] += prob_hist[i][k];
    }
  }

  uint8_t best = 0;
  for (uint8_t k = 0; k < MODEL_N_CLASSES; k++) {
    smooth[k] /= (float)prob_count;
    if (smooth[k] > smooth[best]) {
      best = k;
    }
  }

  Serial.printf("PRED,%s,%.3f,%lu", MODEL_CLASS_NAMES[best],
                (double)smooth[best], (unsigned long)elapsed_us);
  for (uint8_t k = 0; k < MODEL_N_CLASSES; k++) {
    Serial.printf(",%.4f", (double)smooth[k]);
  }
  Serial.println();
}

// ---------------------------------------------------------------------------
// Protocole série
// ---------------------------------------------------------------------------
static void handleLine(char *line) {
  if (strncmp(line, "R,", 2) == 0) {
    if (!replay_mode) {
      return;
    }
    float v[MODEL_N_FEATURES];
    if (sscanf(line + 2, "%f,%f,%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3], &v[4],
               &v[5]) == MODEL_N_FEATURES) {
      pushSample(v);
      since_predict++;
      if (since_predict >= PREDICT_EVERY && ring_count == MODEL_NORM_WINDOW) {
        since_predict = 0;
        predictAndPrint();
      }
    }
    return;
  }

  if (strcmp(line, "MODE,REPLAY") == 0) {
    replay_mode = true;
    paused = false;
    Serial.println("STATUS,REPLAY");
    return;
  }
  if (strcmp(line, "MODE,LIVE") == 0) {
    replay_mode = false;
    paused = false;
    last_sample_us = micros();
    Serial.println("STATUS,LIVE");
    return;
  }
  if (strcmp(line, "MODE,IDLE") == 0) {
    replay_mode = false;
    paused = true;
    Serial.println("STATUS,IDLE");
    return;
  }
  if (strcmp(line, "RESET") == 0) {
    resetBuffers();
    Serial.println("STATUS,RESET");
    return;
  }
  if (strcmp(line, "PING") == 0) {
    Serial.println("PONG");
    return;
  }
}

static void pollSerial() {
  while (Serial.available() > 0) {
    const char c = (char)Serial.read();
    if (c == '\n' || c == '\r') {
      if (line_len > 0) {
        line_buf[line_len] = '\0';
        handleLine(line_buf);
        line_len = 0;
      }
    } else if (line_len < sizeof(line_buf) - 1) {
      line_buf[line_len++] = c;
    } else {
      line_len = 0;  // ligne trop longue : on la jette
    }
  }
}

// ---------------------------------------------------------------------------
// Arduino
// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  const uint32_t t0 = millis();
  while (!Serial && (millis() - t0) < 3000) {
    delay(10);
  }

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);

  const bool mpu_ok = mpuInit();
  if (!mpu_ok) {
    Serial.println("# ERREUR : MPU6050 non détecté (SDA=D4/GPIO5, SCL=D5/GPIO6)");
  }

  const tflite::Model *model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("# ERREUR : schéma TFLite %d, attendu %d\n", model->version(),
                  TFLITE_SCHEMA_VERSION);
    while (true) {
      delay(1000);
    }
  }

  // Seules les opérations présentes dans le modèle sont embarquées.
  static tflite::MicroMutableOpResolver<9> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddShape();
  resolver.AddPack();
  resolver.AddStridedSlice();
  resolver.AddExpandDims();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("# ERREUR : AllocateTensors() a échoué (agrandir l'arène)");
    while (true) {
      delay(1000);
    }
  }

  input_tensor = interpreter->input(0);
  output_tensor = interpreter->output(0);

  if (input_tensor->type != kTfLiteInt8 || output_tensor->type != kTfLiteInt8) {
    Serial.println("# ERREUR : le modèle doit être exporté en INT8");
    while (true) {
      delay(1000);
    }
  }
  if (input_tensor->dims->size != 3 ||
      input_tensor->dims->data[1] != MODEL_SEQ_LEN ||
      input_tensor->dims->data[2] != MODEL_N_FEATURES) {
    Serial.println("# ERREUR : forme d'entrée inattendue (attendu 1x50x6)");
    while (true) {
      delay(1000);
    }
  }

  Serial.printf("# MagicWandAI | modèle=%s | %u octets | arène=%u octets\n",
                MODEL_NAME, g_model_len, interpreter->arena_used_bytes());
  Serial.printf("# Entrée %dx%d | sortie %d classes | %s\n",
                input_tensor->dims->data[1], input_tensor->dims->data[2],
                output_tensor->dims->data[1],
                mpu_ok ? "MPU6050 OK" : "MPU6050 ABSENT");
  Serial.printf("READY,%s,%u,%u\n", MODEL_NAME, g_model_len,
                interpreter->arena_used_bytes());
  Serial.println("STATUS,LIVE");
  Serial.printf("INFO,seq=%d,window=%d,classes=%d\n", MODEL_SEQ_LEN,
                MODEL_NORM_WINDOW, MODEL_N_CLASSES);

  last_sample_us = micros();
}

void loop() {
  pollSerial();

  if (replay_mode || paused) {
    return;  // les échantillons arrivent par le port série (ou inférence en pause)
  }

  const uint32_t now = micros();
  if ((int32_t)(now - last_sample_us) >= (int32_t)SAMPLE_PERIOD_US) {
    last_sample_us += SAMPLE_PERIOD_US;
    // Après une inférence un peu longue, on rattrape sans accumuler 10 s de retard.
    if ((int32_t)(now - last_sample_us) > (int32_t)(5 * SAMPLE_PERIOD_US)) {
      last_sample_us = now;
    }

    float sample[MODEL_N_FEATURES];
    if (mpuReadSample(sample)) {
      pushSample(sample);
      since_predict++;
      if (since_predict >= PREDICT_EVERY && ring_count == MODEL_NORM_WINDOW) {
        since_predict = 0;
        predictAndPrint();
      }
    } else if (millis() - last_mpu_error_ms > 1000) {
      last_mpu_error_ms = millis();
      Serial.println("# ERREUR lecture MPU6050");
    }
  }
}
