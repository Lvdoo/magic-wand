#!/usr/bin/env python
"""Interface graphique - Reconnaissance de gestes MPU6050.

Entraînement : python train_models.py
Lancement    : python gesture_gui.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
import tkinter as tk
from collections import deque
from tkinter import messagebox, ttk

import numpy as np

# gesture_gui.py est à la racine du projet.
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ml_project.inference import GesturePredictor, load_model_for_inference
from data_acquisition.src.data_acquisition.mpu import available_ports, parse_line
from serial import Serial

# Constants
GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
DEFAULT_SEQ_LENGTH = 50
DEFAULT_BAUD = 115200
MODEL_TYPES = ["mlp", "cnn1d", "lstm", "gru", "cnn_lstm"]
SAVED_MODELS_DIR = os.path.join(project_root, "ml_project", "SavedModels")

# Le firmware envoie 100 échantillons/s. À l'entraînement, chaque fenêtre de 50
# échantillons provient d'un enregistrement de 2 s normalisé en z-score sur les
# 200 échantillons. On reproduit la même chose en direct.
NORMALIZATION_WINDOW = 200  # 2 s à 100 Hz
PREDICT_EVERY = 5           # ~20 prédictions/s au lieu de 100
SMOOTHING_WINDOW = 7        # moyenne des 7 dernières prédictions
CONFIDENCE_THRESHOLD = 0.55


class GestureRecognitionApp:
    """Interface principale pour la reconnaissance de gestes en direct."""

    def __init__(self, root):
        self.root = root
        self.root.title("🤖 Reconnaissance de Gestes - MagicWand")
        self.root.geometry("700x620")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.on_quit)

        # État
        self.is_running = False
        self.is_connected = False
        self.serial_conn = None
        self.predictor = None
        self.model_type = "cnn1d"
        self.sequence_length = DEFAULT_SEQ_LENGTH
        self.class_names = list(GESTURE_CLASSES)
        self.read_thread = None

        # Variables GUI
        self.model_var = tk.StringVar(value="cnn1d")
        self.port_var = tk.StringVar()
        self.baud_var = tk.IntVar(value=DEFAULT_BAUD)
        self.class_vars = {cls: tk.BooleanVar(value=True) for cls in GESTURE_CLASSES}
        self.confidence_vars = {cls: tk.DoubleVar(value=0.0) for cls in GESTURE_CLASSES}
        self.status_var = tk.StringVar(value="Prêt")

        # Création de l'interface
        self.create_widgets()
        self.try_load_model()

    def create_widgets(self):
        """Créer les widgets de l'interface."""

        # === En-tête Configuration ===
        header = ttk.LabelFrame(self.root, text="⚙️ Configuration", padding=10)
        header.pack(fill="x", padx=15, pady=5)

        # Modèle
        ttk.Label(header, text="Modèle :").grid(row=0, column=0, sticky="w")
        self.model_combo = ttk.Combobox(
            header, textvariable=self.model_var, values=MODEL_TYPES, state="readonly", width=20
        )
        self.model_combo.grid(row=0, column=1, padx=5, pady=2)
        self.model_combo.bind("<<ComboboxSelected>>", self.on_model_select)

        # Port
        ttk.Label(header, text="Port COM :").grid(row=1, column=0, sticky="w", pady=5)
        self.port_combo = ttk.Combobox(header, textvariable=self.port_var, state="readonly", width=15)
        ports = available_ports()
        self.port_combo['values'] = ports
        if ports:
            self.port_var.set(ports[0])
        self.port_combo.grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(header, text="↻", width=3, command=self.refresh_ports).grid(row=1, column=2, padx=(10, 0))

        ttk.Label(header, text="Baudrate :").grid(row=1, column=3, sticky="w", padx=(20, 0))
        ttk.Entry(header, textvariable=self.baud_var, width=12).grid(row=1, column=4, padx=5, pady=5)

        # Boutons
        btn_frame = ttk.Frame(header)
        btn_frame.grid(row=2, column=0, columnspan=5, pady=10)
        self.connect_btn = ttk.Button(btn_frame, text="Connecter", command=self.toggle_connection, width=13)
        self.connect_btn.pack(side="left", padx=5)
        self.start_btn = ttk.Button(btn_frame, text="Démarrer", command=self.toggle_recording, state="disabled", width=13)
        self.start_btn.pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Quitter", command=self.on_quit, width=13).pack(side="right", padx=5)

        # Statut
        ttk.Label(header, textvariable=self.status_var, font=("Helvetica", 9)).grid(row=3, column=0, columnspan=5, pady=5)

        # === Zone Classements ===
        class_frame = ttk.LabelFrame(self.root, text="📊 Confiance par Classe", padding=10)
        class_frame.pack(fill="both", expand=True, padx=15, pady=5)

        ttk.Label(class_frame, text="Cochez les classes à suivre :", font=("Helvetica", 9)).pack(anchor="w", pady=2)

        self.class_inner = ttk.Frame(class_frame)
        self.class_inner.pack(fill="both", expand=True)

        for i, cls in enumerate(GESTURE_CLASSES):
            row = ttk.Frame(self.class_inner)
            row.grid(row=i, column=0, sticky="w", pady=1)
            ttk.Checkbutton(row, text=cls, variable=self.class_vars[cls]).pack(side="left")
            pb = ttk.Progressbar(row, variable=self.confidence_vars[cls], maximum=1.0, length=350, mode="determinate")
            pb.pack(side="left", padx=10)

        # === Zone Résultat ===
        result_frame = ttk.LabelFrame(self.root, text="🎯 Détection en Direct", padding=15)
        result_frame.pack(fill="x", padx=15, pady=10)

        self.result_label = ttk.Label(result_frame, text="Aucune détection", font=("Helvetica", 16, "bold"), foreground="gray")
        self.result_label.pack()

        self.detail_label = ttk.Label(result_frame, text="Attente d'une séquence...")
        self.detail_label.pack()

        # Barre de statut
        status_bar = ttk.Frame(self.root, relief="sunken", border=1)
        status_bar.pack(fill="x", padx=15, pady=5)
        ttk.Label(status_bar, textvariable=self.status_var, font=("Helvetica", 9)).pack(fill="x")

    # ------------------------------------------------------------------
    # Modèle
    # ------------------------------------------------------------------
    def refresh_ports(self):
        """Rafraîchit la liste des ports série disponibles."""
        ports = available_ports()
        self.port_combo['values'] = ports
        if ports and not self.port_var.get():
            self.port_var.set(ports[0])

    @staticmethod
    def _find_model_file(model_type):
        for ext in (".keras", ".h5"):
            candidate = os.path.join(SAVED_MODELS_DIR, f"{model_type}_model{ext}")
            if os.path.isfile(candidate):
                return candidate
        return None

    @staticmethod
    def _load_meta(model_type):
        meta_path = os.path.join(SAVED_MODELS_DIR, f"{model_type}_meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, json.JSONDecodeError):
                pass
        return {}

    def on_model_select(self, event=None):
        """Appelé quand la sélection du modèle change."""
        if self.is_running:
            self.stop_detection()
        self.model_type = self.model_var.get()
        self.status_var.set(f"Modèle : {self.model_type} - Chargement...")
        self.try_load_model()

    def try_load_model(self):
        """Charge le modèle sélectionné depuis ml_project/SavedModels."""
        model_type = self.model_var.get()
        self.model_type = model_type
        model_path = self._find_model_file(model_type)

        if not model_path:
            self.predictor = None
            self.sequence_length = DEFAULT_SEQ_LENGTH
            self.class_names = list(GESTURE_CLASSES)
            self.status_var.set(
                f"Aucun modèle '{model_type}' dans ml_project/SavedModels. "
                f"Lance : python train_models.py --models {model_type}"
            )
            self.update_controls()
            return

        meta = self._load_meta(model_type)
        sequence_length = int(meta.get("sequence_length", DEFAULT_SEQ_LENGTH)) or DEFAULT_SEQ_LENGTH
        n_features = int(meta.get("n_features", 6)) or 6
        classes = meta.get("classes") or GESTURE_CLASSES
        if len(classes) != len(GESTURE_CLASSES):
            classes = GESTURE_CLASSES
        idx_to_class = {i: cls for i, cls in enumerate(classes)}

        try:
            self.predictor = load_model_for_inference(
                model_path,
                model_type,
                sequence_length,
                n_features=n_features,
                idx_to_class=idx_to_class,
            )
            self.sequence_length = sequence_length
            self.class_names = list(classes)
            self.status_var.set(
                f"Modèle chargé : {os.path.basename(model_path)} "
                f"(séquence={sequence_length}, {n_features} features)"
            )
        except Exception as e:
            self.predictor = None
            self.sequence_length = DEFAULT_SEQ_LENGTH
            self.class_names = list(GESTURE_CLASSES)
            messagebox.showerror("Erreur", f"Impossible de charger :\n{e}")
            self.status_var.set(f"Échec du chargement de {os.path.basename(model_path)}")

        self.update_controls()

    def update_controls(self):
        """Active/désactive les boutons selon l'état réel."""
        can_start = self.is_connected and self.predictor is not None
        self.start_btn.config(state="normal" if (can_start or self.is_running) else "disabled")

    # ------------------------------------------------------------------
    # Connexion série
    # ------------------------------------------------------------------
    def toggle_connection(self):
        """Connecter/déconnecter le port série."""
        if self.is_connected:
            self.disconnect()
        else:
            self.connect()

    def connect(self):
        """Connecter au port série."""
        port = self.port_var.get()
        try:
            baud = int(self.baud_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("Attention", "Baudrate invalide")
            return
        if not port:
            messagebox.showwarning("Attention", "Sélectionnez un port COM")
            return
        try:
            self.serial_conn = Serial(port, baud, timeout=0.1)
            try:
                self.serial_conn.reset_input_buffer()
            except Exception:
                pass
            self.is_connected = True
            self.connect_btn.config(text="Déconnecter")
            self.status_var.set(f"Connecté sur {port} @ {baud} bauds")
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible d'ouvrir {port} :\n{e}")
            return

        self.update_controls()

    def disconnect(self):
        """Déconnecter."""
        if self.is_running:
            self.stop_detection()
        self.is_connected = False
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
            except Exception:
                pass
        self.serial_conn = None
        self.connect_btn.config(text="Connecter")
        self.status_var.set("Déconnecté")
        self.reset_confidence()
        self.result_label.config(text="Aucune détection", foreground="gray")
        self.detail_label.config(text="")
        self.update_controls()

    # ------------------------------------------------------------------
    # Détection
    # ------------------------------------------------------------------
    def toggle_recording(self):
        """Démarrer/arrêter la détection en direct."""
        if self.is_running:
            self.stop_detection()
        else:
            self.start_detection()

    def start_detection(self):
        if not self.is_connected:
            messagebox.showwarning("Attention", "Connectez le port série d'abord")
            return
        if self.predictor is None:
            messagebox.showwarning(
                "Attention",
                "Aucun modèle chargé. Entraîne-le avec :\n"
                "python train_models.py --models cnn1d",
            )
            return

        self.is_running = True
        self.start_btn.config(text="Arrêter")
        self.status_var.set("Écoute en cours... Faites des gestes !")
        self.detail_label.config(text="👂 En écoute...")
        self.result_label.config(text="Aucune détection", foreground="gray")
        self.reset_confidence()

        self.read_thread = threading.Thread(target=self.read_loop, name="gesture-reader", daemon=True)
        self.read_thread.start()
        self.update_controls()

    def stop_detection(self):
        self.is_running = False
        self.start_btn.config(text="Démarrer")
        self.status_var.set("Arrêté")
        self.reset_confidence()
        self.result_label.config(text="Aucune détection", foreground="gray")
        self.detail_label.config(text="")

        thread = self.read_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        self.read_thread = None
        self.update_controls()

    @staticmethod
    def _normalize_window(raw_window, sequence_length):
        """Z-score sur la fenêtre d'enregistrement (comme à l'entraînement)."""
        window = np.asarray(raw_window, dtype=np.float32)
        if window.ndim != 2 or window.shape[0] < sequence_length:
            return None
        mean = window.mean(axis=0, keepdims=True)
        std = window.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        normalized = (window - mean) / std
        return normalized[-sequence_length:]

    def read_loop(self):
        """Lit le port série, normalise la fenêtre et prédit le geste."""
        sequence_length = self.sequence_length or DEFAULT_SEQ_LENGTH
        buffer_size = max(NORMALIZATION_WINDOW, sequence_length)
        raw_buffer = deque(maxlen=buffer_size)
        recent_probabilities = deque(maxlen=SMOOTHING_WINDOW)
        sample_count = 0

        try:
            while self.is_running:
                if self.serial_conn is None or not self.serial_conn.is_open:
                    break

                raw = self.serial_conn.readline()
                if not raw:
                    continue

                sample = parse_line(raw.decode("ascii", errors="ignore"))
                if sample is None:
                    continue

                raw_buffer.append([sample.ax, sample.ay, sample.az, sample.gx, sample.gy, sample.gz])
                sample_count += 1

                if len(raw_buffer) < sequence_length:
                    continue
                if sample_count % PREDICT_EVERY != 0:
                    continue
                if self.predictor is None:
                    continue

                sequence = self._normalize_window(raw_buffer, sequence_length)
                if sequence is None:
                    continue

                try:
                    result = self.predictor.predict(sequence)
                except Exception as e:
                    print(f"Erreur prédiction: {e}")
                    continue

                recent_probabilities.append(result["probabilities"])
                probabilities = {
                    cls: float(np.mean([p.get(cls, 0.0) for p in recent_probabilities]))
                    for cls in self.class_names
                }
                gesture = max(probabilities, key=probabilities.get)
                confidence = probabilities[gesture]
                self.root.after(0, self.update_gui, confidence, gesture, probabilities)

        except Exception as e:
            if self.is_running:
                self.root.after(0, self._handle_serial_error, str(e))
        finally:
            if self.is_running:
                self.is_running = False
                self.root.after(0, self._after_reader_stopped)

    def _handle_serial_error(self, message):
        self.status_var.set(f"Erreur série : {message}")
        self.stop_detection()

    def _after_reader_stopped(self):
        if not self.is_running:
            self.start_btn.config(text="Démarrer")
            self.update_controls()

    def update_gui(self, confidence, gesture, probabilities):
        """Mise à jour de l'interface avec les résultats lissés."""
        if confidence >= CONFIDENCE_THRESHOLD:
            display_gesture = gesture
            color = "purple" if gesture == "bruit" else "blue"
        else:
            display_gesture = "incertain"
            color = "gray"

        self.result_label.config(text=f"🎯 {display_gesture}", foreground=color)

        top = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:3]
        self.detail_label.config(text=" | ".join(f"{cls}: {prob:.0%}" for cls, prob in top))

        for cls in GESTURE_CLASSES:
            prob = float(probabilities.get(cls, 0.0))
            current = self.confidence_vars[cls].get()
            if self.class_vars[cls].get():
                new_val = 0.5 * current + 0.5 * prob
                self.confidence_vars[cls].set(round(new_val, 3))
            else:
                self.confidence_vars[cls].set(round(max(0.0, current - 0.05), 3))

        self.status_var.set(f"Confiance : {confidence:.0%} | Geste : {display_gesture}")

    def reset_confidence(self):
        """Remet toutes les barres à 0."""
        for cls in GESTURE_CLASSES:
            self.confidence_vars[cls].set(0.0)

    def on_quit(self):
        """Fermeture de l'application."""
        self.is_running = False
        thread = self.read_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        self.read_thread = None
        self.is_connected = False
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
            except Exception:
                pass
        self.serial_conn = None
        self.root.destroy()


def main():
    """Point d'entrée."""
    root = tk.Tk()
    GestureRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
