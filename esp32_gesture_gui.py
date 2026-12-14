#!/usr/bin/env python
"""Interface temps réel pour l'inférence embarquée sur XIAO ESP32-S3.

La carte exécute le modèle TFLite INT8 et envoie ses prédictions sur le port
série. Cette interface se contente de les afficher (aucune inférence sur le PC).

Utilisation :
    1. Téléverser AI/MagicWandAI/MagicWandAI.ino
    2. python esp32_gesture_gui.py
    3. Sélectionner le port COM, Connecter, Démarrer

Le bouton "Rejouer un CSV" envoie un enregistrement de data_acquisition/data
à la carte en mode REPLAY et compare le geste prédit au geste attendu
(déduit du nom de fichier, ex. ludovic_cercle_001.csv -> cercle).
"""

from __future__ import annotations

import csv
import os
import queue
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import filedialog, messagebox, ttk

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    raise SystemExit("pyserial est requis : pip install pyserial")

GESTURE_CLASSES = ["bruit", "cercle", "eclair", "expe", "huit", "triangle"]
DEFAULT_BAUD = 115200
CONFIDENCE_THRESHOLD = 0.55
NORM_WINDOW = 200          # doit correspondre à MODEL_NORM_WINDOW du firmware
REPLAY_PERIOD = 0.010      # 100 Hz
REPLAY_TAIL = 100          # échantillons supplémentaires pour faire glisser la fenêtre


def list_serial_ports() -> list[str]:
    hints = ("usb", "acm", "serial", "wch")
    devices = [port.device for port in list_ports.comports()]
    return sorted(devices, key=lambda d: (not any(h in d.lower() for h in hints), d))


def load_csv_samples(path: str) -> list[list[float]]:
    """Lit les 6 premières colonnes d'un CSV d'enregistrement."""
    samples: list[list[float]] = []
    with open(path, "r", newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 6:
                continue
            try:
                samples.append([float(value) for value in row[:6]])
            except ValueError:
                continue  # en-tête ou ligne de commentaire
    return samples


def expected_gesture(path: str) -> str | None:
    parts = os.path.splitext(os.path.basename(path))[0].split("_")
    if len(parts) >= 2 and parts[1] in GESTURE_CLASSES:
        return parts[1]
    return None


class Esp32GestureApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("🪄 MagicWand — inférence embarquée ESP32-S3")
        self.root.geometry("780x780")
        self.root.minsize(720, 700)
        self.root.protocol("WM_DELETE_WINDOW", self.on_quit)

        self.ser: serial.Serial | None = None
        self.reader_thread: threading.Thread | None = None
        self.reader_running = False
        self.write_lock = threading.Lock()
        self.queue: queue.Queue = queue.Queue()
        self.pred_times: deque[float] = deque()
        self.live = False

        self.replay_lock = threading.Lock()
        self.replay_state = {"active": False, "expected": None, "hits": 0, "total": 0}
        self.replay_thread: threading.Thread | None = None

        self.port_var = tk.StringVar()
        self.baud_var = tk.IntVar(value=DEFAULT_BAUD)
        self.status_var = tk.StringVar(value="Prêt")
        self.model_var = tk.StringVar(value="Aucun modèle")
        self.stats_var = tk.StringVar(value="")
        self.replay_var = tk.StringVar(value="")
        self.confidence_vars = {cls: tk.DoubleVar(value=0.0) for cls in GESTURE_CLASSES}

        self._build_ui()
        self.refresh_ports()
        self.root.after(50, self._poll_queue)

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        config = ttk.LabelFrame(self.root, text="⚙️ Connexion", padding=10)
        config.pack(fill="x", padx=14, pady=6)

        ttk.Label(config, text="Port COM :").grid(row=0, column=0, sticky="w")
        self.port_combo = ttk.Combobox(
            config, textvariable=self.port_var, state="readonly", width=18
        )
        self.port_combo.grid(row=0, column=1, padx=6, pady=3)
        ttk.Button(config, text="↻", width=3, command=self.refresh_ports).grid(
            row=0, column=2, padx=(0, 18)
        )
        ttk.Label(config, text="Bauds :").grid(row=0, column=3, sticky="w")
        ttk.Entry(config, textvariable=self.baud_var, width=10).grid(
            row=0, column=4, padx=6
        )

        buttons = ttk.Frame(config)
        buttons.grid(row=1, column=0, columnspan=5, pady=(8, 2))
        self.connect_btn = ttk.Button(
            buttons, text="Connecter", command=self.toggle_connection, width=13
        )
        self.connect_btn.pack(side="left", padx=4)
        self.start_btn = ttk.Button(
            buttons, text="Démarrer", command=self.start_live, width=13, state="disabled"
        )
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(
            buttons, text="Arrêter", command=self.stop_live, width=13, state="disabled"
        )
        self.stop_btn.pack(side="left", padx=4)
        self.replay_btn = ttk.Button(
            buttons,
            text="Rejouer un CSV",
            command=self.replay_csv,
            width=16,
            state="disabled",
        )
        self.replay_btn.pack(side="left", padx=4)

        self.model_label = ttk.Label(
            config, textvariable=self.model_var, font=("Helvetica", 9)
        )
        self.model_label.grid(row=2, column=0, columnspan=5, pady=(6, 0))

        result = ttk.LabelFrame(self.root, text="🎯 Prédiction embarquée", padding=14)
        result.pack(fill="x", padx=14, pady=6)
        self.result_label = ttk.Label(
            result,
            text="Aucune prédiction",
            font=("Helvetica", 22, "bold"),
            foreground="gray",
        )
        self.result_label.pack()
        self.detail_label = ttk.Label(result, text="")
        self.detail_label.pack(pady=(6, 0))
        ttk.Label(result, textvariable=self.stats_var).pack(pady=(6, 0))

        classes = ttk.LabelFrame(self.root, text="📊 Confiance par classe", padding=10)
        classes.pack(fill="x", padx=14, pady=6)
        for row, cls in enumerate(GESTURE_CLASSES):
            ttk.Label(classes, text=cls, width=9).grid(row=row, column=0, sticky="w")
            bar = ttk.Progressbar(
                classes,
                variable=self.confidence_vars[cls],
                maximum=1.0,
                length=430,
                mode="determinate",
            )
            bar.grid(row=row, column=1, sticky="w", padx=6, pady=1)
            ttk.Label(classes, textvariable=self.confidence_vars[cls], width=6).grid(
                row=row, column=2, sticky="e"
            )

        replay = ttk.LabelFrame(self.root, text="🔁 Validation sur enregistrement", padding=10)
        replay.pack(fill="x", padx=14, pady=6)
        ttk.Label(
            replay,
            textvariable=self.replay_var,
            wraplength=720,
            justify="left",
            font=("Helvetica", 9),
        ).pack(anchor="w")

        log_frame = ttk.LabelFrame(self.root, text="📜 Journal série", padding=6)
        log_frame.pack(fill="both", expand=True, padx=14, pady=6)
        self.log_text = tk.Text(log_frame, height=8, state="disabled", wrap="word")
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        status_bar = ttk.Frame(self.root, relief="sunken", border=1)
        status_bar.pack(fill="x", padx=14, pady=(0, 8))
        ttk.Label(status_bar, textvariable=self.status_var).pack(anchor="w", padx=6)

    # ------------------------------------------------------------------
    # Série
    # ------------------------------------------------------------------
    def refresh_ports(self) -> None:
        ports = list_serial_ports()
        self.port_combo["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set(ports[0])

    def toggle_connection(self) -> None:
        if self.ser is not None:
            self.disconnect()
        else:
            self.connect()

    def connect(self) -> None:
        port = self.port_var.get().strip()
        if not port:
            messagebox.showwarning("Attention", "Sélectionne un port COM.")
            return
        try:
            baud = int(self.baud_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("Attention", "Baudrate invalide.")
            return

        try:
            ser = serial.Serial(port, baud, timeout=0.05, write_timeout=1)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Erreur", f"Impossible d'ouvrir {port} :\n{exc}")
            return

        # Évite un reset involontaire de la carte à l'ouverture du port.
        try:
            ser.dtr = False
            ser.rts = False
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.1)
        try:
            ser.reset_input_buffer()
        except Exception:  # noqa: BLE001
            pass

        self.ser = ser
        self.reader_running = True
        self.reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.reader_thread.start()

        self.connect_btn.config(text="Déconnecter")
        self._update_controls()
        self.status_var.set(f"Connecté sur {port} @ {baud} bauds")
        self.root.after(400, lambda: self._write("PING\n"))

    def disconnect(self) -> None:
        self.stop_live()
        self.reader_running = False
        ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass
        if self.reader_thread is not None and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=0.5)
        self.reader_thread = None
        self.connect_btn.config(text="Connecter")
        self.status_var.set("Déconnecté")
        self.model_var.set("Aucun modèle")
        self.stats_var.set("")
        self.result_label.config(text="Aucune prédiction", foreground="gray")
        self.detail_label.config(text="")
        for var in self.confidence_vars.values():
            var.set(0.0)
        self._update_controls()

    def _read_loop(self) -> None:
        while self.reader_running:
            ser = self.ser
            if ser is None or not ser.is_open:
                break
            try:
                raw = ser.readline()
            except Exception as exc:  # noqa: BLE001
                if self.reader_running:
                    self.queue.put(("error", str(exc)))
                break
            if not raw:
                continue

            text = raw.decode("utf-8", errors="ignore").strip()
            if not text:
                continue

            if text.startswith("PRED,"):
                parts = text.split(",")
                if len(parts) < 10:
                    continue
                try:
                    name = parts[1]
                    confidence = float(parts[2])
                    elapsed_us = int(parts[3])
                    probs = [float(value) for value in parts[4:10]]
                except ValueError:
                    continue
                self.queue.put(("pred", name, confidence, elapsed_us, probs))
            elif text.startswith("STATUS,"):
                self.queue.put(("status", text))
            elif text.startswith("READY") or text.startswith("INFO"):
                self.queue.put(("log", text))
            elif text == "PONG":
                self.queue.put(("status", "Carte connectée (PONG)"))
            elif text.startswith("#"):
                self.queue.put(("log", text))

    def _write(self, text: str) -> None:
        ser = self.ser
        if ser is None or not ser.is_open:
            return
        with self.write_lock:
            try:
                ser.write(text.encode("ascii", errors="ignore"))
            except Exception as exc:  # noqa: BLE001
                self.queue.put(("error", str(exc)))

    # ------------------------------------------------------------------
    # Modes
    # ------------------------------------------------------------------
    def start_live(self) -> None:
        if self.ser is None:
            messagebox.showwarning("Attention", "Connecte d'abord la carte.")
            return
        if self.replay_thread is not None and self.replay_thread.is_alive():
            messagebox.showinfo("Replay", "Attends la fin du replay en cours.")
            return
        self._write("MODE,LIVE\n")
        self._write("RESET\n")
        self.live = True
        self.status_var.set("Mode live : fais des gestes !")
        self.result_label.config(text="Écoute...", foreground="gray")
        self._update_controls()

    def stop_live(self) -> None:
        if self.ser is not None:
            self._write("MODE,IDLE\n")
        self.live = False
        self.status_var.set("Arrêté")
        self.stats_var.set("")
        self.result_label.config(text="Aucune prédiction", foreground="gray")
        self.detail_label.config(text="")
        for var in self.confidence_vars.values():
            var.set(0.0)
        self._update_controls()

    def _update_controls(self) -> None:
        connected = self.ser is not None
        self.start_btn.config(state="normal" if connected and not self.live else "disabled")
        self.stop_btn.config(state="normal" if connected and self.live else "disabled")
        self.replay_btn.config(state="normal" if connected else "disabled")

    # ------------------------------------------------------------------
    # Replay d'un CSV
    # ------------------------------------------------------------------
    def replay_csv(self) -> None:
        if self.ser is None:
            messagebox.showwarning("Attention", "Connecte d'abord la carte.")
            return
        if self.replay_thread is not None and self.replay_thread.is_alive():
            return
        path = filedialog.askopenfilename(
            title="Choisir un enregistrement CSV",
            initialdir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_acquisition", "data"),
            filetypes=[("Enregistrements CSV", "*.csv")],
        )
        if not path:
            return
        self.live = False
        self._update_controls()
        self.replay_thread = threading.Thread(
            target=self._replay_worker, args=(path,), daemon=True
        )
        self.replay_thread.start()

    def _replay_worker(self, path: str) -> None:
        try:
            samples = load_csv_samples(path)
            if len(samples) < NORM_WINDOW:
                raise ValueError(
                    f"{os.path.basename(path)} ne contient que {len(samples)} "
                    f"échantillons (il en faut {NORM_WINDOW})."
                )
            expected = expected_gesture(path)
            name = os.path.basename(path)

            with self.replay_lock:
                self.replay_state.update(
                    active=False, expected=expected, hits=0, total=0
                )

            self.queue.put(("replay", f"Replay de {name} — attendu : {expected or 'inconnu'}..."))
            self._write("MODE,REPLAY\n")
            time.sleep(0.1)
            self._write("RESET\n")
            time.sleep(0.05)

            stream = samples + samples[-REPLAY_TAIL:]
            start = time.perf_counter()
            for index, sample in enumerate(stream):
                line = "R," + ",".join(f"{value:.5f}" for value in sample) + "\n"
                self._write(line)
                if index == NORM_WINDOW - 10:
                    with self.replay_lock:
                        self.replay_state["active"] = True
                # Cadence à 100 Hz sans dérive cumulée.
                target = start + (index + 1) * REPLAY_PERIOD
                remaining = target - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)

            time.sleep(0.6)  # laisse le temps aux dernières prédictions d'arriver
            with self.replay_lock:
                self.replay_state["active"] = False
                hits = self.replay_state["hits"]
                total = self.replay_state["total"]

            if expected and total:
                pct = 100.0 * hits / total
                message = (
                    f"{name} — attendu : {expected} | correct : {hits}/{total} "
                    f"({pct:.0f} %)"
                )
            elif total:
                message = f"{name} — {total} prédictions reçues (pas de geste attendu)"
            else:
                message = f"{name} — aucune prédiction reçue (vérifier le port série)"
            self.queue.put(("replay", message))
        except Exception as exc:  # noqa: BLE001
            self.queue.put(("replay", f"Échec du replay : {exc}"))

    # ------------------------------------------------------------------
    # Boucle UI
    # ------------------------------------------------------------------
    def _poll_queue(self) -> None:
        latest = None
        while True:
            try:
                message = self.queue.get_nowait()
            except queue.Empty:
                break

            kind = message[0]
            if kind == "pred":
                latest = message
                self.pred_times.append(time.time())
                self._count_replay(message[1])
            elif kind == "log":
                self._log(message[1])
                self._handle_info(message[1])
            elif kind == "status":
                self.status_var.set(message[1].replace("STATUS,", "Carte : "))
            elif kind == "replay":
                self.replay_var.set(message[1])
            elif kind == "error":
                self.status_var.set(f"Erreur série : {message[1]}")
                self._log(f"ERREUR : {message[1]}")

        if latest is not None:
            self._apply_prediction(latest[1], latest[2], latest[3], latest[4])

        now = time.time()
        while self.pred_times and now - self.pred_times[0] > 1.0:
            self.pred_times.popleft()

        self.root.after(50, self._poll_queue)

    def _handle_info(self, text: str) -> None:
        if text.startswith("READY"):
            parts = text.split(",")
            if len(parts) >= 4:
                self.model_var.set(
                    f"Modèle embarqué : {parts[1]} | {int(parts[2]) / 1024:.1f} Ko | "
                    f"arène {int(parts[3]) / 1024:.1f} Ko"
                )
        elif text.startswith("INFO"):
            self._log(text)

    def _count_replay(self, name: str) -> None:
        with self.replay_lock:
            state = self.replay_state
            if state["active"] and state["expected"]:
                state["total"] += 1
                if name == state["expected"]:
                    state["hits"] += 1

    def _apply_prediction(
        self, name: str, confidence: float, elapsed_us: int, probs: list[float]
    ) -> None:
        if confidence >= CONFIDENCE_THRESHOLD:
            display = name
            color = "purple" if name == "bruit" else "#1f6feb"
        else:
            display = "incertain"
            color = "gray"

        self.result_label.config(text=f"🎯 {display}", foreground=color)

        ranked = sorted(zip(GESTURE_CLASSES, probs), key=lambda item: item[1], reverse=True)
        self.detail_label.config(
            text=" | ".join(f"{cls} {prob:.0%}" for cls, prob in ranked[:3])
        )

        for index, cls in enumerate(GESTURE_CLASSES):
            current = self.confidence_vars[cls].get()
            smoothed = 0.5 * current + 0.5 * float(probs[index])
            self.confidence_vars[cls].set(round(smoothed, 3))

        fps = len(self.pred_times)
        self.stats_var.set(
            f"{fps} préd./s | inférence {elapsed_us / 1000.0:.2f} ms | "
            f"confiance {confidence:.0%}"
        )

    def _log(self, text: str) -> None:
        self.log_text.config(state="normal")
        self.log_text.insert("end", f"[{time.strftime('%H:%M:%S')}] {text}\n")
        # garde les 200 dernières lignes
        if int(self.log_text.index("end-1c").split(".")[0]) > 200:
            self.log_text.delete("1.0", "2.0")
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def on_quit(self) -> None:
        self.reader_running = False
        self.stop_live()
        ser, self.ser = self.ser, None
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    Esp32GestureApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
