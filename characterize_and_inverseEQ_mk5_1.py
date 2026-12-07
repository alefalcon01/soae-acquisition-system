from pathlib import Path
import json

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy import signal

from PyQt5 import QtWidgets
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QGroupBox, QLabel, QFileDialog,
    QMessageBox, QComboBox
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas


def bandpass(sig, fs, lo=500, hi=5000, order=4):
    nyq = 0.5 * fs
    b, a = signal.butter(order, [lo / nyq, hi / nyq], btype="band")
    return signal.filtfilt(b, a, sig)


class PlotCanvas(FigureCanvas):
    def __init__(self):
        self.fig, self.ax = plt.subplots(1, 1, figsize=(5, 2))
        super().__init__(self.fig)
        self.fig.tight_layout()

    def plot_yt(
        self, f, sig1, label1, sig2, label2,
        xlabel="Frequency [Hz]", ylabel="dB", xscale="log"
    ):
        self.ax.clear()
        self.ax.plot(f, sig1, label=label1)
        self.ax.plot(f, sig2, label=label2)
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        self.ax.set_xscale(xscale)
        self.ax.legend(loc="best")
        self.draw()


class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Yanez Charact mk5 (system + env baseline)")

        # Archivos
        self.x_ecm_file = None
        self.y_mic_file = None
        self.env_file = None
        self.k_factor_file = None

        # Params Welch
        self.fs = None
        self.nperseg = int(4096)
        self.noverlap = self.nperseg // 2

        # Resultados exportables
        self.f = None
        self.eq_weight_psd = None
        self.eq_mode = None  # "system" o "env"

        # Para compatibilidad con tu lógica previa
        self.H_inv = None

        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        grp = QGroupBox("Archivos")
        gl = QVBoxLayout()

        # x (referencia)
        self.lbl_ecm = QLabel("x[n] referencia (ECM8000): no cargado")
        btn_ecm = QPushButton("Cargar x[n] (ECM8000)")
        btn_ecm.clicked.connect(self.load_ecm)

        # y (sistema)
        self.lbl_mic = QLabel("y[n] sistema a caracterizar: no cargado")
        btn_mic = QPushButton("Cargar y[n] (sistema)")
        btn_mic.clicked.connect(self.load_mic)

        # y_env (entorno)
        self.lbl_env = QLabel("y_env[n] entorno (baseline): no cargado")
        btn_env = QPushButton("Cargar y_env[n] (entorno)")
        btn_env.clicked.connect(self.load_env)

        # k factor
        self.lbl_k = QLabel("k factor (opcional en entorno): no cargado")
        btn_k = QPushButton("Cargar JSON con k factor")
        btn_k.clicked.connect(self.load_json)

        gl.addWidget(self.lbl_ecm); gl.addWidget(btn_ecm)
        gl.addWidget(self.lbl_mic); gl.addWidget(btn_mic)
        gl.addWidget(self.lbl_env); gl.addWidget(btn_env)
        gl.addWidget(self.lbl_k); gl.addWidget(btn_k)
        grp.setLayout(gl)

        self.selector = QComboBox()
        self.selector.addItems([
            "Caracterización del sistema H y 1/H (requiere x,y,k)",
            "Salida 'Y' y 'Y_EQ' (requiere x,y,k)",
            "Baseline de entorno: EQ desde y_env (solo y_env; k opcional)"
        ])
        self.selector.currentIndexChanged.connect(self.on_selector_change)

        btn_run = QPushButton("Correr")
        btn_run.clicked.connect(self.run)

        self.btn_json = QPushButton("Crear y guardar .JSON")
        self.btn_json.setEnabled(False)
        self.btn_json.clicked.connect(self.json_maker)

        self.canvas = PlotCanvas()

        layout.addWidget(grp)
        layout.addWidget(self.selector)
        layout.addWidget(btn_run)
        layout.addWidget(self.btn_json)
        layout.addWidget(self.canvas)
        self.setLayout(layout)

    # ----------------- Export JSON -----------------
    def json_maker(self):
        """
        Exporta un JSON con:
          - frequencies_hz
          - eq_weight_psd  (multiplicador lineal para PSD)
          - welch_params incluyendo nperseg y noverlap
        """
        if self.f is None or self.eq_weight_psd is None or self.fs is None:
            QMessageBox.warning(self, "Sin datos", "Primero corre el cálculo para generar el EQ.")
            return

        f = np.asarray(self.f, dtype=float)
        w = np.asarray(self.eq_weight_psd, dtype=float)

        # Sanitizar
        w = np.where(np.isfinite(w), w, 1.0)
        w = np.maximum(w, 1e-30)

        band = (500.0, 5000.0)

        # Nombre/descr según modo
        if self.eq_mode == "env":
            name = "equalizer_psd_env"
            desc = ("Vector of weights (PSD multiplier) computed from a single "
                    "environment capture y_env, to flatten baseline before tests.")
        else:
            name = "equalizer_psd_system"
            desc = ("Vector of weights (PSD multiplier) computed from system "
                    "characterization using reference x and measurement y.")

        meta = {
            "name": name,
            "description": desc,
            "sampling_rate_hz": float(self.fs),
            "band_hz": [band[0], band[1]],
            "units": {"frequencies_hz": "Hz", "eq_weight_psd": "linear (multiplier for PSD)"},
            "welch_params": {
                "fs": float(self.fs),
                "nperseg": int(self.nperseg),
                "noverlap": int(self.noverlap),
                "window": "hann",
            },
            "frequencies_hz": f.tolist(),
            "eq_weight_psd": w.tolist(),
        }

        path, _ = QFileDialog.getSaveFileName(self, "Guardar EQ JSON", "", "JSON (*.json)")
        if not path:
            return

        with open(path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)

        QMessageBox.information(self, "OK", f"JSON guardado:\n{path}")

    # ----------------- Loaders -----------------
    def load_ecm(self):
        file, _ = QFileDialog.getOpenFileName(self, "WAV(s) ECM8000", "", "WAV (*.wav)")
        if file:
            self.x_ecm_file = Path(file)
            self.lbl_ecm.setText(f"x cargado: {self.x_ecm_file.name}")

    def load_mic(self):
        file, _ = QFileDialog.getOpenFileName(self, "WAV(s) mic_IN", "", "WAV (*.wav)")
        if file:
            self.y_mic_file = Path(file)
            self.lbl_mic.setText(f"y cargado: {self.y_mic_file.name}")

    def load_env(self):
        file, _ = QFileDialog.getOpenFileName(self, "WAV(s) y_env (entorno)", "", "WAV (*.wav)")
        if file:
            self.env_file = Path(file)
            self.lbl_env.setText(f"y_env cargado: {self.env_file.name}")

    def load_json(self):
        file, _ = QFileDialog.getOpenFileName(self, "JSON file with 'k' factor", "", "JSON (*.json)")
        if file:
            self.k_factor_file = Path(file)
            self.lbl_k.setText(f"k cargado: {self.k_factor_file.name}")

    # ----------------- Helpers -----------------
    def mask_band(self, vec, f, low=500, hi=5000, outside_value=1.0):
        """Deja vec dentro de banda y pone outside_value fuera."""
        f = np.asarray(f)
        vec = np.asarray(vec)
        m = (f >= low) & (f <= hi)
        out = np.ones_like(vec, dtype=float) * float(outside_value)
        out[m] = vec[m]
        return out, m

    def to_mono(self, x):
        x = np.asarray(x)
        return x if x.ndim == 1 else x.mean(axis=1)

    def try_load_k(self):
        """Devuelve k (Pa/V) o None si no hay archivo o falla."""
        if not self.k_factor_file:
            return None
        try:
            with open(str(self.k_factor_file), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return float(data["k_pa_per_channel"][0])
        except Exception:
            return None

    def on_selector_change(self, index):
        # No hace falta lógica aquí; pero puedes habilitar/ocultar cosas si quieres
        pass

    # ----------------- CORE -----------------
    def run(self):
        mode = self.selector.currentIndex()
        band = (500, 5000)
        ref_pa = 20e-6

        # --------- MODO 2: Baseline entorno (solo y_env) ---------
        if mode == 2:
            if not self.env_file:
                QMessageBox.warning(self, "Falta archivo", "Carga y_env (entorno) para este modo.")
                return

            y_env, fs = sf.read(str(self.env_file))
            y_env = self.to_mono(y_env)

            y_env = bandpass(y_env, fs=fs, lo=band[0], hi=band[1])

            f, Syy_env = signal.welch(
                y_env, fs,
                window="hann",
                nperseg=self.nperseg,
                noverlap=self.noverlap
            )

            # Construir eq_weight_psd = S_ref / Syy_env en banda; fuera de banda = 1
            eps = 1e-30
            Syy_safe = np.maximum(Syy_env, eps)

            # Normalización: que el peso "promedio" en banda sea ~1
            _, mb = self.mask_band(Syy_safe, f, low=band[0], hi=band[1], outside_value=np.nan)
            S_band = Syy_safe[mb]
            S_ref = np.median(S_band) if S_band.size else 1.0

            w_raw = S_ref / Syy_safe
            w, _ = self.mask_band(w_raw, f, low=band[0], hi=band[1], outside_value=1.0)

            # Guardar resultados
            self.f = f
            self.fs = fs
            self.eq_weight_psd = w
            self.eq_mode = "env"

            # Para que tu GUI no se rompa si esperabas H_inv en algún lado:
            self.H_inv = np.sqrt(np.maximum(w, 0.0))  # porque w = (1/H)^2 (análogo)
            self.btn_json.setEnabled(True)

            # Graficar: PSD original vs PSD “aplanada” (en dB relativo)
            Syy_eq = Syy_env * w

            k = self.try_load_k()
            if k is not None:
                # dB SPL/Hz aproximado
                S_pa = (k**2) * Syy_env
                S_eq_pa = (k**2) * Syy_eq
                dB = 10*np.log10(np.maximum(S_pa/(ref_pa**2), 1e-30))
                dB_eq = 10*np.log10(np.maximum(S_eq_pa/(ref_pa**2), 1e-30))
                self.canvas.plot_yt(f, dB, "Entorno Syy (dB SPL/Hz)", dB_eq, "Entorno ecualizado")
            else:
                dB = 10*np.log10(np.maximum(Syy_env, 1e-30))
                dB_eq = 10*np.log10(np.maximum(Syy_eq, 1e-30))
                self.canvas.plot_yt(f, dB, "Entorno Syy (dB re V²/Hz)", dB_eq, "Entorno ecualizado")

            return

        # --------- MODOS 0 y 1: Sistema (x,y,k) ---------
        if (not self.x_ecm_file) or (not self.y_mic_file) or (not self.k_factor_file):
            QMessageBox.warning(self, "Faltan archivos", "Para estos modos carga x, y y el JSON de k.")
            return

        x_sig, fs1 = sf.read(str(self.x_ecm_file))
        y_sig, fs2 = sf.read(str(self.y_mic_file))

        x_sig = self.to_mono(x_sig)
        y_sig = self.to_mono(y_sig)

        if fs1 != fs2:
            QMessageBox.critical(self, "Error", "Las frecuencias de muestreo no son iguales.")
            return

        x_sig = bandpass(x_sig, fs=fs1, lo=band[0], hi=band[1])
        y_sig = bandpass(y_sig, fs=fs2, lo=band[0], hi=band[1])

        f, Sxx = signal.welch(
            x_sig, fs1, window="hann",
            nperseg=self.nperseg, noverlap=self.noverlap
        )
        _, Syy = signal.welch(
            y_sig, fs2, window="hann",
            nperseg=self.nperseg, noverlap=self.noverlap
        )

        # H ~ sqrt(Syy/Sxx)
        H = np.sqrt(Syy / np.maximum(Sxx, 1e-30))
        magH = np.maximum(np.abs(H), 1e-12)

        # 1/H solo en banda; fuera = 1
        H_inv_raw = 1.0 / magH
        H_inv, _ = self.mask_band(H_inv_raw, f, low=band[0], hi=band[1], outside_value=1.0)

        # Pesos para PSD: (1/H)^2
        eq_weight_psd = H_inv**2

        # k para dB SPL
        with open(str(self.k_factor_file), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        k = float(data["k_pa_per_channel"][0])

        # Guardar resultados
        self.f = f
        self.H_inv = H_inv
        self.eq_weight_psd = eq_weight_psd
        self.fs = fs1
        self.eq_mode = "system"
        self.btn_json.setEnabled(True)

        # Plot según selector
        if mode == 1:
            eq_y = Syy * eq_weight_psd

            Syy_pa = (k**2) * Syy
            eq_y_pa = (k**2) * eq_y

            Syy_dBSPL = 10 * np.log10(np.maximum(Syy_pa / (ref_pa**2), 1e-30))
            eq_y_dBSPL = 10 * np.log10(np.maximum(eq_y_pa / (ref_pa**2), 1e-30))

            self.canvas.plot_yt(f, Syy_dBSPL, "Syy (dB SPL/Hz)", eq_y_dBSPL, "Syy ecualizada")
        else:
            Hmag_db = 20 * np.log10(np.maximum(magH, 1e-12))
            Hinv_db = 20 * np.log10(np.maximum(H_inv, 1e-12))
            self.canvas.plot_yt(f, Hmag_db, "|H(f)| (dB)", Hinv_db, "|1/H(f)| (dB)", ylabel="Gain [dB ref V/V]")


if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    w = App()
    w.resize(800, 420)
    w.show()
    app.exec_()
