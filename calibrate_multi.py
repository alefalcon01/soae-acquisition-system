import json, numpy as np
from pathlib import Path
from PyQt5 import QtWidgets
from PyQt5.QtWidgets import (
    QFileDialog, QDoubleSpinBox, QLabel, QPushButton, QHBoxLayout, QVBoxLayout,
    QWidget, QMessageBox, QCheckBox, QComboBox
)
import soundfile as sf
from scipy.signal import butter, filtfilt

# Constante universal de referencia sonora (mínima presión sonora audible por humano)
P_REF = 20e-6  # 20 µPa

# Cálculo RMS a la señal x
def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sqrt(np.mean(x**2))

# Segmentación de señal para construir una ventana estable.
def pick_stable_window(x, fs, t0=1.0, t1=4.0):
    i0, i1 = int(t0*fs), int(t1*fs)
    i0 = max(0, min(i0, len(x)))
    i1 = max(i0+1, min(i1, len(x)))
    return x[i0:i1]

# Filtro Butterworth
def butter_bandpass(low, high, fs, order=4):
    nyq = 0.5*fs
    b, a = butter(order, [low/nyq, high/nyq], btype="band")
    return b, a

# Cálculo de la mediana
def mad(a):
    """Median Absolute Deviation (robust spread)."""
    med = np.median(a)
    return np.median(np.abs(a - med))

class CalibMultiApp(QWidget):
# Ventana principal, guarda paths de wav's a procesar
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Calibración SPL (extremo-a-extremo) - Múltiples WAV")
        self.wav_paths = []
        self.init_ui()

	# Layout vertical "principal"
    def init_ui(self):
        layout = QVBoxLayout()

        # Archivos
        self.lbl_files = QLabel("Archivos: (ninguno)")
        btn_files = QPushButton("Abrir WAV de calibración… (puedes seleccionar varios)")
        btn_files.clicked.connect(self.load_wavs)

        # SPL de referencia
        row = QHBoxLayout()
        row.addWidget(QLabel("SPL de referencia (dB):"))
        self.spl_spin = QDoubleSpinBox()
        self.spl_spin.setRange(40.0, 140.0)
        self.spl_spin.setDecimals(1)
        self.spl_spin.setValue(93.8)
        row.addWidget(self.spl_spin)

        # Ventana estable
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Ventana estable [s]:"))
        self.t0_spin = QDoubleSpinBox(); self.t0_spin.setRange(0, 60); self.t0_spin.setDecimals(2); self.t0_spin.setValue(1.0)
        self.t1_spin = QDoubleSpinBox(); self.t1_spin.setRange(0, 60); self.t1_spin.setDecimals(2); self.t1_spin.setValue(4.0)
        row2.addWidget(self.t0_spin)
        row2.addWidget(QLabel("                   -----------------→"))
        row2.addWidget(self.t1_spin)

        # Pasabanda
        self.chk_band = QCheckBox("Aplicar pasabanda 500–5000 Hz (recomendado)")
        self.chk_band.setChecked(True)

        # Selector de modo k
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Selecciona el tipo de k a guardar:"))
        self.k_mode = QComboBox()
        self.k_mode.addItems(["mean", "median", "robust_mean_MAD"])
        self.k_mode.setCurrentText("robust_mean_MAD")  # valor por defecto recomendado
        row3.addWidget(self.k_mode)

        # Botón de calibrar
        btn_go = QPushButton("Calibrar y guardar JSON")
        btn_go.clicked.connect(self.calibrate)

        # Salida
        self.out_label = QLabel("Resultados: —")

        layout.addWidget(self.lbl_files)
        layout.addWidget(btn_files)
        layout.addLayout(row)
        layout.addLayout(row2)
        layout.addWidget(self.chk_band)
        layout.addLayout(row3)
        layout.addWidget(btn_go)
        layout.addWidget(self.out_label)
        self.setLayout(layout)

    def load_wavs(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Abrir WAV de calibración", "", "WAV files (*.wav)")
        if not paths:
            return
        self.wav_paths = [Path(p) for p in paths]
        names = "  |  ".join(p.name for p in self.wav_paths)
        self.lbl_files.setText(f"{len(self.wav_paths)} archivos:\n{names}")

    def calibrate(self):
        if not self.wav_paths:
            QMessageBox.warning(self, "Faltan archivos", "Selecciona al menos un WAV de calibración.")
            return

        SPL_ref = float(self.spl_spin.value())
        t0, t1 = float(self.t0_spin.value()), float(self.t1_spin.value())

        # Cargar primer archivo para fs y nch
        data0, fs0 = sf.read(str(self.wav_paths[0]), always_2d=True)
        nch = data0.shape[1]
        fs = fs0

        xrms_all = []   # (nfiles, nch)
        k_all = []      # (nfiles, nch)
        per_file = []

        # Pasabanda opcional
        apply_band = self.chk_band.isChecked()
        if apply_band:
            b, a = butter_bandpass(500, 5000, fs, order=4)

        # P_ref en Pa
        P_ref = P_REF * (10**(SPL_ref/20.0))

		# Cálculo de la estadística de los datos
        for path in self.wav_paths:
            data, fs_i = sf.read(str(path), always_2d=True)
            
            # Validamos la coerencia de los datos
            if fs_i != fs:
                QMessageBox.warning(self, "Fs inconsistente",
                                    f"{path.name} tiene fs={fs_i} y el primero fs={fs}. Usa la misma fs.")
                return
            if data.shape[1] != nch:
                QMessageBox.warning(self, "Canales inconsistentes",
                                    f"{path.name} tiene {data.shape[1]} canales y el primero {nch}.")
                return
			
			# Selección de la ventana estable
            seg = pick_stable_window(data, fs, t0=t0, t1=t1)
            # Aplicación del filtro (si se solicta)
            if apply_band:
                seg = filtfilt(b, a, seg, axis=0)

			# Calculamos el valor RMS de cada ventana y canal
            xrms = np.array([rms(seg[:, ch]) for ch in range(nch)], dtype=float)
            # Calculamos el valor k de cada ventana y canal
            k = P_ref / np.maximum(xrms, 1e-20)
			
			# Acomulamos los valores calculads de rms y k
            xrms_all.append(xrms)
            k_all.append(k)
            # Los guardamos en un diccionario
            per_file.append({
                "file": str(path),
                "xrms_per_ch": xrms.tolist(),
                "k_pa_per_channel": k.tolist()
            })
		
		# Cambiamos la forma de los datos para su manejo
        xrms_all = np.vstack(xrms_all)  # shape (nfiles, nch)
        k_all = np.vstack(k_all)        # shape (nfiles, nch)

        # Estadísticos por canal
        xrms_mean = xrms_all.mean(axis=0)
        xrms_median = np.median(xrms_all, axis=0)

        k_mean = k_all.mean(axis=0)
        k_median = np.median(k_all, axis=0)

        # Media robusta por median absolute deviation (MAD) (descarta outliers > 3 MAD escalados)
        def robust_mean_by_mad(arr_col):
            med = np.median(arr_col)
            m = mad(arr_col)
            if m <= 0:
                return float(med), np.arange(len(arr_col))
            z = np.abs(arr_col - med) / (m * 1.4826)
            keep = np.where(z <= 3.0)[0]
            return float(arr_col[keep].mean()), keep
		
		# Aplicamos MAD por canal
        k_robust = np.zeros(nch, dtype=float)
        kept_indices = []
        for ch in range(nch):
            km, keep = robust_mean_by_mad(k_all[:, ch])
            k_robust[ch] = km
            kept_indices.append(keep.tolist())

        # Selección según el combo
        mode_req = self.k_mode.currentText()
        if mode_req == "mean":
            k_final = k_mean
        elif mode_req == "median":
            k_final = k_median
        else:  # "robust_mean_MAD"
            k_final = k_robust

		# Generamos el JSON con formato:
        payload = {
            "fs": fs,
            "spl_ref_db": SPL_ref,
            "window_s": [t0, t1],
            "bandpass_applied": apply_band,
            "per_file": per_file,
            "aggregate": {
                "xrms_mean_per_ch": xrms_mean.tolist(),
                "xrms_median_per_ch": xrms_median.tolist(),
                "k_mean_per_ch": k_mean.tolist(),
                "k_median_per_ch": k_median.tolist(),
                "k_robust_mean_MAD_per_ch": k_robust.tolist(),
                "robust_keep_indices_per_ch": kept_indices
            },
            "k_pa_per_channel": k_final.tolist(),  # <- lo que otros scripts usarán
            "k_selection_mode": mode_req,
            "note": "Usar P_est_rms = k * x_rms; SPL = 20*log10(P_est_rms / 20e-6)"
        }

		# Guardamos el JSON
		
		# Para guardar en la carpeta del primer wav cargado hacemos:
        # out = self.wav_paths[0].with_name("calibration_factors.json")
        
        #Para guardar en la carpeta del programa "calibrete_multi.py"
        script_dir = Path(__file__).parent
        out = script_dir / "calibration_factors.json"
        
        with open(out, "w") as f:
            json.dump(payload, f, indent=2)

		# Notificamos que se guardó
        text = " · ".join([f"ch{ch}: {k_final[ch]:.3e} Pa/uRMS" for ch in range(len(k_final))])
        self.out_label.setText(f"Guardado: {out.name}\nModo seleccionado: {mode_req}\n{text}")

if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    w = CalibMultiApp()
    w.resize(820, 300)
    w.show()
    app.exec_()
