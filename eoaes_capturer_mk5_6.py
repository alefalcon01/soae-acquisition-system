import sys
import subprocess
import datetime
import re
import json
import numpy as np
import soundfile as sf
import signal
import threading
import sounddevice as sd
import time
from scipy.signal import welch, butter, filtfilt, lfilter
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import QThread, pyqtSignal, QObject
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog, QMessageBox,
    QCheckBox, QGroupBox, QComboBox, QAction, QStackedWidget
)
from pathlib import Path
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
from pcm1808_manager import PCMManager

# Función de formato tiempo transcurrido
def fmt_hms(seconds: int) -> str:
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"

class StreamNLMSWorker(QtCore.QThread):
    psd_ready = pyqtSignal(object, object, object, object, object)  # f, Pxx, Pxx_eq, dB, dB_eq
    clean_signal_ready = pyqtSignal(object, int)  # señal limpia, fs
    status = pyqtSignal(str)
    
    def __init__(self, device: str, fs=44100, channels=2, filt_len=64, mu=0.1, eps=1e-8, 
                 adapt_step=4, ring_seconds=1.0, psd_seconds=2.0, update_interval=1.0, 
                 nperseg=4096, band=(500.0, 5000.0), k_pa_per_channel=1.0, 
                 eq_f=None, eq_w=None, ref_pa=20e-6, parent=None):
        super().__init__(parent)
        self.device = device
        self.fs = int(fs)
        self.channels = int(channels)
        # NLMS
        self.L = int(filt_len)
        self.mu = float(mu)
        self.eps = float(eps)
        self.adapt_step = int(adapt_step)
        # Buffers
        self.ring_len = int(self.fs * float(ring_seconds))
        self.ring = np.zeros((self.ring_len, self.channels), dtype=np.float32)
        self.write_idx = 0
        self.read_idx = 0
        self.lock = threading.Lock()
        self.new_data_event = threading.Event()
        self.running = False
        self.counter = 0
        self.w = np.zeros(self.L, dtype=np.float32)
        self.xbuf = np.zeros(self.L, dtype=np.float32)
        
        # Buffer para la señal limpia (para guardar la última ventana)
        self.clean_signal_buffer = None  # Almacenará la última señal limpia procesada
        self.clean_signal_fs = self.fs
        
        # PSD snapshot del "limpio"
        self.psd_len = int(self.fs * float(psd_seconds))
        self.clean_ring = np.zeros(self.psd_len, dtype=np.float64)
        self.clean_widx = 0
        self.clean_fill = 0
        self.update_interval = float(update_interval)
        self.nperseg = int(nperseg)
        self.band = band
        
        # Cal / EQ
        self.k = float(k_pa_per_channel)
        self.eq_f = None if eq_f is None else np.asarray(eq_f, dtype=float)
        self.eq_w = None if eq_w is None else np.asarray(eq_w, dtype=float)
        self.ref = float(ref_pa)
        self._stream = None
        self._last_status_t = 0.0
        # Nueva variable para el audio callback
        self._ovf_count = 0
        self._last_report = time.monotonic()
        
        # Filtro pasabanda (para PSD) - filtfilt (offline-style) sobre el snapshot
        ny = 0.5 * self.fs
        b, a = butter(8, [band[0]/ny, band[1]/ny], btype="band")
        self.bp_b = b
        self.bp_a = a
    
    def stop(self):
        self.running = False
        self.new_data_event.set()
    
    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            self._ovf_count += 1
        data = np.asarray(indata, dtype=np.float32)
        nf = int(frames)
        with self.lock:
            idx = self.write_idx
            if idx + nf <= self.ring_len:
                self.ring[idx:idx+nf, :] = data
            else:
                first = self.ring_len - idx
                self.ring[idx:, :] = data[:first, :]
                self.ring[:nf-first, :] = data[first:, :]
            self.write_idx = (idx + nf) % self.ring_len
            self.new_data_event.set()
    
    def _read_block_max(self, max_frames: int):
        with self.lock:
            r = self.read_idx
            w = self.write_idx
            if w == r:
                return None
            if w > r:
                avail = w - r
            else:
                avail = (self.ring_len - r) + w
            nf = min(avail, max_frames)
            end = r + nf
            if end <= self.ring_len:
                block = self.ring[r:end, :].copy()
            else:
                first = self.ring_len - r
                block = np.vstack((self.ring[r:, :], self.ring[:nf-first, :])).copy()
            self.read_idx = (r + nf) % self.ring_len
            return block
    
    def _push_clean(self, e_block: np.ndarray):
        """Guarda e[n] (limpio) en un ring para calcular PSD de ventana fija."""
        x = np.asarray(e_block, dtype=np.float64)
        n = x.size
        if n == 0:
            return
        idx = self.clean_widx
        if idx + n <= self.psd_len:
            self.clean_ring[idx:idx+n] = x
        else:
            first = self.psd_len - idx
            self.clean_ring[idx:] = x[:first]
            self.clean_ring[:n-first] = x[first:]
        self.clean_widx = (idx + n) % self.psd_len
        self.clean_fill = min(self.psd_len, self.clean_fill + n)
    
    def _snapshot_clean(self):
        """Devuelve vector ordenado (antiguo->nuevo) del ring limpio."""
        if self.clean_fill < self.psd_len:
            return self.clean_ring[:self.clean_fill].copy()
        idx = self.clean_widx
        return np.concatenate((self.clean_ring[idx:], self.clean_ring[:idx]))
    
    def get_last_clean_signal(self):
        """Retorna la última señal limpia almacenada."""
        if self.clean_signal_buffer is not None:
            return self.clean_signal_buffer.copy(), self.clean_signal_fs
        return None, None
    
    def _compute_psd(self, clean_signal):
        # Calibrar a Pa (si k aplica a tu escala)
        sig_pa = clean_signal * self.k
        # Bandpass (como en offline, fase cero sobre ventana)
        try:
            sig_f = lfilter(self.bp_b, self.bp_a, sig_pa)
        except Exception:
            sig_f = sig_pa
        f, Pxx = welch(sig_f, fs=self.fs, nperseg=min(self.nperseg, len(sig_f)))
        # Igualación (si existe)
        if self.eq_f is not None and self.eq_w is not None and len(self.eq_f) == len(f) and np.allclose(self.eq_f, f):
            Pxx_eq = Pxx * (self.eq_w)
        else:
            Pxx_eq = Pxx
        # dB SPL (PSD -> Pa^2/Hz relativo a ref^2)
        dB = 10*np.log10(np.maximum(Pxx/(self.ref**2), 1e-30))
        dB_eq = 10*np.log10(np.maximum(Pxx_eq/(self.ref**2), 1e-30))
        return f, Pxx, Pxx_eq, dB, dB_eq
    
    def run(self):
        self.running = True
        self.counter = 0
        self.status.emit("STREAM: Corriendo...")
        
        # Arranca stream en este hilo
        self._stream = sd.InputStream(
            samplerate=self.fs,
            device=self.device,
            channels=self.channels,
            callback=self._audio_callback,
            blocksize=2048,
        )
        self._stream.start()
        
        last_emit = time.monotonic()
        
        try:
            while self.running:
                self.new_data_event.wait(timeout=0.2)
                self.new_data_event.clear()
                if not self.running:
                    break
                
                block = self._read_block_max(4096)
                if block is None:
                    continue
                
                d = block[:, 0]
                x = block[:, 1]
                nblock = len(d)
                if nblock == 0:
                    continue
                
                e_out = np.zeros(nblock, dtype=np.float32)
                
                # NLMS sample-by-sample
                for n in range(nblock):
                    self.xbuf[1:] = self.xbuf[:-1]
                    self.xbuf[0] = x[n]
                    y = np.dot(self.w, self.xbuf)
                    e = d[n] - y
                    e_out[n] = e
                    if (self.counter % self.adapt_step) == 0:
                        norm = float(np.dot(self.xbuf, self.xbuf) + self.eps)
                        self.w += (self.mu * e / norm) * self.xbuf
                    self.counter += 1
                
                # Guardar señal limpia en buffer
                self.clean_signal_buffer = e_out.copy()
                
                # Guardar limpio para PSD
                self._push_clean(e_out)
                
                # Reporte de overflow
                if self._ovf_count:
                    self.status.emit(f"STREAM: Corriendo...(Input overflow x {self._ovf_count})")
                
                # Emitir PSD cada update_interval si ya hay suficientes muestras
                now = time.monotonic()
                if (now - last_emit) >= self.update_interval and self.clean_fill >= self.psd_len:
                    last_emit = now
                    snap = self._snapshot_clean()
                    f, Pxx, Pxx_eq, dB, dB_eq = self._compute_psd(snap)
                    self.psd_ready.emit(f, Pxx, Pxx_eq, dB, dB_eq)
                    # Emitir la señal limpia completa que se usó para la PSD
                    self.clean_signal_ready.emit(snap, self.fs)
                    
        finally:
            try:
                if self._stream is not None:
                    self._stream.stop()
                    self._stream.close()
            except Exception:
                pass
            self.status.emit("STREAM: detenido.")

class PSDCanvas(FigureCanvas):
    def __init__(self):
        self.fig, self.ax = plt.subplots(figsize=(7.5, 4.5), tight_layout=True)
        super().__init__(self.fig)
        self.mode = "PSD V2Hz"
    
    def set_mode(self, mode:str):
        self.mode = mode
    
    def plot_yt(self, f, sig, sig_eq, sig_dB, sig_eq_dB):
        self.ax.clear()
        if self.mode == "PSD_dBSPL":
            self.ax.plot(f, sig_eq_dB, label="Señal*(1/H)")
            self.ax.set_xlabel("Hz")
            self.ax.set_xlim([50,5500])
            self.ax.set_ylabel("dB SPL")
            self.ax.legend(loc="best")
            self.draw()
        else:
            self.ax.plot(f, sig_eq, label="Señal*(1/H)")
            self.ax.set_xlabel("Hz")
            self.ax.set_xlim([50,5500])
            self.ax.set_ylabel("Pa²/Hz")
            self.ax.legend(loc="best")
            self.draw()
    
    def plot_from_wav(self, f, sig, sig_eq, sig_dB, sig_eq_dB):
        """Método específico para graficar señales importadas de WAV"""
        self.ax.clear()
        if self.mode == "PSD_dBSPL":
            self.ax.plot(f, sig_eq_dB, label="Señal importada")
            self.ax.set_xlabel("Hz")
            self.ax.set_xlim([50,5500])
            self.ax.set_ylabel("dB SPL")
            self.ax.legend(loc="best")
            self.draw()
        else:
            self.ax.plot(f, sig_eq, label="Señal importada")
            self.ax.set_xlabel("Hz")
            self.ax.set_xlim([50,5500])
            self.ax.set_ylabel("Pa²/Hz")
            self.ax.legend(loc="best")
            self.draw()

class ModeStreamWidget(QWidget):
    def __init__(self, mainwindow, switch_callback):
        super().__init__()
        self.main = mainwindow
        self.worker = None
        self.ref = 20e-6
        self.cwd = Path.cwd()
        self.cal_json_path = self.cwd / "calibration_factors.json"
        self.eqf_json_path = self.cwd / "inverse_eq.json"
        self.last_clean_signal = None  # Almacenar última señal limpia para guardar
        self.last_clean_fs = None
        
        self.last_imported_signal = None  # Para almacenar la señal importada
        self.current_display_mode = "live"  # "live" o "imported"
        
        layout = QVBoxLayout()
        layout.addWidget(QLabel("<b>Modo STREAM (NLMS + PSD en vivo)</b>"))
        
        # ---- controles principales ----
        row = QHBoxLayout()
        self.btn_start = QPushButton("Iniciar STREAM")
        self.btn_start.clicked.connect(self.toggle_stream)
        row.addWidget(self.btn_start)
        
        self.btn_import = QPushButton("Importar señal .WAV")
        self.btn_import.clicked.connect(self.import_wav_signal)
        row.addWidget(self.btn_import)
        
        self.status_label = QLabel("Estado: Listo")
        row.addWidget(self.status_label, 1)
        layout.addLayout(row)
        
        # ---- escala PSD ----
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Escala de gráfica:"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["PSD Pa²/Hz", "PSD (dB-SPL/Hz)"])
        self.cmb_mode.currentIndexChanged.connect(self._mode_changed)
        mode_row.addWidget(self.cmb_mode)
        layout.addLayout(mode_row)
        
        # ---- intervalo de actualización ----
        upd_row = QHBoxLayout()
        upd_row.addWidget(QLabel("Actualizar cada:"))
        self.cmb_upd = QComboBox()
        self.cmb_upd.addItems(["0.5 s", "1.0 s", "2.0 s", "3.0 s", "60.0 s", "120.0 s", "180.0 s"])
        self.cmb_upd.setCurrentText("180.0 s")
        upd_row.addWidget(self.cmb_upd)
        layout.addLayout(upd_row)
        
        # Detner y reiniciar el stream cuando el usuario cambie el cmb_upd
        self.cmb_upd.currentIndexChanged.connect(self._on_interval_changed)
        
        # ---- Canvas ----
        self.canvas = PSDCanvas()
        layout.addWidget(self.canvas, 1)
        
        # ---- cambio de modo ----
        self.btn_switch = QPushButton("Ir al modo OFFLINE")
        self.btn_switch.clicked.connect(switch_callback)
        layout.addWidget(self.btn_switch)
        
        self.setLayout(layout)
    
    def _on_interval_changed(self, idx):
        if self.worker is not None:
            self.stop_stream()
            self.start_stream()
    
    def _mode_changed(self, idx):
        mode = self.cmb_mode.currentText()
        if "dB-SPL" in mode:
            self.canvas.set_mode("PSD_dBSPL")
        else:
            self.canvas.set_mode("PSD_V2Hz")
        # Si hay una señal importada o última señal, actualizar gráfica con nuevo modo
        if hasattr(self, 'last_imported_data') and self.last_imported_data:
            self._update_canvas_with_data(self.last_imported_data)
    
    def _get_update_interval(self):
        txt = self.cmb_upd.currentText().replace(" s", "").strip()
        try:
            return float(txt)
        except Exception:
            return 1.0
    
    def toggle_stream(self):
        if self.worker is None:
            self.start_stream()
        else:
            self.stop_stream()
    
    def start_stream(self):
        # Cargar EQ
        try:
            with open(str(self.eqf_json_path), "r") as ef:
                data = json.load(ef)
                fs = int(data["welch_params"]["fs"])
                nperseg = int(data["welch_params"]["nperseg"])
                eq_f = np.asarray(data.get("frequencies_hz", []), dtype=float)
                eq_w = np.asarray(data.get("eq_weight_psd", []), dtype=float)
        except Exception:
            QMessageBox.warning(self, "EQ", f"No se pudo leer {self.eqf_json_path}. STREAM correrá sin EQ.")
            fs = 44100
            nperseg = 4096
            eq_f = None
            eq_w = None
        
        # Cargar calibración
        try:
            with open(str(self.cal_json_path), "r") as kf:
                data_cal = json.load(kf)
                k = float(data_cal["k_pa_per_channel"][0])
        except Exception:
            QMessageBox.warning(self, "Calibración", f"No se pudo leer {self.cal_json_path}. Usaré k=1.0")
            k = 1.0
        
        upd = self._get_update_interval()
        
        psd_duration = upd
        
        self.worker = StreamNLMSWorker(
            device=self.main.device,
            fs=fs,
            nperseg=nperseg,
            update_interval=upd,
            k_pa_per_channel=k,
            eq_f=eq_f,
            eq_w=eq_w,
            ref_pa=self.ref,
            filt_len=64,
            mu=0.1,
            adapt_step=4,
            psd_seconds= psd_duration, # 5.0,
            ring_seconds=1.0
        )
        
        self.worker.psd_ready.connect(self._on_psd)
        self.worker.clean_signal_ready.connect(self._on_clean_signal)
        self.worker.status.connect(self._on_status)
        self.worker.start()
        
        self.btn_start.setText("Detener STREAM")
        self.status_label.setText("Estado: STREAM corriendo...")
    
    def stop_stream(self):
        if self.worker is None:
            return
        
        # Preguntar si desea guardar la última señal adquirida
        if self.last_clean_signal is not None:
            reply = QMessageBox.question(
                self, 
                "Guardar señal",
                "¿Desea guardar la última señal adquirida?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                self.save_clean_signal()
        
        self.worker.stop()
        self.worker.wait(2000)
        self.worker = None
        self.btn_start.setText("Iniciar STREAM")
        self.status_label.setText("Estado: Listo")
    
    def save_clean_signal(self):
        """Guarda la última señal limpia en un archivo WAV"""
        if self.last_clean_signal is None:
            QMessageBox.warning(self, "Error", "No hay señal para guardar")
            return
        
        # Generar nombre base
        ts = datetime.datetime.now().strftime("%d%m%y_%H%M%S")
        default_name = f"clean_signal_{ts}.wav"
        default_path = str(self.cwd / default_name)
        
        # Diálogo para guardar archivo
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar señal limpia",
            default_path,
            "Archivos WAV (*.wav)"
        )
        
        if file_path:
            try:
                # Asegurar que la señal sea 1D (mono) para guardar como mono
                if self.last_clean_signal.ndim > 1:
                    signal_to_save = self.last_clean_signal.flatten()
                else:
                    signal_to_save = self.last_clean_signal
                
                # Guardar como float32 (formato común)
                sf.write(file_path, signal_to_save, self.last_clean_fs)
                QMessageBox.information(self, "Éxito", f"Señal guardada en:\n{file_path}\n(Formato mono)")
                self.status_label.setText(f"Señal guardada: {Path(file_path).name}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"No se pudo guardar el archivo:\n{e}")
        
    def import_wav_signal(self):
        """Importa una señal WAV y la procesa para graficarla"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar archivo WAV",
            str(self.cwd),
            "Archivos WAV (*.wav)"
        )
        
        if not file_path:
            return
        
        try:
            # Cargar archivo WAV con always_2d=False para detectar el formato real
            wav_data, fs = sf.read(file_path, always_2d=False)
            
            # Determinar si es mono o estéreo
            if wav_data.ndim == 1:
                # Es mono (1 canal)
                signal = wav_data.astype(np.float64)
                self.status_label.setText(f"Archivo mono cargado: {Path(file_path).name}")
            elif wav_data.ndim == 2:
                # Es estéreo (2 canales)
                if wav_data.shape[1] < 2:
                    # Si tiene menos de 2 canales, usar el primero
                    signal = wav_data[:, 0].astype(np.float64)
                    self.status_label.setText(f"Archivo con {wav_data.shape[1]} canal(es) cargado, usando canal 1")
                else:
                    # Usar el canal izquierdo (micrófono)
                    signal = wav_data[:, 0].astype(np.float64)
                    self.status_label.setText(f"Archivo estéreo cargado, usando canal izquierdo")
            else:
                QMessageBox.warning(self, "Formato", "Formato de archivo no reconocido")
                return
            
            # Cargar parámetros de calibración y EQ
            try:
                with open(str(self.eqf_json_path), "r") as ef:
                    data = json.load(ef)
                    fs_eq = int(data["welch_params"]["fs"])
                    nperseg = int(data["welch_params"]["nperseg"])
                    eq_f = np.asarray(data.get("frequencies_hz", []), dtype=float)
                    eq_w = np.asarray(data.get("eq_weight_psd", []), dtype=float)
            except Exception:
                QMessageBox.warning(self, "EQ", f"No se pudo leer {self.eqf_json_path}. Se procesará sin EQ.")
                fs_eq = fs
                nperseg = 4096
                eq_f = None
                eq_w = None
            
            # Cargar calibración
            try:
                with open(str(self.cal_json_path), "r") as kf:
                    data_cal = json.load(kf)
                    k = float(data_cal["k_pa_per_channel"][0])
            except Exception:
                QMessageBox.warning(self, "Calibración", f"No se pudo leer {self.cal_json_path}. Usaré k=1.0")
                k = 1.0
            
            # Calibrar señal
            signal_cal = signal * k
            
            # Aplicar filtro pasabandas
            ny = 0.5 * fs
            b, a = butter(8, [500.0/ny, 5000.0/ny], btype="band")
            signal_fil = filtfilt(b, a, signal_cal)
            
            # Calcular PSD
            f, Pxx = welch(signal_fil, fs=fs, nperseg=nperseg)
            
            # Aplicar EQ si está disponible y las frecuencias coinciden
            if eq_f is not None and eq_w is not None and len(eq_f) == len(f) and np.allclose(eq_f, f):
                Pxx_eq = Pxx * (eq_w)
            else:
                Pxx_eq = Pxx
            
            # Calcular dB SPL
            dB = 10 * np.log10(np.maximum(Pxx / (self.ref**2), 1e-30))
            dB_eq = 10 * np.log10(np.maximum(Pxx_eq / (self.ref**2), 1e-30))
            
            # Almacenar datos para posible actualización cuando cambie el modo
            self.last_imported_data = (f, Pxx, Pxx_eq, dB, dB_eq)
            
            # Actualizar gráfica
            self._update_canvas_with_data(self.last_imported_data)
            
            # Almacenar también la señal original para referencia
            self.last_imported_signal = signal
            
            self.status_label.setText(f"Archivo procesado: {Path(file_path).name}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No se pudo procesar el archivo:\n{e}")

    
    def _update_canvas_with_data(self, data):
        """Actualiza el canvas con los datos proporcionados"""
        f, Pxx, Pxx_eq, dB, dB_eq = data
        mode = self.cmb_mode.currentText()
        
        if "dB-SPL" in mode:
            self.canvas.plot_from_wav(f, Pxx, Pxx_eq, dB, dB_eq)
        else:
            self.canvas.plot_from_wav(f, Pxx, Pxx_eq, dB, dB_eq)
        self.current_display_mode = "imported"
    
    @QtCore.pyqtSlot(str)
    def _on_status(self, msg):
        self.status_label.setText(f"Estado: {msg}")
    
    @QtCore.pyqtSlot(object, object, object, object, object)
    def _on_psd(self, f, Pxx, Pxx_eq, dB, dB_eq):
        # Actualiza canvas en el hilo GUI (seguro)
        self.canvas.plot_yt(f, Pxx, Pxx_eq, dB, dB_eq)
        self.current_display_mode = "live"
    
    @QtCore.pyqtSlot(object, int)
    def _on_clean_signal(self, clean_signal, fs):
        """Almacena la última señal limpia recibida del worker"""
        self.last_clean_signal = clean_signal
        self.last_clean_fs = fs

class ModeOfflineWidget(QWidget):
    def __init__(self, mainwindow, switch_callback):
        super().__init__()
        self.main = mainwindow
        self.rec_proc = None
        # Variables de clase
        self.ref = 20e-6
        
        # Widget layout
        layout = QVBoxLayout()
        layout.addWidget(QLabel("<b>Modo OFFLINE</b>"))
        
        # ------------ Nombre de Prueba -----------
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Nombre del sujeto:"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Ej.: Alejandro")
        row1.addWidget(self.name_edit, 1)
        layout.addLayout(row1)
        
        # Rutas base
        self.cwd = Path.cwd()
        self.cal_json_path = self.cwd / "calibration_factors.json"
        self.eqf_json_path = self.cwd / "inverse_eq.json"
        
        # -------------- Botones principales -----------
        row2 = QHBoxLayout()
        self.btn_init = QPushButton("Iniciar adquisición")
        self.btn_init.clicked.connect(self.toggle_recording)
        row2.addWidget(self.btn_init)
        
        self.btn_import = QPushButton("Importar Señal WAV")
        self.btn_import.clicked.connect(self.load_signal)
        row2.addWidget(self.btn_import)
        
        self.btn_proc = QPushButton("Procesar Señal")
        self.btn_proc.clicked.connect(self.proc_signal)
        row2.addWidget(self.btn_proc)
        layout.addLayout(row2)
        
        # --------------- Vector de Info ---------------
        info_row = QHBoxLayout()
        # Cronómetro
        self.elapsed_sec = 0
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.update_timer)
        self.timer_label = QLabel("Tiempo: 00:00:00")
        font = self.timer_label.font()
        font.setPointSize(font.pointSize() + 2)
        self.timer_label.setFont(font)
        info_row.addWidget(self.timer_label)
        
        # Estado
        self.status_label = QLabel("Estado: Listo")
        info_row.addWidget(self.status_label)
        layout.addLayout(info_row)
        
        # ------------- Opción de análisis ------------
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Escala de gráfica:"))
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["PSD Pa²/Hz", "PSD (dB-SPL/Hz)"])
        self.cmb_mode.currentIndexChanged.connect(self._mode_changed)
        mode_row.addWidget(self.cmb_mode)
        layout.addLayout(mode_row)
        
        # --------------- CANVAS -------------
        self.canvas = PSDCanvas()
        layout.addWidget(self.canvas, 1)
        
        # ------------ Cambio de cambio de Modo ---------
        self.btn_switch = QPushButton("Ir al modo STREAM")
        self.btn_switch.clicked.connect(switch_callback)
        layout.addWidget(self.btn_switch)
        
        # ---------------- Seteo de UI ---------------
        self.setLayout(layout)
    
    def _mode_changed(self, idx):
        mode = self.cmb_mode.currentText()
        if "dB-SPL" in mode:
            self.canvas.set_mode("PSD_dBSPL")
        else:
            self.canvas.set_mode("PSD_V2Hz")
    
    def update_timer(self):
        self.elapsed_sec += 1
        self.timer_label.setText(f"Tiempo: {fmt_hms(self.elapsed_sec)}")
    
    def reset_timer(self):
        self.elapsed_sec = 0
        self.timer_label.setText(f"Tiempo: 00:00:00")
    
    def toggle_recording(self):
        if self.rec_proc is None:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        name = self.name_edit.text().strip() or "Sujeto"
        ts = datetime.datetime.now().strftime("%d%m%y_%H%M%S")
        filename = f"{name}{ts}.wav"
        self.record_path = str(Path.cwd() / filename)
        
        cmd = [
            "arecord", "-D", self.main.device, "-f", "S32_LE",
            "-r", "44100", "-c", "2", "-t", "wav", self.record_path,
        ]
        
        try:
            self.rec_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No pude iniciar arecord: {e}")
            self.rec_proc = None
            return
        
        self.reset_timer()
        self.timer.start()
        self.btn_init.setText("Finalizar adquisición")
        self.status_label.setText(f"Grabando -> {self.record_path}")
    
    def stop_recording(self):
        if not self.rec_proc:
            return
        try:
            self.rec_proc.send_signal(signal.SIGINT)
            self.rec_proc.wait(timeout=5)
        except Exception:
            self.rec_proc.kill()
        finally:
            self.rec_proc = None
            self.btn_init.setText("Iniciar adquisición")
            self.status_label.setText("Grabación finalizada")
            if self.timer.isActive():
                self.timer.stop()
    
    def preguntar_y_cargar(self):
        respuesta = QMessageBox.question(
            self, "File", "No hay archivo grabado aún.\n¿Desea cargar un archivo .WAV?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if respuesta == QMessageBox.Yes:
            file_path, _ = QFileDialog.getOpenFileName(
                self, "Seleccionar archivo WAV", "", "Archivos WAV (*.wav)"
            )
            if file_path:
                return file_path
        return None
    
    def load_signal(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo WAV", "", "Archivos WAV (*.wav)"
        )
        if not file_path:
            return
        self.record_path = file_path
        self.status_label.setText(f"Archivo cargado: {self.record_path}")
    
    def proc_signal(self):
        if not hasattr(self, 'record_path') or self.record_path is None:
            self.record_path = self.preguntar_y_cargar()
            if self.record_path is None:
                return
        
        self.status_label.setText(f"Procesando {self.record_path}")
        
        # Abrimos los datos de ecualización
        try:
            with open(str(self.eqf_json_path), "r") as ef:
                data = json.load(ef)
                self.fs = int(data["welch_params"]["fs"])
                self.nperseg = int(data["welch_params"]["nperseg"])
                self.eq_f = np.asarray(data.get('frequencies_hz', []), dtype=float)
                self.eq_w = np.asarray(data.get('eq_weight_psd', []), dtype=float)
        except Exception as e:
            QMessageBox.critical(self, "File", f"No se encuentra el archivo de ecualización:\n{self.eqf_json_path}\nSe procede sin calibrar")
            return
        
        # Cargamos el factor de calibración
        try:
            with open(str(self.cal_json_path), "r") as kf:
                data_cal = json.load(kf)
                k = data_cal["k_pa_per_channel"][0]
        except Exception:
            QMessageBox.critical(self, "File", f"No se encuentra el archivo de calibración:\n{self.cal_json_path}")
            return
        
        # Leemos datos del .wav adquirido
        try:
            wav_data, fs = sf.read(str(self.record_path), always_2d=True)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No pude leer el WAV: {e}")
            return
        
        if wav_data.shape[1] < 2:
            QMessageBox.warning(self, "Formato", "Se espera WAV estéreo (2 canales).")
            return
        
        xL = wav_data[:, 0].astype(np.float64)
        xR = wav_data[:, 1].astype(np.float64)
        
        # Calibramos la señal extraida del .wav
        xL_cal = xL * float(k)
        
        # Aplicamos filtro pasabandas
        ny = 0.5*fs
        b, a = butter(8, [500.0/ny, 5000.0/ny], btype="band")
        xL_fil = filtfilt(b, a, xL_cal)
        
        # Realizamos PSD por welch a daots wav
        fL, PxxL = welch(xL_fil, fs=fs, nperseg=self.nperseg)
        
        if np.array_equal(self.eq_f, fL):
            # Quitamos la influencia del sistema
            PxxL_eq = PxxL * self.eq_w
        else:
            QMessageBox.warning(self, "Incompatibilidad", "Vectores de frecuencia distintos.")
            return
        
        # Convertimos a presión (Pa²/Hz)
        PxxL_pa = PxxL
        PxxL_eq_pa = PxxL_eq
        
        # Convertimos a dB SPL
        PxxL_dBSPL = 10*np.log10(np.maximum(PxxL_pa/(self.ref**2), 1e-30))
        PxxL_eq_dBSPL = 10*np.log10(np.maximum(PxxL_eq_pa/(self.ref**2), 1e-30))
        
        # Graficamos
        self.canvas.plot_yt(fL, PxxL, PxxL_eq, PxxL_dBSPL, PxxL_eq_dBSPL)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("EOAEs Capture")
        self.resize(800, 440)
        
        # Parámetros base
        self.cwd = Path.cwd()
        self.calib_json_path = self.cwd / "calibration_factors.json"
        self.inv_json_path = self.cwd / "inverse_eq.json"
        
        # Menú
        self._build_menu()
        
        self.stack = QStackedWidget()
        self.stream_mode = ModeStreamWidget(self, self.switch_to_offline)
        self.offline_mode = ModeOfflineWidget(self, self.switch_to_stream)
        self.stack.addWidget(self.stream_mode)
        self.stack.addWidget(self.offline_mode)
        self.setCentralWidget(self.stack)
        self.switch_to_stream()
        
        # Patada de inicio de tarjeta de audio y clk
        self.pcm = PCMManager()
        self.ok, self.msg = self.pcm.initialize()
        m = re.search(r"(hw:\d+,\d+)", self.msg)
        if m:
            self.device = m.group(1)
        else:
            print("No se encontró dispositivo hw")
            self.device = None
        
        if not self.device:
            print("No se pudo cargar la tarjeta ADC")
    
    def switch_to_offline(self):
        self.stack.setCurrentWidget(self.offline_mode)
    
    def switch_to_stream(self):
        self.stack.setCurrentWidget(self.stream_mode)
    
    def _build_menu(self):
        menubar = self.menuBar()
        tools = menubar.addMenu("Herramientas")
        
        act_env = QAction("Adquirir Entorno", self)
        act_env.setShortcut("Alt+e")
        act_env.triggered.connect(self.open_audio_env)
        tools.addAction(act_env)
        
        act_calib = QAction("Calibrador", self)
        act_calib.setShortcut("Alt+c")
        act_calib.triggered.connect(self.open_calibrator)
        tools.addAction(act_calib)
        
        act_inv = QAction("H Inverse Generator", self)
        act_inv.setShortcut("Alt+e")
        act_inv.triggered.connect(self.open_inverseEQ)
        tools.addAction(act_inv)
    
    def open_audio_env(self):
        script = str(Path(__file__).with_name("base_capturer.py"))
        if not Path(script).exists():
            QMessageBox.warning(self, "No encontrado", "No se encontró base_capturer.py en la carpeta.")
            return
        try:
            subprocess.Popen([sys.executable, script])
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No se puede abrir base_capturer.py: {e}")
    
    def open_calibrator(self):
        script = str(Path(__file__).with_name("calibrate_multi.py"))
        if not Path(script).exists():
            QMessageBox.warning(self, "No encontrado", "No se encontró calibrate_multi.py en la carpeta.")
            return
        try:
            subprocess.Popen([sys.executable, script])
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No pude abrir calibrate_multi.py:\n{e}")
    
    def open_inverseEQ(self):
        script = str(Path(__file__).with_name("characterize_and_inverseEQ_mk5_1.py"))
        if not Path(script).exists():
            QMessageBox.warning(self, "No encontrado", "No se encontró characterize_and_inverseEQ_mk5_1.py")
            return
        try:
            subprocess.Popen([sys.executable, script])
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No puede abrir characterize_and_inverseEQ_mk5.py\n{e}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
