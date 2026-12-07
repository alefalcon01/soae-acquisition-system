'''
Programa para captura de audio 1 canal para análisis de base del entorno acústico							
'''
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
    QPushButton, QLabel, QLineEdit, QFileDialog, QMessageBox, QCheckBox,
    QGroupBox, QComboBox, QAction, QStackedWidget
)

from pathlib import Path

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt

from pcm1808_manager import PCMManager

class MainWindow(QWidget):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("Base Capure")
		self.resize(400, 200)
		
		# Parámetros
		self.cwd = Path.cwd()
		self.worker = None
		self.msg = "hw:3,0"
		self.device = re.search(r"(hw:\d+,\d+)", self.msg).group(1)
		self.fs = 44100
		self.channels = 2

		# Widget
		layout = QVBoxLayout()
		layout.addWidget(QLabel("Adquisición de entórno acústico"))

		# Nombre de prueba
		name_row = QHBoxLayout()
		name_row.addWidget(QLabel("Nombre de la captura"))
		self.name_edit = QLineEdit()
		self.name_edit.setPlaceholderText("Ejm: Entorno")
		name_row.addWidget(self.name_edit, 1)
		layout.addLayout(name_row)

		# Tiempo de adquisición
		time_row = QHBoxLayout()
		time_row.addWidget(QLabel("Tiempo de adquisición:"))
		self.cmb_time = QComboBox()
		self.cmb_time.addItems(["5 s", "10 s", "20 s", "40 s", "60 s"])
		self.cmb_time.setCurrentText("5 s")
		time_row.addWidget(self.cmb_time)
		layout.addLayout(time_row)
		
		# Controles
		control_row = QHBoxLayout()
		self.status_label = QLabel("Estado: Listo")
		control_row.addWidget(self.status_label)
		
		self.btn_start = QPushButton("Iniciar adquisición")
		self.btn_start.clicked.connect(self.toggle)
		control_row.addWidget(self.btn_start)
		layout.addLayout(control_row)
		
		self.setLayout(layout)
		
		
	def _get_time_interval(self):
		self.txt = self.cmb_time.currentText().replace(" s", "").strip()
		try:
			return float(self.txt)
		except Exception:
			return 1.0
			
	def toggle(self):
		if self.worker == None:
			self.start()
		else:
			self.stop()
			
	def start(self):
		self.worker = 1
		self.btn_start.setEnabled(False)
		tiempo = self._get_time_interval()
		self.status_label.setText(f"Grabando {tiempo}s ...")
		QApplication.processEvents()
		my_record = sd.rec(int(self.fs*tiempo), samplerate=self.fs, channels=self.channels, device=self.device)
		sd.wait()
		
		# Lineas para guardar
		name = self.name_edit.text().strip() or "entorno"
		filename = f"{name}.wav"
		record_path = str(self.cwd / filename)
		L = my_record[:,0]
		sf.write(record_path, L, self.fs)
		self.stop()

		
	def stop(self):
		self.btn_start.setEnabled(True)
		self.worker = None
		self.status_label.setText("Grabación finalizada")

		



if __name__ == "__main__":
	app = QApplication(sys.argv)
	# Patada de inicio de tarjeta de audio y clk
	# pcm = PCMManager()
	# ok, msg = pcm.initialize()
	# device = re.search(r"(hw:\d+,\d+)", msg).group(1)
	# if not device:
	#	print("No se pudo cargar la tarjeta ADC")
	w = MainWindow()
	w.show()
	sys.exit(app.exec_())
