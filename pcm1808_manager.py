import sys
import time
import re
import shlex
import subprocess
from pathlib import Path

from PyQt5 import QtWidgets
import getpass

class PCMManager:
        
    """
    Maneja la inicialización del sistema PCM1808:
      - Reloj Si5351 (start_clock.py)
      - Módulo de kernel my_loader.ko (simple-card)
      - Detección de tarjeta ALSA (snd_rpi_simple_card)

    Flujo típico:
        pcm = PCMManager(parent=mi_ventana)
        ok, msg = pcm.initialize()
        if ok:
            pcm.start_stream(callback=mi_callback)
            ...
            pcm.stop_stream()
        pcm.close()   # al salir del programa
    """
    def __init__(self, parent=None, clock_script=None, ko_path=None, fs=44100, channels=2):
            
        self.parent = parent
        self.fs = fs
        self.channels = channels
        
        # Rutas de archivos de inicialización
        if clock_script is None:
                self.clock_script = Path(__file__).with_name("start_clock.py")
        else:
                self.clock_script = Path(clock_script)
                
        if ko_path is None:
                self.ko_path = Path.cwd() / "my_loader.ko"
        else:
                self.ko_path = Path(ko_path)
                
        # Estado inicial interno
        self.clock_proc = None
        self.device = None
        self.initialized = False
        
        
    def _run(self, cmd, timeout=20):
        """Ejecuta comandos de consola y devuelve: (rc, out, err)."""
        try:
            proc = subprocess.run(
                cmd if isinstance(cmd, list) else shlex.split(cmd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
                text=True,
            )
            return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
        except subprocess.TimeoutExpired:
            return 124, "", "timeout"
            

    def _try_root_cmd(self, cmd_list):
        """
        Intenta pkexec, si no funciona usa sudo -S pidiendo password con QInputDialog.
        """
        # 1) pkexec
        rc, out, err = self._run(["pkexec", *cmd_list])
        if rc == 0:
            return True, (out or err)
            
        # ¿Tenemos una aplicación Qt corriendo?
        app = QtWidgets.QApplication.instance()

        if app is not None or self.parent is not None:
            # ----- MODO GUI: usar QInputDialog -----
            pw, ok = QtWidgets.QInputDialog.getText(
                self.parent,
                "Privilegios requeridos",
                "Introduce tu contraseña para ejecutar:\n{}".format(
                    " ".join(cmd_list)
                ),
                QtWidgets.QLineEdit.Password,
            )
            if not ok:
                return False, "cancelled"
        else:
            # ----- MODO CONSOLA: usar getpass -----
            try:
                pw = getpass.getpass("Introduce tu contraseña de sudo: ")
                # pw = "raspberry" # getpass.getpass(
                #    f"Introduce tu contraseña para ejecutar: {' '.join(cmd_list)}\n"
                #)
            except Exception as e:
                return False, f"Error leyendo contraseña: {e}"
            
            if not pw:
                return False, "cancelled"

        # Ejecutar sudo -S con la contraseña obtenida (de GUI o consola)
        try:
            proc = subprocess.Popen(
                ["sudo", "-S", *cmd_list],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            out, err = proc.communicate(pw + "\n")
            return proc.returncode == 0, (out or err)
        except Exception as e:
            return False, str(e)
            

    def _find_pcm1808_card(self):
        """
        Analiza `arecord -l` y regresa ALSA hw string para snd_rpi_simple_card.
        Ejemplo: 'hw:3,0' o None si no la encuentra.
        """
        rc, out, err = self._run(["arecord", "-l"])
        if rc != 0:
            return None

        m = re.search(r"card\s+(\d+):\s+sndrpisimplecar", out)
        if m:
            card = m.group(1)
            return f"hw:{card},0"
        return None
        
        
    def _start_clock(self):
        """
        Lanza start_clock.py en un proceso aparte.
        Devuelve el objeto Popen.
        """
        proc = subprocess.Popen([sys.executable, str(self.clock_script)])
        return proc
        
        
    def _stop_clock(self):
        """
        Intenta terminar de forma limpia el proceso del reloj.
        """
        if self.clock_proc is None:
            return

        if self.clock_proc.poll() is None:
            try:
                self.clock_proc.terminate()
                self.clock_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.clock_proc.kill()
                
                
    def initialize(self, wait_seconds=1.0):
        """
        Secuencia completa de inicialización del sistema PCM1808.

        Pasos:
          1) Verifica start_clock.py
          2) Arranca el reloj Si5351
          3) Espera wait_seconds
          4) Verifica my_loader.ko
          5) insmod my_loader.ko (pkexec o sudo)
          6) Detecta tarjeta ALSA snd_rpi_simple_card

        Devuelve:
          (ok: bool, message: str)
        """
        # 1) Comprobar script de reloj
        if not self.clock_script.exists():
            self.initialized = False
            return False, f"No encuentro el script de reloj: {self.clock_script}"

        # 2) Arrancar reloj
        try:
            self.clock_proc = self._start_clock()
        except Exception as e:
            self.clock_proc = None
            self.initialized = False
            return False, f"No pude iniciar el reloj Si5351: {e}"

        # 3) Esperar a que SCKI se estabilice
        time.sleep(wait_seconds)

        # 4) Comprobar módulo .ko
        if not self.ko_path.exists():
            self._stop_clock()
            self.initialized = False
            return False, f"No encuentro el módulo de kernel: {self.ko_path}"

        # 5) insmod con privilegios
        ok, msg = self._try_root_cmd(["/sbin/insmod", str(self.ko_path)])
        if not ok and "File exists" not in msg:
            self._stop_clock()
            self.initialized = False
            return False, f"insmod falló: {msg}"

        # 6) Detectar tarjeta ALSA
        hw = self._find_pcm1808_card()
        if not hw:
            self._stop_clock()
            self.initialized = False
            return False, "No se detectó la tarjeta después de insmod. Revisa conexiones y dmesg."

        self.device = hw
        self.initialized = True
        return True, f"Sistema PCM1808 listo. Dispositivo ALSA: {self.device}"
        
        
    def close(self):
        """
        Limpia recursos:
          - Apaga el reloj Si5351
        """
        self._stop_clock()
        self.initialized = False
        self.device = None
