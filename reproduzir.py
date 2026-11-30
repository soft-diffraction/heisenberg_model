"""Refaz toda a análise do zero, na ordem certa: python reproduzir.py"""
import subprocess
import sys
from pathlib import Path

SCRIPTS = ["processa_pdg", "ajuste_universal", "ajuste_completo", "ajuste_base_pdg2016", "bandas_incerteza",
           "gera_base_dados", "tabela_parametros_universais"]
pasta = Path(__file__).resolve().parent / "scripts"
for s in SCRIPTS:
    print(f"\n===== {s}.py =====", flush=True)
    subprocess.run([sys.executable, str(pasta / f"{s}.py")], check=True, cwd=pasta)
