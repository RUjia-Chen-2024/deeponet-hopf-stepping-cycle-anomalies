"""Train a monostable split model from raw package inputs using fit-scale supervision."""
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'training/train.py'),
                    '--dynamics','monostable',*sys.argv[1:]],check=True)
