"""Run the three laboratory entrypoints with the current Python interpreter."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    for number in range(1, 4):
        folder = root / f'Lab{number}'
        print(f'\nLab{number}', flush=True)
        subprocess.run([sys.executable, str(folder / 'main.py')], cwd=folder, check=True)


if __name__ == '__main__':
    main()
