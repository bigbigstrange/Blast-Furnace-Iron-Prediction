#!/usr/bin/env python
"""一键推理入口。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import main

if __name__ == "__main__":
    main()
