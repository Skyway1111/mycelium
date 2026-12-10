"""Load the existing campaign's arithmetic and independent vector oracle read-only."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "xsetseed_astra_w21_anchor_general"))
from prior import Elim, band, gray, inverse_mixer, lin, matrix, mix, oracle, pos, saddle_dimension, shifts
from anchors import decompose, frequencies
from audit import domain, forward, table, U64, vinv, vmul
