"""Arithmetic and verification primitives from the campaign."""
from pathlib import Path
import sys

WAVES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WAVES / "xsetseed_astra_w20_dense_coupled"))
from common import Elim, band, gray, inverse_mixer, invshift, lin, matrix, mix, oracle, pos, saddle_dimension, shifts
from rotation import lll
