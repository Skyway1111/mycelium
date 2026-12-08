"""Read the campaign's integer elimination, carry hull and independent numerical oracle."""
from pathlib import Path
import sys

WAVES = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WAVES / "xsetseed_astra_w22_saddle_bridge"))
from shared import Elim, band, gray, inverse_mixer, lin, matrix, mix, pos, saddle_dimension, shifts
from prior import invshift
from common import translation
