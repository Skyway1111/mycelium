"""Rational bit-rate bounds shared by the cut selector and the certificates."""
from fractions import Fraction as Q
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w18_automaton_join'))
from rates import logq, outward

LN2_LOW=2*sum(Q(1,3)**(2*j+1)/(2*j+1) for j in range(24))
LN2_HIGH=LN2_LOW+2*Q(1,3)**49*Q(9,8)/49


def bits(nats):
    return sorted((nats/LN2_LOW,nats/LN2_HIGH))
