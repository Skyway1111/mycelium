"""Bit packing and binary echelon insertion for the exact certificates."""
TAP = 0xd1b54a32d192ed03

def packed(words, width):
    return sum(v << (width*j) for j,v in enumerate(words))

def insert(basis, value):
    while value:
        i=value.bit_length()-1
        if i not in basis:
            basis[i]=value
            return
        value ^= basis[i]
