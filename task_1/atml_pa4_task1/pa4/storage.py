"""Storage accounting and bit-packing. Pure numpy (no torch) so it can be unit-tested anywhere.

Conventions (fixed for Q1/Q2/Q3)
--------------------------------
* b-bit weight codes are packed into ONE contiguous little-endian bit stream per matrix (row-major), the stream is
  padded to a whole byte at the end of the matrix. No per-row padding, no 32-bit word padding (a GPTQ-style
  10x3-bit-per-int32 layout would cost 6.7% more; we report the tight bit-stream layout and say so).
* One FP16 scale per (output row, group of 128 input columns)           -> 2 bytes
* One b-bit integer zero-point per (output row, group), contiguous stream -> ceil(rows*groups*b / 8) bytes
* If d_in is not a multiple of the group size, the last group is *shorter*; padded columns are an in-memory
  convenience only and are not stored (min/max of that group ignore them because we pad by replicating a real value).
* Unstructured sparse FP16 format (specified model): one mask bit per eligible weight + 16 bits per non-zero,
  byte-aligned per matrix.
* Everything non-eligible (embeddings, norms, biases, lm_head) is FP16; tied tensors are counted once.
"""
from __future__ import annotations

import math

import numpy as np

GROUP = 128


def n_groups(d_in, g=GROUP):
    return math.ceil(d_in / g)


def packed_bytes_matrix(d_out, d_in, b, g=GROUP):
    ng = n_groups(d_in, g)
    codes = math.ceil(d_out * d_in * b / 8)
    zeros = math.ceil(d_out * ng * b / 8)
    scales = 2 * d_out * ng
    return codes + zeros + scales


def packed_bytes_breakdown(d_out, d_in, b, g=GROUP):
    ng = n_groups(d_in, g)
    return {"codes": math.ceil(d_out * d_in * b / 8), "zeros": math.ceil(d_out * ng * b / 8),
            "scales": 2 * d_out * ng}


def dense_fp16_bytes_matrix(d_out, d_in):
    return 2 * d_out * d_in


def sparse_bytes_matrix(n_weights, nnz):
    """mask bit per weight (byte aligned) + FP16 per non-zero."""
    return math.ceil(n_weights / 8) + 2 * int(nnz)


def nominal_bits_per_weight(d_out, d_in, b, g=GROUP):
    return 8.0 * packed_bytes_matrix(d_out, d_in, b, g) / (d_out * d_in)


# ---- bit packing ------------------------------------------------------------------------------
def pack_bits(values: np.ndarray, b: int) -> np.ndarray:
    """values: uint array with entries in [0, 2^b). Returns uint8 array of length ceil(n*b/8)."""
    v = np.asarray(values, dtype=np.uint16).reshape(-1)
    assert v.size == 0 or int(v.max()) < (1 << b), "value out of range"
    bits = ((v[:, None] >> np.arange(b, dtype=np.uint16)[None, :]) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bits, bitorder="little")


def unpack_bits(packed: np.ndarray, b: int, n: int) -> np.ndarray:
    bits = np.unpackbits(packed, bitorder="little")[: n * b].reshape(n, b).astype(np.uint16)
    return (bits << np.arange(b, dtype=np.uint16)[None, :]).sum(1).astype(np.uint8)


def pack_matrix(codes: np.ndarray, scales_fp16: np.ndarray, zeros: np.ndarray, b: int):
    """codes [d_out, d_in] (valid columns only), scales [d_out, ng] float16, zeros [d_out, ng] ints."""
    return {"codes": pack_bits(codes, b), "scales": np.asarray(scales_fp16, dtype=np.float16),
            "zeros": pack_bits(zeros, b)}


def packed_nbytes(p):
    return int(p["codes"].nbytes + p["scales"].nbytes + p["zeros"].nbytes)


def unpack_matrix(p, b, d_out, d_in, g=GROUP):
    ng = n_groups(d_in, g)
    codes = unpack_bits(p["codes"], b, d_out * d_in).reshape(d_out, d_in)
    zeros = unpack_bits(p["zeros"], b, d_out * ng).reshape(d_out, ng)
    return codes, p["scales"].reshape(d_out, ng), zeros


def dequant_numpy(codes, scales, zeros, g=GROUP):
    d_out, d_in = codes.shape
    cols = np.arange(d_in) // g
    s = scales.astype(np.float32)[:, cols]
    z = zeros.astype(np.float32)[:, cols]
    return (codes.astype(np.float32) - z) * s


# ---- whole-model accounting -------------------------------------------------------------------
def model_bytes(noneligible_params: int, matrix_bytes):
    """Total serialized bytes: FP16 for all non-eligible params (tied counted once) + eligible matrix bytes."""
    return 2 * int(noneligible_params) + int(sum(matrix_bytes))
