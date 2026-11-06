"""Copy real A->head-video attention onto 8x10 pooled raw-Omega values."""

from .yrc_fastwam_as_copy_base import FastWAMFutureASCopyBase


class FastWAMFutureASCopyGrid(FastWAMFutureASCopyBase):
    as_copy_mode = "grid"
