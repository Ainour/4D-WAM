"""Copy real A->head-video attention onto Perceiver spatial values."""

from .yrc_fastwam_as_copy_base import FastWAMFutureASCopyBase


class FastWAMFutureASCopyPerceiver(FastWAMFutureASCopyBase):
    as_copy_mode = "perceiver"
