"""Same-position V/S connections inside native MoT softmax."""

from .yrc_fastwam_vs_position_base import FastWAMVSPositionBase


class FastWAMVSPositionMask(FastWAMVSPositionBase):
    POSITION_MODE = "mask"
