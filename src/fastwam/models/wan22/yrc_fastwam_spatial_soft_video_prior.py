"""Soft head-video prior on native A->S; no hard-copy or new loss."""

from .yrc_fastwam_spatial_readout_base import FastWAMSpatialReadoutBase


class FastWAMSpatialSoftVideoPrior(FastWAMSpatialReadoutBase):
    READOUT_MODE = "soft_video_prior"
