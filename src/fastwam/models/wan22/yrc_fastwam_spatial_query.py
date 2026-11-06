"""Spatial-only action query adapter; video attention is not a teacher."""

from .yrc_fastwam_spatial_readout_base import FastWAMSpatialReadoutBase


class FastWAMSpatialQuery(FastWAMSpatialReadoutBase):
    READOUT_MODE = "spatial_query"
