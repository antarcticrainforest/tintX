"""tint.phase_correlation
======================

Functions for performing phase correlation. Used to predict cell movement
between scans.

"""

from __future__ import annotations

from typing import Literal, overload

import numpy as np
from scipy import ndimage

from .types import (
    ConfigType,
    FieldArray,
    FloatArray,
    IntArray,
    LabelArray,
    ObjExtentType,
)

Image = FieldArray | LabelArray


def get_ambient_flow(
    obj_extent: ObjExtentType,
    img1: LabelArray,
    img2: LabelArray,
    params: ConfigType,
    grid_size: IntArray | tuple[int, int, int],
) -> FloatArray | None:
    """Takes in object extent and two images and returns ambient flow. Margin
    is the additional region around the object used to compute the flow
    vectors.
    """
    margin_r = params["FLOW_MARGIN"] / grid_size[1]
    margin_c = params["FLOW_MARGIN"] / grid_size[2]
    row_lb = obj_extent["obj_center"][0] - obj_extent["obj_radius"] - margin_r
    row_ub = obj_extent["obj_center"][0] + obj_extent["obj_radius"] + margin_r
    col_lb = obj_extent["obj_center"][1] - obj_extent["obj_radius"] - margin_c
    col_ub = obj_extent["obj_center"][1] + obj_extent["obj_radius"] + margin_c
    dims = img1.shape

    row_lo = int(np.max([int(row_lb), 0]))
    row_hi = int(np.min([int(row_ub), dims[0]]))
    col_lo = int(np.max([int(col_lb), 0]))
    col_hi = int(np.min([int(col_ub), dims[1]]))

    flow_region1 = np.copy(img1[row_lo : row_hi + 1, col_lo : col_hi + 1])
    flow_region2 = np.copy(img2[row_lo : row_hi + 1, col_lo : col_hi + 1])

    flow_region1[flow_region1 != 0] = 1
    flow_region2[flow_region2 != 0] = 1
    return fft_flowvectors(flow_region1, flow_region2)


def fft_flowvectors(
    im1: Image, im2: Image, global_shift: bool = False
) -> FloatArray | None:
    """Estimates flow vectors in two images using cross covariance."""
    if not global_shift and (np.max(im1) == 0 or np.max(im2) == 0):
        return None

    crosscov = fft_crosscov(im1, im2)
    sigma = (1 / 8) * min(crosscov.shape)
    cov_smooth = ndimage.gaussian_filter(crosscov, sigma)
    dims = np.array(im1.shape)
    peak = np.argwhere(cov_smooth == np.max(cov_smooth))[0]
    pshift: FloatArray = (peak + 1) - np.round(dims / 2, 0)
    return pshift


def fft_crosscov(im1: Image, im2: Image) -> FloatArray:
    """Computes cross correlation matrix using FFT method."""
    fft1_conj = np.conj(np.fft.fft2(im1))
    fft2 = np.fft.fft2(im2)
    normalize = abs(fft2 * fft1_conj)
    normalize[normalize == 0] = 1  # prevent divide by zero error
    cross_power_spectrum = (fft2 * fft1_conj) / normalize
    crosscov = np.fft.ifft2(cross_power_spectrum)
    crosscov = np.real(crosscov)
    return fft_shift(crosscov)


def fft_shift(fft_mat: FloatArray) -> FloatArray:
    """Rearranges the cross correlation matrix so that 'zero' frequency or DC
    component is in the middle of the matrix. Taken from stackoverflow Que.
    30630632.
    """
    rd2 = int(fft_mat.shape[0] / 2)
    cd2 = int(fft_mat.shape[1] / 2)
    quad1 = fft_mat[:rd2, :cd2]
    quad2 = fft_mat[:rd2, cd2:]
    quad3 = fft_mat[rd2:, cd2:]
    quad4 = fft_mat[rd2:, :cd2]
    centered_t = np.concatenate((quad4, quad1), axis=0)
    centered_b = np.concatenate((quad3, quad2), axis=0)
    centered = np.concatenate((centered_b, centered_t), axis=1)
    return centered


@overload
def get_global_shift(
    im1: Literal[None], im2: Literal[None]
) -> None: ...  # pragma: no cover


@overload
def get_global_shift(
    im1: FieldArray, im2: Literal[None]
) -> None: ...  # pragma: no cover


@overload
def get_global_shift(
    im1: Literal[None], im2: FieldArray
) -> None: ...  # pragma: no cover


@overload
def get_global_shift(
    im1: FieldArray, im2: FieldArray
) -> FloatArray: ...  # pragma: no cover


def get_global_shift(
    im1: FieldArray | None, im2: FieldArray | None
) -> FloatArray | None:
    """Returns standardazied global shift vector. im1 and im2 are full frames
    of raw DBZ values.
    """
    if im2 is None or im1 is None:
        return None
    shift = fft_flowvectors(im1, im2, global_shift=True)
    return shift
