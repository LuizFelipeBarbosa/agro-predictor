import numpy as np

from agro_predictor.timelapse.styles import NATURAL_EVI_LUT, NODATA_COLOR, NaturalEviStyle


def test_natural_lut_has_expected_shape_and_dtype():
    assert NATURAL_EVI_LUT.shape == (256, 3)
    assert NATURAL_EVI_LUT.dtype == np.uint8


def test_natural_style_clamps_values_to_lut_endpoints():
    evi = np.array([[-5000, 0, 9000, 12000]], dtype=np.int16)
    rgb = NaturalEviStyle().rgb(evi, np.ones(evi.shape, dtype=bool))

    assert np.array_equal(rgb[0, 0], NATURAL_EVI_LUT[0])
    assert np.array_equal(rgb[0, 1], NATURAL_EVI_LUT[0])
    assert np.array_equal(rgb[0, 2], NATURAL_EVI_LUT[-1])
    assert np.array_equal(rgb[0, 3], NATURAL_EVI_LUT[-1])


def test_invalid_pixels_use_nodata_color_regardless_of_evi():
    evi = np.array([[-3000, 4500, 12000]], dtype=np.int16)
    valid = np.array([[False, True, False]])
    rgb = NaturalEviStyle().rgb(evi, valid)

    assert tuple(rgb[0, 0]) == NODATA_COLOR
    assert tuple(rgb[0, 2]) == NODATA_COLOR
    assert tuple(rgb[0, 1]) != NODATA_COLOR
