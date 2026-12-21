from unittest.mock import MagicMock

import numpy as np
import pytest

from isofit.core.instrument import Instrument, SNRNoiseModel, wl_tol


def test_wl_tol():
    assert wl_tol == 0.01


# Helpers


def _mock_inst(n_chan=5, n_state=0, **kwargs):
    """Minimal Instrument mock with attributes set directly."""
    inst = MagicMock(spec=Instrument)
    inst.n_chan = n_chan
    inst.n_state = n_state
    inst.statevec_names = []
    inst.wl_init = np.linspace(400, 2500, n_chan)
    inst.fwhm_init = np.full(n_chan, 10.0)
    inst.init = np.zeros(n_state)
    inst.state_idx = {}
    inst.config_state_names = []
    inst.unknowns = None
    inst.Sy_func = Instrument.Sy
    inst.DN_additive_uncertainty = Instrument.DN_additive_uncertainty

    for key, value in kwargs.items():
        setattr(inst, key, value)

    return inst


# xa / Sa


def test_xa_returns_copy_of_init():
    inst = _mock_inst(n_state=3)
    inst.init = np.array([1.0, 2.0, 3.0])
    result = Instrument.xa(inst)
    assert np.array_equal(result, inst.init)
    # Must be a copy, not the same object
    result[0] = 99.0
    assert inst.init[0] == 1.0


def test_Sa_returns_cached_matrix():
    inst = _mock_inst(n_state=2)
    inst.Sa_cached = np.eye(2) * 4.0
    result = Instrument.Sa(inst)
    assert np.array_equal(result, inst.Sa_cached)


def test_Sa_zero_state_returns_empty():
    inst = _mock_inst(n_state=0)
    result = Instrument.Sa(inst)
    assert result.shape == (0, 0)


# Sy — SNR noise model
def test_Sy_snr_diagonal():
    """Sy for SNR model is diagonal with (meas/snr)^2 on the diagonal."""
    n = 6
    inst = _mock_inst(n_chan=n)
    inst.model_type = "SNR"
    inst.dn_uncertainty_embedding = None
    inst.integrations = 1

    snr = 100.0
    inst.noise_model = SNRNoiseModel(snr)

    meas = np.linspace(1.0, 10.0, n)
    Sy = inst.Sy_func(inst, meas, MagicMock())

    expected_diag = np.power(meas / snr, 2)
    assert np.allclose(np.diag(Sy), expected_diag)
    assert Sy.shape == (n, n)


def test_Sy_snr_clamps_small_noise():
    """Very small meas values are clamped so noise stays positive."""
    n = 4
    inst = _mock_inst(n_chan=n)
    inst.model_type = "SNR"
    inst.dn_uncertainty_embedding = None
    inst.integrations = 1
    snr = 1e6
    inst.noise_model = SNRNoiseModel(snr)  # forces tiny nedl

    meas = np.full(n, 1e-10)
    Sy = inst.Sy_func(inst, meas, MagicMock())

    assert np.all(np.diag(Sy) > 0)


def test_Sy_with_DN_additive_uncertainty():
    n = 6
    inst = _mock_inst(n_chan=n)
    inst.model_type = "SNR"
    inst.dn_uncertainty_embedding = None
    inst.integrations = 1

    snr = 1e6  # Make Sy contribution minimal
    inst.noise_model = SNRNoiseModel(snr)

    meas = np.linspace(1.0, 10.0, n)
    inst.dn_uncertainty_rcc = np.ones_like(meas)
    inst.dn_uncertainty_inflation = [1.0]
    inst.dn_uncertainty_embedding = "Sy"
    inst.dn_uncertainty_interp = lambda dn: np.ones_like(dn) * 0.5

    Sy = inst.Sy_func(inst, meas, MagicMock())

    dn = meas / inst.dn_uncertainty_rcc
    noise_est = inst.dn_uncertainty_interp(dn)
    expected_diag = np.abs(meas * (noise_est - 1) * inst.dn_uncertainty_inflation)

    assert np.allclose(np.diag(Sy), expected_diag)


# sample — fast path


def test_sample_fastpath_same_wavelengths():
    """When calibration is fixed and wavelengths match within wl_tol, rdn_hi is returned as-is."""
    n = 8
    wl = np.linspace(400, 2500, n)
    inst = _mock_inst(n_chan=n)
    inst.wavelengths_fixed = True
    rdn_hi = np.random.default_rng(0).uniform(0, 1, n)

    Instrument.calibration(inst, np.array([]))

    result = Instrument.sample(inst, np.array([]), wl, rdn_hi)
    assert np.array_equal(result, rdn_hi)


def test_sample_fastpath_skipped_when_lengths_differ():
    """When wl_hi has a different length, the fast path is bypassed and calibration() is called."""
    n = 8
    inst = _mock_inst(n_chan=n)
    inst.wavelengths_fixed = True
    # wl_hi has length n+1 → different from wl_init (length n), triggers resampling
    wl_hi = np.linspace(400, 2500, n + 1)
    rdn_hi = np.ones(n + 1)

    # calibration() must be called; set it to return wl_init and fwhm_init
    inst.calibration = MagicMock(return_value=(inst.wl_init, inst.fwhm_init))

    Instrument.sample(inst, np.array([]), wl_hi, rdn_hi)
    inst.calibration.assert_called_once()


# calibration — WL_SHIFT and GROW_FWHM


def test_calibration_no_statevec_returns_init():
    """With no state vector elements, calibration returns wl_init and fwhm_init unchanged."""
    inst = _mock_inst(n_chan=6)
    wl, fwhm = Instrument.calibration(inst, np.array([]))
    assert np.allclose(wl, inst.wl_init)
    assert np.allclose(fwhm, inst.fwhm_init)


def test_calibration_wl_shift():
    """WL_SHIFT element translates all wavelengths by the given offset."""
    n = 6
    inst = _mock_inst(
        n_chan=n,
        n_state=1,
        statevec_names=["WL_SHIFT"],
        config_state_names=["WL_SHIFT"],
        state_idx={"WL_SHIFT": [0]},
        calibration_fixed=False,
    )
    shift = 5.0
    x = np.array([shift])

    wl, fwhm = Instrument.calibration(inst, x)
    assert np.allclose(wl, inst.wl_init + shift)
    assert np.allclose(fwhm, inst.fwhm_init)


def test_calibration_grow_fwhm():
    """GROW_FWHM element broadens all channels by the given delta."""
    n = 6
    inst = _mock_inst(
        n_chan=n,
        n_state=1,
        statevec_names=["GROW_FWHM"],
        config_state_names=["GROW_FWHM"],
        state_idx={"GROW_FWHM": [0]},
        calibration_fixed=False,
    )
    delta = 2.5
    x = np.array([delta])

    wl, fwhm = Instrument.calibration(inst, x)
    assert np.allclose(fwhm, inst.fwhm_init + delta)
    assert np.allclose(wl, inst.wl_init)


# eof_offset


def test_eof_offset_no_eof_returns_zeros():
    inst = _mock_inst(n_chan=5)
    result = Instrument.eof_offset(inst, np.array([]))
    assert np.allclose(result, 0.0)
    assert result.shape == (5,)


def test_eof_offset_single_eof_column():
    """Offset equals eof_column * x_instrument[eof_idx]."""
    n = 4
    inst = _mock_inst(n_chan=n, n_state=2)
    inst.eof = np.ones((n, 2))  # both columns are all-ones
    inst.state_idx["EOF"] = [1]  # retrieve second column
    x_instrument = np.array([0.0, 3.0])

    result = Instrument.eof_offset(inst, x_instrument)
    assert np.allclose(result, 3.0)


# DN_additive_uncertainty (static method)


def test_dn_additive_uncertainty_inflation():
    """Doubling inflation doubles the output."""
    meas = np.array([100.0, 200.0, 300.0])
    rcc = np.ones_like(meas)  # DN = meas
    interp = lambda dn: np.full_like(dn, 1.1)  # noise ratio always 1.1

    u1 = Instrument.DN_additive_uncertainty(meas, rcc, interp, inflation=1.0)
    u2 = Instrument.DN_additive_uncertainty(meas, rcc, interp, inflation=2.0)
    assert np.allclose(u2, 2 * u1)


def test_dn_additive_uncertainty_zero_for_unity_ratio():
    """When noise ratio is exactly 1.0, uncertainty is zero."""
    meas = np.array([50.0, 75.0])
    rcc = np.ones_like(meas)
    interp = lambda dn: np.ones_like(dn)  # ratio == 1 → noise-free

    result = Instrument.DN_additive_uncertainty(meas, rcc, interp, inflation=1.0)
    assert np.allclose(result, 0.0)


# channelized radiometric uncertainty


def _write(tmp_path, name, array):
    path = tmp_path / name
    np.savetxt(path, array)
    return str(path)


def _mock_inst_for_unc(n_chan):
    return _mock_inst(
        n_chan=n_chan,
        channelized_radiometric_uncertainty=None,
        channelized_radiometric_covariance=None,
    )


def test_load_channelized_uncertainty_single_column(tmp_path):
    """A single column of values is read as a per-channel sigma vector."""
    n = 5
    sigma = np.linspace(0.01, 0.05, n)
    inst = _mock_inst_for_unc(n)

    Instrument.load_channelized_radiometric_uncertainty(
        inst, _write(tmp_path, "unc.txt", sigma)
    )

    assert np.allclose(inst.channelized_radiometric_uncertainty, sigma)
    assert inst.channelized_radiometric_covariance is None


def test_load_channelized_uncertainty_wavelength_column(tmp_path):
    """A two-column 'wavelength, sigma' table uses the second column."""
    n = 5
    inst = _mock_inst_for_unc(n)
    sigma = np.linspace(0.01, 0.05, n)
    table = np.column_stack([inst.wl_init, sigma])

    Instrument.load_channelized_radiometric_uncertainty(
        inst, _write(tmp_path, "unc.txt", table)
    )

    assert np.allclose(inst.channelized_radiometric_uncertainty, sigma)
    assert inst.channelized_radiometric_covariance is None


def test_load_channelized_uncertainty_covariance(tmp_path):
    """A square n_chan x n_chan file is read as a covariance matrix."""
    n = 5
    inst = _mock_inst_for_unc(n)
    cov = np.full((n, n), 1e-4) + np.eye(n) * 1e-3

    Instrument.load_channelized_radiometric_uncertainty(
        inst, _write(tmp_path, "cov.txt", cov)
    )

    assert np.allclose(inst.channelized_radiometric_covariance, cov)
    assert inst.channelized_radiometric_uncertainty is None


def test_load_channelized_uncertainty_asymmetric_covariance(tmp_path):
    n = 4
    inst = _mock_inst_for_unc(n)
    cov = np.eye(n) * 1e-3
    cov[0, 1] = 1e-4

    with pytest.raises(ValueError, match="not symmetric"):
        Instrument.load_channelized_radiometric_uncertainty(
            inst, _write(tmp_path, "cov.txt", cov)
        )


def test_load_channelized_uncertainty_wrong_length(tmp_path):
    inst = _mock_inst_for_unc(5)

    with pytest.raises(ValueError, match="expected 5"):
        Instrument.load_channelized_radiometric_uncertainty(
            inst, _write(tmp_path, "unc.txt", np.ones(7) * 0.01)
        )


# Sb


def _mock_inst_for_Sb(n_chan, **kwargs):
    inst = _mock_inst(n_chan=n_chan, **kwargs)
    inst.bval = np.zeros(n_chan)
    inst.unknowns = MagicMock()
    inst.unknowns.uncorrelated_radiometric_uncertainty = None
    inst.dn_uncertainty_embedding = None
    inst.channelized_radiometric_uncertainty = None
    inst.channelized_radiometric_covariance = None

    return inst


def test_Sb_vector_uncertainty_is_diagonal():
    n = 5
    sigma = np.linspace(0.01, 0.05, n)
    inst = _mock_inst_for_Sb(n)
    inst.channelized_radiometric_uncertainty = sigma

    Sb = Instrument.Sb(inst, np.ones(n))

    assert np.allclose(Sb, np.diagflat(np.power(sigma, 2)))


def test_Sb_covariance_preserves_off_diagonals():
    """A covariance input adds to the full radiometric block of Sb."""
    n = 5
    cov = np.full((n, n), 1e-4) + np.eye(n) * 1e-3
    inst = _mock_inst_for_Sb(n)
    inst.channelized_radiometric_covariance = cov

    Sb = Instrument.Sb(inst, np.ones(n))

    assert np.allclose(Sb, cov, atol=1e-12)
    assert np.allclose(Sb[0, 1], 1e-4)


def test_Sb_covariance_adds_to_uncorrelated_term():
    """The uncorrelated term inflates only the diagonal of the covariance."""
    n = 4
    u = 0.01
    cov = np.full((n, n), 1e-4) + np.eye(n) * 1e-3
    inst = _mock_inst_for_Sb(n)
    inst.channelized_radiometric_covariance = cov
    inst.unknowns.uncorrelated_radiometric_uncertainty = u

    Sb = Instrument.Sb(inst, np.ones(n))

    assert np.allclose(Sb, cov + np.eye(n) * u**2)


# summarize


def test_summarize_empty_statevector():
    inst = _mock_inst()
    assert Instrument.summarize(inst, np.array([]), MagicMock()) == ""


def test_summarize_nonempty_statevector():
    inst = _mock_inst()
    result = Instrument.summarize(inst, np.array([1.5, 2.0]), MagicMock())
    assert result.startswith("Instrument:")
    assert "1.500" in result and "2.000" in result
