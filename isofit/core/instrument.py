#! /usr/bin/env python3
#
#  Copyright 2018 California Institute of Technology
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
# ISOFIT: Imaging Spectrometer Optimal FITting
# Author: David R Thompson, david.r.thompson@jpl.nasa.gov
#
from __future__ import annotations

import logging
from collections import namedtuple
from functools import partial
from itertools import count

import numpy as np
from scipy.interpolate import interp1d, splev, splrep
from scipy.io import loadmat
from scipy.linalg import block_diag
from scipy.signal import convolve

from isofit.core import units
from isofit.core.common import (
    PriorUpdate,
    emissive_radiance,
    eps,
    load_wavelen,
    resample_spectrum,
    spectral_response_function,
    svd_inv_sqrt,
)

### Variables ###

# Max. wavelength difference (nm) that does not trigger expensive resampling
wl_tol = 0.01


DefaultState = namedtuple(
    "DefaultState",
    [
        "bounds",
        "scale",
        "prior_mean",
        "prior_sigma",
        "init",
    ],
)


DefaultEOFPrior = DefaultState(
    bounds=[-10.0, 10.0],
    scale=1.0,
    prior_mean=0,
    prior_sigma=100.0,
    init=0,
)


DefaultRCCPrior = DefaultState(
    bounds=[0.01, 10.0],
    scale=1.0,
    prior_mean=1.0,
    prior_sigma=10.0,
    init=1.0,
)


DefaultWLSPLPrior = DefaultState(
    bounds=[-7.0, 7.0],
    scale=1.0,
    prior_mean=0,
    prior_sigma=10,
    init=0,
)


DefaultWLSHIFTPrior = DefaultState(
    bounds=[-7.0, 7.0],
    scale=1.0,
    prior_mean=0,
    prior_sigma=10,
    init=0.0,
)


DefaultGROWFWHMPrior = DefaultState(
    bounds=[-7.0, 7.0],
    scale=1.0,
    prior_mean=0,
    prior_sigma=10,
    init=0.0,
)


class SNRNoiseModel:

    def __init__(self, snr):
        self.snr = snr

    def Sy(self, meas, geom):
        nedl = (1.0 / self.snr) * meas
        minimum_noise = np.sqrt(1e-7)
        bad = nedl < minimum_noise
        if np.any(bad):
            logging.debug(
                "SNR noise model found noise <= 0 - adjusting to slightly positive"
                " to avoid /0."
            )
        nedl[bad] = minimum_noise

        return np.diagflat(np.power(nedl, 2))


class ParametricNoiseModel:

    def __init__(self, parametric_noise_file, wl, integrations):
        self.noise_file = parametric_noise_file
        self.integrations = integrations

        coeffs = np.loadtxt(self.noise_file, delimiter=" ", comments="#")
        p_a, p_b, p_c = [
            interp1d(coeffs[:, 0], coeffs[:, col], fill_value="extrapolate")
            for col in (1, 2, 3)
        ]
        self.noise = np.array([[p_a(w), p_b(w), p_c(w)] for w in wl])

    def Sy(self, meas, geom):
        noise_plus_meas = self.noise[:, 1] + meas
        if np.any(noise_plus_meas <= 0):
            noise_plus_meas[noise_plus_meas <= 0] = 1e-5
            logging.debug(
                "Parametric noise model found noise <= 0 - adjusting to slightly"
                " positive to avoid /0."
            )
        nedl = np.abs(self.noise[:, 0] * np.sqrt(noise_plus_meas) + self.noise[:, 2])
        nedl = nedl / np.sqrt(self.integrations)

        return np.diagflat(np.power(nedl, 2))


class PushbroomNoiseModel:

    def __init__(self, pushbroom_noise_file, n_chan, integrations):

        self.integrations = integrations
        self.model_type = "pushbroom"
        self.noise_file = pushbroom_noise_file
        D = loadmat(self.noise_file)
        self.ncols = D["columns"][0, 0]
        assert n_chan == np.sqrt(D["bands"][0, 0])

        cshape = (self.ncols, n_chan, n_chan)
        self.covs = D["covariances"].reshape(cshape)

    def Sy(self, meas, geom):
        C = np.squeeze(self.covs.mean(axis=0))
        return C / np.sqrt(self.integrations)


class NEDTNoiseModel:

    def __init__(self, nedt_noise_file, wl, integrations):

        self.integrations = integrations
        self.model_type = "NEDT"
        self.noise_file = nedt_noise_file
        self.noise_data = np.loadtxt(self.noise_file, delimiter=",", skiprows=8)
        noise_data_w_nm = units.micron_to_nm(self.noise_data[:, 0])
        noise_data_NEDT = self.noise_data[:, 1]
        nedt = interp1d(noise_data_w_nm, noise_data_NEDT)(wl)

        T, emis = 300.0, 0.95  # From Glynn Hulley, 2/18/2020
        _, drdn_dT = emissive_radiance(emis, T, wl)
        self.noise_NESR = nedt * drdn_dT

    def Sy(self, meas, geom):
        return np.diagflat(np.power(self.noise_NESR, 2))


class Instrument:

    fit_rcc = False

    def __init__(self, full_config: Config):
        """A model of the spectrometer instrument, including spectral
        response and noise covariance matrices. Noise is typically calculated
        from a parametric model, fit for the specific instrument.  It is a
        function of the radiance level."""

        config = full_config.forward_model.instrument
        self.config = config

        self.fast_resample = config.fast_resample
        # If needed, skip first index column and/or convert to nanometers
        self.wl_init, self.fwhm_init = load_wavelen(config.wavelength_file)
        self.n_chan = len(self.wl_init)

        # Set up Noise model used for Sy
        if config.SNR is not None:
            self.model_type = "SNR"
            self.noise_model = SNRNoiseModel(config.SNR)

        elif config.parametric_noise_file is not None:
            self.model_type = "parametric"
            self.noise_model = ParametricNoiseModel(
                config.parametric_noise_file, self.wl_init, config.integrations
            )

        elif config.pushbroom_noise_file is not None:
            self.noise_model = PushbroomNoiseModel(
                config.pushbroom_noise_file, len(self.wl_init), config.integrations
            )

        elif config.nedt_noise_file is not None:
            self.noise_model = NEDTNoiseModel(
                config.nedt_noise_file, self.wl_init, config.integrations
            )

        else:
            raise IndexError("Please define the instrument noise.")

        # Construct statevector
        counter = count()

        self.statevec_names = []
        self.bounds = []
        self.scale = []
        self.init = []
        self.prior_mean = []
        self.prior_sigma = []
        self.state_idx = {}
        cat_name = None

        elements, self.config_state_names = config.statevector.get_elements()
        for name, element_config in zip(self.config_state_names, elements):
            (_bounds, _scale, _init, _prior_mean, _prior_sigma) = (
                element_config.unpack()
            )
            if "WLSPL" in name:
                cat_name = name
                name = "WLSPL"

            elif "EOF" in name:
                cat_name = name
                name = "EOF"

            if not self.state_idx.get(name):
                self.state_idx[name] = []

            if name == "PER_WL_RCC":
                self.fit_rcc = True

            if name in ("PER_WL_RCC"):
                entries = [f"{name}_{wl:.3f}nm" for wl in self.wl_init]

            elif name == "WLSPL" or name == "EOF":
                entries = [cat_name]

            else:
                entries = [name]

            for entry_name in entries:
                idx = next(counter)
                self.statevec_names.append(entry_name)
                self.bounds.append(_bounds)
                self.scale.append(_scale)
                self.init.append(_init)
                self.prior_mean.append(_prior_mean)
                self.prior_sigma.append(_prior_sigma)
                self.state_idx[name].append(idx)

        self.prior_mean = np.array(self.prior_mean)
        self.prior_sigma = np.array(self.prior_sigma)

        self.n_state = len(self.statevec_names)
        self.integrations = config.integrations

        self.eof = np.array([])
        if config.eof_path is not None:
            self.eof = np.loadtxt(config.eof_path)

        # Build Sa
        sa = np.zeros((self.n_state, self.n_state))
        for name, idx in self.state_idx.items():
            # Use default values
            sa[np.ix_(idx, idx)] = np.diagflat(np.power(self.prior_sigma[idx], 2))

        # Overwrite priors based on files
        override_prior_files = {}
        if config.rcc_prior_file is not None:
            override_prior_files["PER_WL_RCC"] = config.rcc_prior_file
        if config.wlspl_prior_file is not None:
            override_prior_files["WLSPL"] = config.wlspl_prior_file

        for key, override_prior_file in override_prior_files.items():
            (_bounds, _scale, _init, _prior_mean, _prior_cov) = self.load_prior_file(
                override_prior_file
            )
            idx = self.state_idx[key]
            assert len(_prior_mean) == len(idx), (
                "Number of channels in prior file does not match matched "
                "instrument indices."
            )

            for i in range(len(idx)):
                self.bounds[i] = _bounds[i]
                self.scale[i] = _scale
                self.init[i] = _init[i]
                self.prior_mean[i] = _prior_mean[i]

            sa[np.ix_(idx, idx)] = _prior_cov

        (
            self.Sa_cached,
            self.Sa_normalized,
            self.Sa_inv_normalized,
            self.Sa_inv_sqrt_normalized,
        ) = self.norm_Sa(sa)

        self.dn_uncertainty_embedding = None
        if (
            config.unknowns is not None
            and config.unknowns.dn_uncertainty_file is not None
        ):
            self.initialize_DN_additive_uncertainty(config.unknowns.dn_uncertainty_file)

        # We track several unretrieved free variables, that are specified
        # in a fixed order (always start with relative radiometric
        # calibration)
        self.unknowns = config.unknowns
        self.bval = np.zeros(self.n_chan)
        self.bvec = ["Cal_Relative_%04i" % int(w) for w in self.wl_init]

        # Channelized radiometric uncertainty, expressed either as a per-channel
        # fractional 1-sigma vector or as a full fractional covariance matrix
        self.channelized_radiometric_uncertainty = None
        self.channelized_radiometric_covariance = None

        # self.unknowns should always exist via configs
        # but may not exist for manual configs
        if self.unknowns:
            # Now handle spectral calibration uncertainties
            if self.unknowns.wavelength_calibration_uncertainty is not None:
                self.bvec += ["Cal_Spectral"]
                self.cal_spectral_idx = len(self.bval)
                self.bval = np.hstack(
                    [self.bval, self.unknowns.wavelength_calibration_uncertainty]
                )

            if self.unknowns.stray_srf_uncertainty is not None:
                self.bvec += ["Cal_Stray_SRF"]
                self.cal_stray_idx = len(self.bval) + 1
                self.bval = np.hstack([self.bval, self.unknowns.stray_srf_uncertainty])
            if self.unknowns.channelized_radiometric_uncertainty_file is not None:
                self.load_channelized_radiometric_uncertainty(
                    self.unknowns.channelized_radiometric_uncertainty_file
                )

        # Determine whether the calibration is fixed.  If it is fixed,
        # and the wavelengths of atmospheric radiative transfer modeling and instrument
        # are the same, then we can bypass computationally expensive sampling
        # operations later.
        self.wavelengths_fixed = True
        if (
            config.statevector.GROW_FWHM is not None
            or config.statevector.WL_SHIFT is not None
            or config.statevector.WL_SPACE is not None
            or any(
                name.startswith(("WLSPL", "FWHMSPL")) for name in self.statevec_names
            )
        ):
            self.wavelengths_fixed = False

    def load_channelized_radiometric_uncertainty(self, path):
        """Read the channelized radiometric uncertainty file.

        Two file styles are supported, both in units of fractional change in
        radiometric calibration:

        - A per-channel 1-sigma vector, given either as a single column of
          values or as a two-column "wavelength, sigma" table.
        - A full n_chan x n_chan covariance matrix, written as whitespace-
          delimited text.  Units are the squared fractional change in
          radiometric calibration.  This form captures correlations between
          channels, which a vector of standard deviations cannot.

        The two are distinguished by shape: a square array with n_chan rows is
        read as a covariance matrix, anything else as a vector.
        """
        data = np.loadtxt(path, comments="#")

        if data.ndim > 1 and data.shape == (self.n_chan, self.n_chan):
            if not np.allclose(data, data.T):
                raise ValueError(
                    f"Channelized radiometric uncertainty covariance in {path} "
                    "is not symmetric"
                )
            self.channelized_radiometric_covariance = data
            logging.debug(
                "Read channelized radiometric uncertainty from %s as a "
                "%i x %i covariance matrix",
                path,
                self.n_chan,
                self.n_chan,
            )
            return

        if data.ndim > 1:
            # Multi-column "wavelength, sigma" table
            data = data[:, 1]

        if len(data) != self.n_chan:
            raise ValueError(
                f"Channelized radiometric uncertainty in {path} has {len(data)} "
                f"channels, expected {self.n_chan}"
            )

        self.channelized_radiometric_uncertainty = data

    @staticmethod
    def load_prior_file(path):
        D = loadmat(path)
        prior_cov = D["cov"]
        prior_mean = np.squeeze(D["mean"])
        bounds = np.squeeze(D["bounds"])
        scale = float(D.get("scale", 1))
        init = prior_mean

        return bounds, scale, init, prior_mean, prior_cov

    def heuristic_prior_update(self, x_surface, geom, pixel_heuristic_priors):
        """Not implemented"""
        return PriorUpdate()

    def xa(self):
        """Mean of prior distribution, calculated at state x."""

        return self.init.copy()

    @staticmethod
    def norm_Sa(sa):
        sa_norm = sa / np.mean(np.diag(sa))
        sa_inv_normalized, sa_inv_sqrt_normalized = svd_inv_sqrt(sa_norm)

        return sa, sa_norm, sa_inv_normalized, sa_inv_sqrt_normalized

    def Sa(self):
        """Covariance of prior distribution (diagonal)."""

        if self.n_state == 0:
            return np.zeros((0, 0), dtype=float)
        return self.Sa_cached

    def Sb(self, meas):
        """Uncertainty due to unmodeled variables."""
        bval = self.bval.copy()
        # First we take care of radiometric uncertainties, which add
        # in quadrature.  We sum their squared values.  Systematic
        # radiometric uncertainties account for differences in sampling
        # and atmospheric radiative transfer that manifest predictably as a function
        # of wavelength.
        if self.unknowns:
            if self.channelized_radiometric_uncertainty is not None:
                bval[: self.n_chan] = bval[: self.n_chan] + pow(
                    self.channelized_radiometric_uncertainty, 2
                )

            # Uncorrelated radiometric uncertainties are consistent and
            # independent in all channels.
            if self.unknowns.uncorrelated_radiometric_uncertainty:
                u = self.unknowns.uncorrelated_radiometric_uncertainty
                bval[: self.n_chan] = bval[: self.n_chan] + pow(
                    np.ones(self.n_chan) * u, 2
                )

            # Uncertainty due to imperfect knowledge of linearity correction
            if self.dn_uncertainty_embedding == "Sb":
                bval[: self.n_chan] += np.power(
                    self.DN_additive_uncertainty(
                        meas,
                        self.dn_uncertainty_rcc,
                        self.dn_uncertainty_interp,
                        self.dn_uncertainty_inflation,
                    ),
                    2,
                )

        # self.bval holds 1-sigma magnitudes, matching the convention used by
        # the surface and atmosphere Sb().  The block above reuses the first
        # n_chan entries of the local copy as a scratch accumulator of
        # variances, so take the root sum square to return them to sigmas
        # before the uniform squaring below.
        bval[: self.n_chan] = np.sqrt(bval[: self.n_chan])
        sb = np.diagflat(np.power(bval, 2))

        # A channelized uncertainty supplied as a covariance matrix carries
        # correlations between channels, so it adds to the full radiometric
        # block rather than only to its diagonal.
        if self.channelized_radiometric_covariance is not None:
            sb[: self.n_chan, : self.n_chan] += self.channelized_radiometric_covariance

        # Be careful to avoid variances of zero!
        idx = np.arange(self.n_chan)
        sb[idx, idx] = np.maximum(sb[idx, idx], eps)

        return sb

    def Sy(self, meas, geom):
        """Calculate measuremment error covariance.  Kelvin Man Yiu Leung and
            Jayanth Jagalur Mohan (MIT) developed the noise clipping strategy.

        Input: meas, the instrument measurement
        Returns: Sy, the measurement error covariance due to instrument noise
        """

        Sy = self.noise_model.Sy(meas, geom)

        if self.dn_uncertainty_embedding:
            # Uncertainty due to imperfect knowledge of linearity correction
            np.fill_diagonal(
                Sy,
                (
                    Sy.diagonal()
                    + self.DN_additive_uncertainty(
                        meas,
                        self.dn_uncertainty_rcc,
                        self.dn_uncertainty_interp,
                        self.dn_uncertainty_inflation,
                    )
                ),
            )

        return Sy

    def dmeas_deof(self, x_instrument):
        return self.eof

    def dmeas_drcc(self, rdn):
        return np.diag(rdn)

    def dmeas_dinstrument(self, x_instrument, wl_hi, rdn_hi):
        """Jacobian of measurement with respect to the instrument
        free parameter state vector. We use finite differences for now."""

        dmeas_dinstrument = np.zeros((self.n_chan, self.n_state), dtype=float)
        if self.n_state == 0:
            return dmeas_dinstrument

        meas = self.sample(x_instrument, wl_hi, rdn_hi)

        for name, idx in self.state_idx.items():
            # Handle analytcal partials first
            if name == "PER_WL_RCC":
                dmeas_dinstrument[:, idx] = self.dmeas_drcc(meas)
            elif name == "EOF":
                dmeas_dinstrument[:, idx] = self.dmeas_deof(x_instrument)
            # For others use numerical
            else:
                meas_perturb = []
                idx = np.asarray(idx)
                x_perturb = np.tile(x_instrument, (len(idx), 1))
                x_perturb[np.arange(len(idx)), idx] += eps

                meas_perturb = np.array(
                    [self.sample(x, wl_hi, rdn_hi) for x in x_perturb]
                )

                dmeas_dinstrument[:, idx] = ((meas_perturb - meas) / eps).T

        return dmeas_dinstrument

    def dmeas_dinstrumentb(self, x_instrument, wl_hi, rdn_hi):
        """Jacobian of radiance with respect to the instrument parameters
        that are unknown and not retrieved, i.e., the inevitable persisting
        uncertainties in instrument spectral and radiometric calibration.

        Input: meas, a vector of size n_chan
        Returns: Kb_instrument, a matrix of size [n_measurements x nb_instrument]
        """

        # Uncertainty due to radiometric calibration
        meas = self.sample(x_instrument, wl_hi, rdn_hi)
        dmeas_dinstrument = np.hstack(
            (
                np.diagflat(meas),
                np.zeros((self.n_chan, len(self.bvec) - len(self.wl_init))),
            )
        )

        # Uncertainty due to spectral calibration
        if self.unknowns:
            if self.unknowns.wavelength_calibration_uncertainty is not None:
                dmeas_dinstrument[:, self.cal_spectral_idx] = self.sample(
                    x_instrument, wl_hi, np.hstack((np.diff(rdn_hi), np.array([0])))
                )

            # Uncertainty due to spectral stray light
            if self.unknowns.stray_srf_uncertainty is not None:
                ssrf = spectral_response_function(np.arange(-10, 11), 0, 4)
                blur = convolve(meas, ssrf, mode="same")
                dmeas_dinstrument[:, self.cal_stray_idx] = blur - meas

        return dmeas_dinstrument

    def eof_offset(self, x_instrument):
        offset = np.zeros(len(self.wl_init))
        for i in self.state_idx.get("EOF", []):
            offset += self.eof[:, i] * x_instrument[i]
        return offset

    def rcc_factor(self, x_instrument):
        """Apply rcc scaling from statevector or
        TODO: rdn_factors file
        """
        rcc = np.ones_like(self.wl_init)
        if self.fit_rcc:
            rcc = x_instrument[self.state_idx["PER_WL_RCC"]]

        return rcc

    def sample(self, x_instrument, wl_hi, rdn_hi):
        """Apply instrument sampling to a radiance spectrum, returning predicted measurement."""

        if self.wavelengths_fixed and (len(self.wl_init) == len(wl_hi)):

            return rdn_hi

        wl, fwhm = self.calibration(x_instrument)

        # If rdn_hi is a vector of length 1, return itself
        if rdn_hi.ndim == 1 and len(rdn_hi) <= 1:
            return rdn_hi

        # If rdn_hi is a vector of length > 1, return it resampled to instrument
        elif rdn_hi.ndim == 1 and len(rdn_hi) > 1:
            return resample_spectrum(rdn_hi, wl_hi, wl, fwhm)

        # If rdn_hi is a multidim array, do the multidim resampling
        else:
            resamp = []
            # The "fast resample" option approximates a complete resampling
            # by a convolution with a uniform FWHM.
            if self.fast_resample:
                for i, r in enumerate(rdn_hi):
                    ssrf = spectral_response_function(np.arange(-10, 11), 0, fwhm[0])
                    blur = convolve(r, ssrf, mode="same")
                    # bounds_error=False/extrapolate so a wavelength calibration
                    # (WL_SHIFT / WL_SPACE) that nudges the instrument grid a
                    # fraction of a nm past the RT grid edge doesn't raise.
                    resamp.append(
                        interp1d(
                            wl_hi, blur, bounds_error=False, fill_value="extrapolate"
                        )(wl)
                    )
            else:
                for i, r in enumerate(rdn_hi):
                    r2 = resample_spectrum(r, wl_hi, wl, fwhm)
                    resamp.append(r2)
            return np.array(resamp)

    def simulate_measurement(self, meas, geom):
        """Simulate a measurement by the given sensor, for a true radiance
        sampled to instrument wavelengths. This basically just means
        drawing a sample from the noise distribution."""

        Sy = self.Sy(meas, geom)
        mu = np.zeros(meas.shape)
        rdn_sim = meas + np.random.multivariate_normal(mu, Sy)
        return rdn_sim

    def calibration(self, x_instrument):
        """Calculate the measured wavelengths."""

        wl, fwhm = self.wl_init, self.fwhm_init
        space_orig = wl - wl[0]
        offset = wl[0]
        if "GROW_FWHM" in self.config_state_names:
            ind = self.statevec_names.index("GROW_FWHM")
            fwhm = fwhm + x_instrument[ind]
        elif any([v.startswith("FWHMSPL") for v in self.statevec_names]):
            # cubic spline perturbation
            channels, vals = [], []
            for i, v in enumerate(self.statevec_names):
                if v.startswith("FWHMSPL"):
                    chan = float(v.split("_")[1])
                    channels.append(chan)
                    vals.append(x_instrument[i])
            sp = splrep(channels, vals, s=0)
            xnew = np.arange(len(wl))
            fwhm = fwhm + splev(xnew, sp)

        if "WL_SPACE" in self.config_state_names:
            ind = self.statevec_names.index("WL_SPACE")
            space = x_instrument[ind]
        else:
            space = 1.0

        if "WL_SHIFT" in self.config_state_names:
            ind = self.statevec_names.index("WL_SHIFT")
            shift = x_instrument[ind]

        elif any([v.startswith("WLSPL") for v in self.config_state_names]):
            # cubic spline perturbation
            channels, vals = [], []
            for i, v in enumerate(self.state_idx["WLSPL"]):
                chan = int(self.statevec_names[v].split("_")[1])
                channels.append(chan)
                vals.append(x_instrument[v])
            sp = splrep(channels, vals, s=0)
            xnew = np.arange(len(wl))
            shift = splev(xnew, sp)
        else:
            shift = 0.0

        wl = offset + shift + space_orig * space

        return wl, fwhm

    def initialize_DN_additive_uncertainty(self, dn_uncertainty_file):
        dn_uncertainty_mat = loadmat(dn_uncertainty_file)

        # Check validity of linearity file for dn-based noise
        keys = [
            "input_dn",
            "dn_ratio",
            "rcc",
            "rcc_wl",
        ]
        bad = [
            1 if np.any(~np.isfinite(dn_uncertainty_mat[key])) else 0 for key in keys
        ]
        if np.sum(bad):
            er = f"""
                Invalid value found in dn_uncertainty_mat keys: {[keys[i] for i in bad if i]}.
                Check file at: {config.unknowns.dn_uncertainty_file}
            """
            logging.error(er)
            raise ValueError(er)

        input_dn = dn_uncertainty_mat["input_dn"].squeeze()
        dn_ratio = dn_uncertainty_mat["dn_ratio"].squeeze()
        rcc_in = dn_uncertainty_mat["rcc"].squeeze()
        rcc_wl = dn_uncertainty_mat["rcc_wl"].squeeze()

        rcc_interp = interp1d(rcc_wl, rcc_in, fill_value="extrapolate")
        self.dn_uncertainty_rcc = rcc_interp(self.wl_init)
        self.dn_uncertainty_interp = interp1d(
            input_dn, dn_ratio, fill_value="extrapolate"
        )
        self.dn_uncertainty_inflation = dn_uncertainty_mat.get(
            "inflation", [1.0]
        ).squeeze()
        self.dn_uncertainty_embedding = dn_uncertainty_mat.get(
            "embedding_location", "Sy"
        )

    @staticmethod
    def DN_additive_uncertainty(meas, rcc, interp, inflation):
        # Into DN space with rccs
        dn_est = np.maximum(meas / rcc, 0)
        noise_est = interp(dn_est)
        return np.abs(meas * (noise_est - 1) * inflation)

    def summarize(self, x_instrument, geom):
        """Summary of state vector."""

        if len(x_instrument) < 1:
            return ""
        return "Instrument: " + " ".join(["%5.3f" % xi for xi in x_instrument])
