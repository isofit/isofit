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

import numpy as np
from scipy.linalg import block_diag

from isofit.core.common import eps, resample_spectrum, svd_inv_sqrt
from isofit.data import env
from isofit.surface.surface import DefaultState, PriorUpdate
from isofit.surface.surface_multicomp import MultiComponentSurface

DefaultSkyGlintPrior = DefaultState(
    bounds=[0.0, 10.0],
    scale=1.0,
    prior_mean=1 / np.pi,
    prior_sigma=100.0,
    init=1 / np.pi,
)

DefaultSunGlintPrior = DefaultState(
    bounds=[0.0, 10.0],
    scale=1.0,
    prior_mean=0.02,
    prior_sigma=100.0,
    init=4.0,
)


class GlintModelSurface(MultiComponentSurface):
    """A model of the surface based on a collection of multivariate
    Gaussians, extended with two surface glint terms (sun + sky glint)."""

    def __init__(self, full_config: Config):
        super().__init__(full_config)

        config = full_config.forward_model.surface

        # TODO: Enforce this attribute in the config, not here (this is hidden)
        self.statevec_names.extend(["SKY_GLINT", "SUN_GLINT"])
        self.glint_ind = len(self.statevec_names) - 2
        self.sky_glint_ind = self.glint_ind
        self.sun_glint_ind = self.glint_ind + 1
        self.n_state = self.n_state + 2
        self.idx_surface = np.arange(len(self.statevec_names))

        # TODO Remove or update ability to smooth on any statevector idx
        self.analytical_iv_idx = np.arange(len(self.statevec_names))

        # Old syntax (setting optimizaion and prior directly from config:
        # self.sun_glint_sigma = (
        #     config.sun_glint_prior_sigma
        #     * np.array(self.scale[self.sun_glint_ind])
        # ) ** 2

        # New syntax pulling from populated config object. The glint state
        # vector elements are optional in the config, so fall back to the
        # module-level defaults when they are not provided.
        sky_glint = config.statevector.SKY_GLINT or DefaultSkyGlintPrior
        sun_glint = config.statevector.SUN_GLINT or DefaultSunGlintPrior

        self.init.extend(
            [
                sky_glint.init,
                sun_glint.init,
            ]
        )

        self.scale.extend(
            [
                sky_glint.scale,
                sun_glint.scale,
            ]
        )

        self.bounds.extend(
            [
                sky_glint.bounds,
                sun_glint.bounds,
            ]
        )

        self.sky_glint_mean = sky_glint.prior_mean
        self.sky_glint_sigma = (sky_glint.prior_sigma) ** 2

        self.sun_glint_mean = sun_glint.prior_mean
        self.sun_glint_sigma = (sun_glint.prior_sigma) ** 2

        # Compute and and cache normalized Sa inversions for glint case
        Cov = np.array([[self.sky_glint_sigma, 0], [0, self.sun_glint_sigma]])
        self.Sa_inv_glint, self.Sa_inv_sqrt_glint = svd_inv_sqrt(
            Cov / np.mean(np.diag(Cov))
        )
        # Check for fwhm, if not in surface -> use instrument
        if not len(self.fwhm):
            q = np.loadtxt(full_config.forward_model.instrument.wavelength_file)

            # Assume that fwhm is the second dim, and that wl file has multi-dim
            assert q.shape[1] > 1

            fwhm = q[:, 1]
            if q[0, 0] < 100:
                fwhm = units.micron_to_nm(fwhm)
            self.fwhm = fwhm

        # Refractive index file
        # [:, 0] - wavelength (nm)
        # [:, 2] - refractive index
        real_ref_idx = np.loadtxt(config.refractive_index_path)
        self.real_ref_idx = resample_spectrum(
            real_ref_idx[:, 1], real_ref_idx[:, 0], self.wl, self.fwhm
        )

    def heuristic_prior_update(self, x_surface, geom, pixel_heuristic_priors):
        """Get the updates for xa, Sa, Sa_inv, Sa_inv_sqrt.
        The format follows:
            xa: (statevec_idx: list[int], update_values: ndarray[float])
            Sa: (statevec_idx: list[int], update_values: ndarray[float])
            Sa_inv: (statevec_idx: list[int], update_values: ndarray[float])
            Sa_inv_sqrt: (statevec_idx: list[int], update_values: ndarray[float])

        NOTE this is only implemented for Sun glint xa here.
        Would have to be extended for more complex heuristics
        """
        if "SUN_GLINT" in pixel_heuristic_priors:
            return PriorUpdate(
                xa=(
                    np.atleast_1d(self.sun_glint_ind),
                    np.atleast_1d(x_surface[self.sun_glint_ind]),
                )
            )
        else:
            return PriorUpdate()

    def xa(self, x_surface, geom):
        """Mean of prior distribution, calculated at state x."""
        mu = MultiComponentSurface.xa(self, x_surface, geom)
        mu[self.sky_glint_ind] = self.sky_glint_mean
        mu[self.sun_glint_ind] = self.sun_glint_mean

        return mu

    def Sa(self, x_surface, geom):
        """Covariance of prior distribution, calculated at state x.  We find
        the covariance in a normalized space (normalizing by z) and then un-
        normalize the result for the calling function."""

        Sa_unnormalized, Sa_inv_normalized, Sa_inv_sqrt_normalized = (
            MultiComponentSurface.Sa(self, x_surface, geom)
        )
        Sa_unnormalized[self.sun_glint_ind, self.sun_glint_ind] = self.sun_glint_sigma
        Sa_unnormalized[self.sky_glint_ind, self.sky_glint_ind] = self.sky_glint_sigma

        # Append normalized Sa inv and sqrt from glint model
        Sa_inv_normalized = block_diag(Sa_inv_normalized, self.Sa_inv_glint)
        Sa_inv_sqrt_normalized = block_diag(
            Sa_inv_sqrt_normalized, self.Sa_inv_sqrt_glint
        )

        return Sa_unnormalized, Sa_inv_normalized, Sa_inv_sqrt_normalized

    def fit_params(self, rfl_meas, geom, *args):
        """Given a reflectance estimate and one or more emissive parameters,
        fit a state vector.
        """
        # Make sure the glint estimation is not
        # driving short wavelengths into the negative
        # causes issues in inversion
        blue_band_1 = np.argmin(np.abs(450 - self.wl))
        blue_band_2 = np.argmin(np.abs(500 - self.wl))

        # Estimate additive glint. Uses multiple options to handle different sensors.
        # Try SWIR, then NIR
        blue_band_1 = np.argmin(np.abs(450 - self.wl))
        blue_band_2 = np.argmin(np.abs(500 - self.wl))

        glint_band_1 = np.argmin(np.abs(1000 - self.wl))
        glint_band_2 = np.argmin(np.abs(1020 - self.wl))

        glint_est = np.min(
            [
                np.median(rfl_meas[blue_band_1:blue_band_2]),
                np.median(rfl_meas[glint_band_1:glint_band_2]),
            ]
        )

        # glint_est is calc. in RFL-space. Makes sense that rfl < 1.0
        bounds_glint_est = [
            0,
            5.0,
        ]
        glint_est = max(
            bounds_glint_est[0] + eps,
            min(bounds_glint_est[1] - eps, glint_est),
        )
        lamb_est = rfl_meas - glint_est
        x = MultiComponentSurface.fit_params(self, lamb_est, geom)  # Bounds reflectance

        # Get estimate for g_dd and g_dsf parameters
        # Set sky glint to a static number; use prior mean.
        g_dsf_est = self.init[self.sky_glint_ind]

        # Reference wavelength
        ref_wl = 1050  # Choices 1050 nm, 1640 nm
        g_dd_est = (
            glint_est
            / self.fresnel_rf(geom.observer_zenith)[np.argmin(np.abs(self.wl - ref_wl))]
        )

        # Updating self.init will set the prior mean (xa) to this value
        self.init[self.sun_glint_ind] = g_dd_est
        geom.sun_glint_init = g_dd_est

        # SKY_GLINT g_dsf
        x[self.sky_glint_ind] = g_dsf_est
        # SUN_GLINT g_dd
        x[self.sun_glint_ind] = g_dd_est

        return x

    def calc_rfl(self, x_surface, geom):
        """Direct and diffuse Reflectance (includes sun and sky glint).

        Inputs:
        x_surface : np.ndarray
            Surface portion of the statevector element
        geom : Geometry
            Isofit geometry object

        Outputs:
        rho_dir_dir : np.ndarray
            Reflectance quantity for downward direct photon paths
        rho_dif_dir : np.ndarray
            Reflectance quantity for downward diffuse photon paths

        NOTE:
            Here, we treat direct and diffuse photon path reflectance
            differently. The sun and sky glint magnitudes are statevector
            elements that interact with the two reflectance quantities
            independently.
        """
        # fresnel reflectance factor (approx. 0.02 for nadir view)
        rho_ls = self.fresnel_rf(geom.observer_zenith)

        # Enforce bounds, also turns -9999. fill into 0.
        # Note if null_value > bounds[1], will return bounds[1]
        sun_glint = (
            np.max(
                [
                    self.bounds[self.sun_glint_ind][0],
                    np.min(
                        [
                            self.bounds[self.sun_glint_ind][1],
                            x_surface[self.sun_glint_ind],
                        ]
                    ),
                ]
            )
            * rho_ls
        )

        sky_glint = (
            np.max(
                [
                    self.bounds[self.sky_glint_ind][0],
                    np.min(
                        [
                            self.bounds[self.sky_glint_ind][1],
                            x_surface[self.sky_glint_ind],
                        ]
                    ),
                ]
            )
            * rho_ls
        )

        rho_dir_dir = self.calc_lamb(x_surface, geom) + sun_glint
        rho_dif_dir = self.calc_lamb(x_surface, geom) + sky_glint

        return rho_dir_dir, rho_dif_dir

    def drfl_dsurface(self, x_surface, geom):
        """Partial derivative of reflectance with respect to state vector,
        calculated at x_surface.
        """

        drfl = self.dlamb_dsurface(x_surface, geom)

        rho_ls = self.fresnel_rf(geom.observer_zenith)
        # TODO make the indexing better for the surface state elements
        drfl[:, self.sun_glint_ind] = rho_ls
        drfl[:, self.sky_glint_ind] = rho_ls

        return drfl

    def drdn_dglint(self, L_tot, drdn_dgdd, s_alb, rho_dif_dir):
        """Derivative of radiance with respect to
        the direct and diffuse glint terms"""
        drdn_dgdsf = (L_tot / ((1.0 - (s_alb * rho_dif_dir)) ** 2)) - drdn_dgdd

        return drdn_dgdd, drdn_dgdsf

    def drdn_dsurface(
        self,
        rho_dif_dir,
        rho_dir_dir,
        drfl_dsurface,
        dLs_dsurface,
        x_surface,
        geom,
        transm_down_dir,
        s_alb,
        t_total_up,
        L_tot,
        L_dir_dir=None,
        L_dir_dif=None,
        L_dif_dir=None,
        L_dif_dif=None,
    ):
        """Derivative of radiance with respect to
        full surface vector"""
        # Construct the output matrix
        # Dimensions should be (len(RT.wl), len(x_surface))
        # which is correctly handled by the instrument resampling
        drdn_dsurface = np.zeros(drfl_dsurface.shape)
        drdn_drfl = self.drdn_drfl(
            L_tot,
            s_alb,
            rho_dif_dir,
            L_dir_dir=L_dir_dir,
            L_dir_dif=L_dir_dif,
            L_dif_dir=L_dif_dir,
            L_dif_dif=L_dif_dif,
        )
        drdn_dsurface[:, : self.n_wl] = np.multiply(
            drdn_drfl[:, np.newaxis], drfl_dsurface[:, : self.n_wl]
        )

        # Glint derivatives
        drdn_dgdd, drdn_dgdsf = self.drdn_dglint(
            L_tot=L_tot,
            drdn_dgdd=(L_dir_dir + L_dir_dif),
            s_alb=s_alb,
            rho_dif_dir=rho_dif_dir,
        )

        # Store the glint derivatives as last two rows in drdn_drfl
        drdn_dsurface[:, self.sun_glint_ind] = (
            drdn_dgdd * drfl_dsurface[:, self.sun_glint_ind]
        )
        drdn_dsurface[:, self.sky_glint_ind] = (
            drdn_dgdsf * drfl_dsurface[:, self.sky_glint_ind]
        )

        # Get the derivative w.r.t. surface emission
        drdn_dLs = np.multiply(self.drdn_dLs(t_total_up)[:, np.newaxis], dLs_dsurface)

        return np.add(drdn_dsurface, drdn_dLs)

    def analytical_model(
        self,
        L_tot,
        geom,
        s_alb=None,
        L_dir_dir=None,
        L_dir_dif=None,
        L_dif_dir=None,
        L_dif_dif=None,
    ):
        """
        Linearization of the glint terms to use in AOE inner loop.
        Function will fetch the linearization of the rho terms and
        add the matrix components for the direct glint term.
        Currently we set the diffuse glint scaling term to constant
        value, which makes the AOE inner loop inversion possible.
        """
        rho_ls = self.fresnel_rf(geom.observer_zenith)

        # Construct the H matrix from:
        # theta (rho portion)
        # gam (sun glint portion)
        # ep (sky glint portion)
        H = super().analytical_model(
            L_tot,
            geom,
            s_alb,
            L_dir_dir,
            L_dir_dif,
            L_dif_dir,
            L_dif_dif,
        )

        # NOTE: The order of ep and gam respectively is important
        # It must match the alphabeitcal order of the glint terms

        # Diffuse portion
        ep = L_dif_dir * rho_ls
        # If you ignore multi-scattering
        # ep = (L_dif_dir + L_dif_dif) * rho_ls
        ep = np.reshape(ep, (len(ep), 1))
        H = np.append(H, ep, axis=1)

        # Direct portion
        gam = L_dir_dir * rho_ls
        gam = np.reshape(gam, (len(gam), 1))
        H = np.append(H, gam, axis=1)

        return H

    def summarize(self, x_surface, geom):
        """Summary of state vector."""

        return MultiComponentSurface.summarize(
            self, x_surface, geom
        ) + " Sun Glint: %5.3f, Sky Glint: %5.3f" % (
            x_surface[self.sun_glint_ind],
            x_surface[self.sky_glint_ind],
        )

    def fresnel_rf(self, vza):
        """Calculates reflectance factor of sky radiance based on the
        Fresnel equation for unpolarized light as a function of view zenith angle (vza).

        There is some discussion to whether the vza or sza is the appropriate angle to use here.
        We follow Gege WASI-2D (2014) implementation. Following Gege's suggestion: when working
        within radiance units, view zenith is the relevant angle. Gao and Li (2021) are working
        in irradiance units, where their implementation is integrating across observation
        angles, and the sza is the relevant angle for averaged reflectances.
        """
        if vza > 0.0:
            n_w = 1.33  # refractive index of water
            theta = np.deg2rad(vza)

            # calculate angle of refraction using Snell′s law
            theta_i = np.arcsin(np.sin(theta) / self.real_ref_idx)

            # reflectance factor of sky radiance based on the Fresnel equation for unpolarized light
            rho_ls = 0.5 * np.abs(
                ((np.sin(theta - theta_i) ** 2) / (np.sin(theta + theta_i) ** 2))
                + ((np.tan(theta - theta_i) ** 2) / (np.tan(theta + theta_i) ** 2))
            )
        else:
            # the reflectance factor converges to 0.02 for view angles equal to 0.0°
            rho_ls = np.array([0.02 for i in self.real_ref_idx])

        return rho_ls
