#! /usr/bin/env python3
#
#  Copyright 2019 California Institute of Technology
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
# Author: Philip G. Brodrick, philip.brodrick@jpl.nasa.gov
#
import logging

import click
import numpy as np
from scipy.ndimage import uniform_filter
from spectral.io import envi

from isofit import configs
from isofit.core.common import envi_header
from isofit.core.fileio import initialize_output
from isofit.core.forward import ForwardModel
from isofit.core.multistate import update_config_for_surface
from isofit.core.units import km_to_m, m_to_km
from isofit.utils.algebraic_line import algebraic_line


def approx_pixel_size(loc, nodata_value=-9999):
    """Average, approximate pixel size assuming planar locally (units in m)."""
    R = 6371000.0

    valid_pixels = np.logical_not(np.any(loc == nodata_value, axis=2))

    # determine if lat/lon or N/E
    sample_coords = loc[np.where(np.all(loc != nodata_value, axis=-1))]
    is_lat_lon = np.nanmax(np.abs(sample_coords[0, :2])) <= 180

    if is_lat_lon:
        lon = np.radians(loc[..., 0])
        lat = np.radians(loc[..., 1])

        dx = R * np.sqrt(
            (lat[:, 1:] - lat[:, :-1]) ** 2
            + (np.cos(lat[:, :-1]) * (lon[:, 1:] - lon[:, :-1])) ** 2
        )
        dy = R * np.sqrt(
            (lat[1:, :] - lat[:-1, :]) ** 2
            + (np.cos(lat[:-1, :]) * (lon[1:, :] - lon[:-1, :])) ** 2
        )
    else:
        dx = np.sqrt(np.sum(np.diff(loc[..., :2], axis=1) ** 2, axis=-1))
        dy = np.sqrt(np.sum(np.diff(loc[..., :2], axis=0) ** 2, axis=-1))

    # Mask pixels before taking nanmean
    dx[~valid_pixels[:, 1:] | ~valid_pixels[:, :-1]] = np.nan
    dy[~valid_pixels[1:, :] | ~valid_pixels[:-1, :]] = np.nan

    pix_size = 0.5 * (np.nanmean(dx) + np.nanmean(dy))

    return pix_size


def get_adjacency_range(sensor_alt_asl, ground_alt_asl, R_sat=1.0, min_range=0.2):
    """Estimate adjacency range based on Richter et al. (2011)."""
    # for satellite case
    if sensor_alt_asl > 95.0:
        r = R_sat
    # for airborne case
    else:
        z_rel = sensor_alt_asl - ground_alt_asl
        R1 = R_sat * (1 - np.exp(-z_rel / 8))
        R2 = R_sat * (1 - np.exp(-ground_alt_asl / 8))
        r = R1 - R2

    if r < min_range:
        r = min_range

    if r > R_sat:
        r = R_sat

    return r


def background_reflectance(
    input_radiance,
    input_loc,
    input_obs,
    config_path,
    lbl_path,
    atm_path,
    bgrfl_path,
    subs_state_path,
    mean_altitude_km,
    mean_elevation_km,
    pixel_size=None,
    smoothing_sigma=[2],
    n_cores=1,
    logging_level="INFO",
    log_file=None,
    use_slic_rfls=True,
    nodata_value=-9999,
):
    """
    Compute an aggregates background reflectance term from a forward model and assumed atmosphere.

    Args:
        input_radiance: Path to the radiance file
        input_loc: Path to the location file
        input_obs: Path to the observation file
        config_path: Path to the isofit config to build forward model
        lbl_path: Path to the segmentation (_lbl) file
        atm_path: Path to the atmosphere file
        subs_state_path: Path to the superpixel state file
        mean_altitude_km: Mean altitude of the sensor in the image (in kilometers)
        mean_elevation_km: Mean elevation of the scene (in kilometers)
        pixel_size: Scene average pixel size (in kilometers)
        smoothing_sigma: Smoothing sigma for the atmospheric interpolation
        n_cores: Number of cores to process on
        log_level: Logging level (default: INFO)
        log_file: Path to the log file (default: None)
        use_slic_rfls: Boolean flag to tell program to run with per-pixel algebraic line solve or the superpixel solution provided.
        nodata_value: Fill value for output cube (default: -9999)
    """

    # Assumed adjacency range of satellite [km]
    R_SAT = 1.0

    # Assumed min adjacency range [km]
    MIN_RANGE = 0.2

    # Option for scipy.ndimage.uniform_filter. This matters the most for scene edges.
    # Setting this to 'nearest' is most likely saftest option for now...
    # We could also think of more custom weighting treatments for borders in future.
    UNIFORM_FILTER_MODE = "nearest"

    conf = configs.create_new_config(config_path)

    # If using multisurface, we grab the first surface from the list
    # TODO this is the only instance of this, but perhaps a config method
    # could help catch this for other future cases.
    if not conf.forward_model.surface.surface_category:
        conf = update_config_for_surface(
            conf, list(conf.forward_model.surface.Surfaces.keys())[0]
        )

    fm = ForwardModel(conf)
    wl = fm.surface.wl

    # Estimate pixel size and adjacency range in km (pixel size is approx. based on loc file)
    loc = envi.open(envi_header(input_loc), input_loc).open_memmap()
    rows, cols, _ = loc.shape
    if pixel_size is None:
        pixel_size = m_to_km(approx_pixel_size(loc=loc, nodata_value=nodata_value))
    adj_range = get_adjacency_range(
        sensor_alt_asl=mean_altitude_km,
        ground_alt_asl=mean_elevation_km,
        R_sat=R_SAT,
        min_range=MIN_RANGE,
    )
    logging.info(
        f"For background reflectance assuming pixel size of {km_to_m(pixel_size):.2f} m "
        f"and adjacency range of {adj_range:.2f} km."
    )

    # Calls algebraic line using presolve config
    if not use_slic_rfls:
        algebraic_line(
            rdn_file=input_radiance,
            loc_file=input_loc,
            obs_file=input_obs,
            isofit_config=config_path,
            segmentation_file=lbl_path,
            isofit_dir=None,
            atm_file=atm_path,
            atm_sigma=smoothing_sigma,
            output_rfl_file=bgrfl_path,
            n_cores=n_cores,
            logging_level=logging_level,
            log_file=log_file,
        )
        bg_rfl = envi.open(envi_header(bgrfl_path), bgrfl_path).open_memmap(
            interleave="bip", writable=True
        )

    # else, falls back to weighting the superpixel rfl directly
    else:
        rfl_output = initialize_output(
            output_metadata={
                "data type": 4,
                "file type": "ENVI Standard",
                "byte order": 0,
                "no data value": nodata_value,
                "wavelength units": "Nanometers",
                "wavelength": wl,
                "lines": rows,
                "samples": cols,
                "interleave": "bip",
            },
            outpath=bgrfl_path,
            out_shape=(rows, cols, len(wl)),
            bands=f"{len(wl)}",
            description="Background reflectance for each pixel used in OE inversion",
        )
        labels = envi.open(envi_header(lbl_path), lbl_path).load().squeeze().astype(int)
        subs_state = envi.open(envi_header(subs_state_path), subs_state_path).load()
        bg_rfl = envi.open(envi_header(rfl_output), rfl_output).open_memmap(
            interleave="bip", writable=True
        )
        rfl_samples = subs_state[:, 0, fm.idx_surf_rfl]
        bg_rfl[:, :, :] = np.squeeze(rfl_samples[labels, :])

    # For nodata regions, assume the mean of the image
    bg_rfl[np.any(bg_rfl == nodata_value, axis=-1), :] = np.nan
    bg_rfl[:] = np.where(
        np.isnan(bg_rfl), np.nanmean(bg_rfl, axis=(0, 1), keepdims=True), bg_rfl
    )

    # For now, this applies a uniform window average based on adjacency range.
    kernel_diameter = int(np.ceil(2 * np.max(adj_range) / pixel_size + 1))
    bg_rfl[:, :, :] = uniform_filter(
        bg_rfl, size=(kernel_diameter, kernel_diameter, 1), mode=UNIFORM_FILTER_MODE
    )

    del bg_rfl, loc

    return


@click.command(name="background_rfl")
@click.argument("input_radiance")
@click.argument("input_loc")
@click.argument("input_obs")
@click.argument("config_path")
@click.argument("lbl_path")
@click.argument("atm_path")
@click.argument("bgrfl_path")
@click.argument("subs_state_path")
@click.argument("mean_altitude_km")
@click.argument("mean_elevation_km")
@click.option(
    "--pixel_size", type=float, help="Scene average pixel size (in kilometers)"
)
@click.option(
    "--atm_sigma",
    "-as",
    type=float,
    multiple=True,
    default=[2],
    help="smoothing sigma for atmospheric interpolation",
)
@click.option(
    "--n_cores",
    type=int,
    default=-1,
    help="number of cores to use for parallel processing (default: all available cores)",
)
@click.option("--logging_level", help="logging level", type=str, default="INFO")
@click.option("--log_file", help="logging file", type=str, default=None)
@click.option(
    "--use_slic_rfls",
    help="strategy for base reflectance cube",
    is_flag=True,
)
@click.option(
    "--nodata_value", help="expected no-data value", type=int, default=-9999.0
)
def cli(**kwargs):
    """Calculate the background reflectance cube"""
    background_reflectance(**kwargs)
