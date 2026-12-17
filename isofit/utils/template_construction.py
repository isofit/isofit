#! /usr/bin/env python3
#
# Authors: Philip G. Brodrick and Niklas Bohn
#
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from os.path import abspath, exists, join, split
from shutil import copyfile

import netCDF4 as nc
import numpy as np
from scipy.io import loadmat
from spectral.io import envi

from isofit import __version__
from isofit.atmosphere.atmosphere import (
    aeronet_model,
    modtran_aot_lowerbound_polynomials,
    modtran_water_upperbound_polynomials,
)
from isofit.configs import Config
from isofit.configs.sections.instrument import WORKING_WAVELENGTH_CAL_VARIABLES
from isofit.core import units
from isofit.core.common import envi_header, expand_path, json_load_ascii
from isofit.core.instrument import (
    DefaultEOFPrior,
    DefaultGROWFWHMPrior,
    DefaultRCCPrior,
    DefaultWLSHIFTPrior,
    DefaultWLSPLPrior,
)
from isofit.core.multistate import SurfaceMapping
from isofit.data import env
from isofit.luts.reader import inspect_lut_dimensions
from isofit.utils.surface_model import surface_model
from isofit.surface.surface_lut import load_prebuilt_surface


class Pathnames:
    """Class to determine and hold the large number of relative and absolute paths that are needed for isofit and
    MODTRAN configuration files.
    """

    def __init__(
        self,
        input_radiance,
        input_loc,
        input_obs,
        surface_class_file,
        surface_path,
        working_directory,
        ray_temp_dir,
        sensor="NA-*",
        copy_input_files=False,
        modtran_path=None,
        rdn_factors_path=None,
        model_discrepancy_path=None,
        aerosol_climatology_path=None,
        channelized_uncertainty_path=None,
        instrument_noise_path=None,
        interpolate_inplace=False,
        skyview_factor=None,
        subs: bool = False,
        classify_multisurface: bool = False,
        use_background_rfl: bool = False,
        dn_uncertainty_file: str = None,
        eof_path=None,
    ):
        # Determine FID based on sensor name
        if sensor == "ang":
            self.fid = split(input_radiance)[-1][:18]
        elif sensor == "av3":
            self.fid = split(input_radiance)[-1][:18]
        elif sensor == "av4":
            self.fid = split(input_radiance)[-1][:-8]
        elif sensor == "av5":
            self.fid = split(input_radiance)[-1][:18]
        elif sensor == "avcl":
            self.fid = split(input_radiance)[-1][:16]
        elif sensor == "emit":
            self.fid = split(input_radiance)[-1][:19]
        elif sensor == "enmap":
            self.fid = split(input_radiance)[-1].split("_")[5]
        elif sensor == "hyp":
            self.fid = split(input_radiance)[-1][:22]
        elif sensor == "neon":
            self.fid = split(input_radiance)[-1][:21]
        elif sensor == "prism":
            self.fid = split(input_radiance)[-1][:18]
        elif sensor == "prisma":
            self.fid = input_radiance.split("/")[-1].split("_")[1]
        elif sensor == "gao":
            self.fid = split(input_radiance)[-1][:23]
        elif sensor == "oci":
            self.fid = split(input_radiance)[-1][:24]
        elif sensor == "tanager":
            self.fid = split(input_radiance)[-1][:23]
        elif sensor == "custom" or sensor[:2] == "NA":
            # Custom sensors ("custom" or "NA") keep the full basename, minus any
            # trailing _rdn
            self.fid = os.path.splitext(os.path.basename(input_radiance))[0]
            self.fid = self.fid.removesuffix("_rdn")

        logging.info("Flightline ID: %s" % self.fid)

        # Names from inputs
        self.aerosol_climatology = aerosol_climatology_path
        self.input_radiance_file = input_radiance
        self.input_loc_file = input_loc
        self.input_obs_file = input_obs
        self.working_directory = abspath(working_directory)

        self.full_lut_directory = abspath(join(self.working_directory, "lut_full/"))

        self.surface_path = surface_path

        # set up some sub-directories
        self.lut_h2o_directory = abspath(join(self.working_directory, "lut_h2o/"))
        self.config_directory = abspath(join(self.working_directory, "config/"))
        self.data_directory = abspath(join(self.working_directory, "data/"))
        self.input_data_directory = abspath(join(self.working_directory, "input/"))
        self.output_directory = abspath(join(self.working_directory, "output/"))

        # define all output names
        rdn_fname = self.fid + "_rdn"
        self.rfl_working_path = abspath(
            join(self.output_directory, rdn_fname.replace("_rdn", "_rfl"))
        )
        self.uncert_working_path = abspath(
            join(self.output_directory, rdn_fname.replace("_rdn", "_uncert"))
        )
        self.lbl_working_path = abspath(
            join(self.output_directory, rdn_fname.replace("_rdn", "_lbl"))
        )
        self.state_working_path = abspath(
            join(self.output_directory, rdn_fname.replace("_rdn", "_state"))
        )
        self.h2o_working_path = abspath(
            join(self.output_directory, rdn_fname.replace("_rdn", "_h2o"))
        )

        self.surface_template_path = abspath(join(self.data_directory, "surface.mat"))
        self.surface_working_paths = {}

        if use_background_rfl:
            self.bgrfl_working_path = abspath(
                join(self.data_directory, rdn_fname.replace("_rdn", "_bgrfl"))
            )
            self.atm_presolve = abspath(
                join(self.output_directory, rdn_fname.replace("_rdn", "_atm_presolve"))
            )
        else:
            self.bgrfl_working_path = None
            self.atm_presolve = None

        if copy_input_files is True:
            self.radiance_working_path = abspath(
                join(self.input_data_directory, rdn_fname)
            )
            self.obs_working_path = abspath(
                join(self.input_data_directory, self.fid + "_obs")
            )
            self.loc_working_path = abspath(
                join(self.input_data_directory, self.fid + "_loc")
            )

            if classify_multisurface and not surface_class_file:
                self.surface_class_working_path = abspath(
                    join(self.input_data_directory, self.fid + "_surface_class")
                )
            else:
                self.surface_class_working_path = (
                    abspath(surface_class_file) if surface_class_file else None
                )

            self.surface_class_subs_path = abspath(
                join(self.input_data_directory, self.fid + "_subs_surface_class")
            )

        else:
            self.radiance_working_path = abspath(self.input_radiance_file)
            self.obs_working_path = abspath(self.input_obs_file)
            self.loc_working_path = abspath(self.input_loc_file)

            if classify_multisurface and not surface_class_file:
                self.surface_class_working_path = abspath(
                    join(self.input_data_directory, self.fid + "_surface_class")
                )
            else:
                self.surface_class_working_path = (
                    abspath(surface_class_file) if surface_class_file else None
                )

            self.surface_class_subs_path = abspath(
                join(self.input_data_directory, self.fid + "_subs_surface_class")
            )

        if interpolate_inplace:
            self.radiance_interp_path = self.radiance_working_path
        else:
            self.radiance_interp_path = abspath(
                join(self.input_data_directory, rdn_fname + "_interp")
            )

        if channelized_uncertainty_path:
            self.input_channelized_uncertainty_path = channelized_uncertainty_path
        else:
            self.input_channelized_uncertainty_path = os.getenv(
                "ISOFIT_CHANNELIZED_UNCERTAINTY"
            )

        self.channelized_uncertainty_working_path = abspath(
            join(self.data_directory, "channelized_uncertainty.txt")
        )

        if model_discrepancy_path:
            self.input_model_discrepancy_path = model_discrepancy_path
        else:
            self.input_model_discrepancy_path = None

        self.model_discrepancy_working_path = abspath(
            join(self.data_directory, "model_discrepancy.mat")
        )

        self.dn_uncertainty_file = dn_uncertainty_file

        if eof_path:
            self.eof_path = eof_path
        else:
            self.eof_path = None

        self.eof_working_path = abspath(join(self.data_directory, "eof.txt"))

        if skyview_factor:
            self.svf_working_path = abspath(skyview_factor)
            self.svf_subs_path = abspath(
                join(self.input_data_directory, self.fid + "_subs_svf")
            )
        else:
            self.svf_working_path = None
            self.svf_subs_path = None

        if use_background_rfl:
            self.bgrfl_subs_path = abspath(
                join(self.input_data_directory, self.fid + "_subs_bgrfl")
            )
        else:
            self.bgrfl_subs_path = None

        self.rdn_subs_path = abspath(
            join(self.input_data_directory, self.fid + "_subs_rdn")
        )
        self.obs_subs_path = abspath(
            join(self.input_data_directory, self.fid + "_subs_obs")
        )
        self.loc_subs_path = abspath(
            join(self.input_data_directory, self.fid + "_subs_loc")
        )

        self.rfl_subs_path = abspath(
            # join(self.output_directory, self.fid + f"{subs_str}" + "_rfl")
            join(self.output_directory, self.fid + "_subs_rfl")
        )
        self.atm_coeff_path = abspath(
            join(self.output_directory, self.fid + "_subs_atm")
        )
        self.state_subs_path = abspath(
            join(self.output_directory, self.fid + "_subs_state")
        )
        self.uncert_subs_path = abspath(
            join(self.output_directory, self.fid + "_subs_uncert")
        )
        self.h2o_subs_path = abspath(
            join(self.output_directory, self.fid + "_subs_h2o")
        )

        self.wavelength_path = abspath(join(self.data_directory, "wavelengths.txt"))

        self.modtran_template_path = abspath(
            join(self.config_directory, self.fid + "_modtran_tpl.json")
        )
        self.h2o_template_path = abspath(
            join(self.config_directory, self.fid + "_h2o_tpl.json")
        )

        self.isofit_full_config_path = abspath(
            join(self.config_directory, self.fid + "_isofit.json")
        )
        self.h2o_config_path = abspath(
            join(self.config_directory, self.fid + "_h2o.json")
        )

        if modtran_path:
            self.modtran_path = modtran_path
        else:
            self.modtran_path = os.getenv("MODTRAN_DIR", env.modtran)

        self.sixs_path = os.getenv("SIXS_DIR", env.sixs)

        self.noise_path = None
        if sensor == "avcl":
            self.noise_path = str(env.path("data", "avirisc_noise.txt"))
        elif sensor == "oci":
            self.noise_path = str(env.path("data", "oci", "oci_noise.txt"))
        elif sensor == "emit":
            self.noise_path = str(env.path("data", "emit_noise.txt"))
            if self.input_channelized_uncertainty_path is None:
                self.input_channelized_uncertainty_path = str(
                    env.path("data", "emit_osf_uncertainty.txt")
                )
            if self.input_model_discrepancy_path is None:
                self.input_model_discrepancy_path = str(
                    env.path("data", "emit_model_discrepancy.mat")
                )
            if self.eof_path is None:
                self.eof_path = str(env.path("data", "emit_eofs.txt"))
        elif sensor == "tanager":
            self.noise_path = str(env.path("data", "tanager1_noise_20241016.txt"))

        # Override noise path if provided
        if instrument_noise_path is not None:
            if self.noise_path is not None:
                logging.info(
                    f"Overriding default instrument noise path {self.noise_path} with user-provided path {instrument_noise_path}"
                )
            self.noise_path = instrument_noise_path

        if self.noise_path is None:
            logging.info("no noise path found, proceeding without")

        self.earth_sun_distance_path = str(env.path("data", "earth_sun_distance.txt"))

        irr_path = [
            "examples",
            "20151026_SantaMonica",
            "data",
            "prism_optimized_irr.dat",
        ]
        if sensor == "oci":
            irr_path = ["data", "oci", "tsis_f0_0p1.txt"]

        self.irradiance_file = str(env.path(*irr_path))

        self.aerosol_tpl_path = str(env.path("data", "aerosol_template.json"))
        self.rdn_factors_path = None
        if rdn_factors_path is not None:
            self.rdn_factors_path = abspath(rdn_factors_path)

        self.ray_temp_dir = ray_temp_dir

    def make_directories(self):
        """Build required subdirectories inside working_directory"""
        for dpath in [
            self.working_directory,
            self.lut_h2o_directory,
            self.full_lut_directory,
            self.config_directory,
            self.data_directory,
            self.input_data_directory,
            self.output_directory,
        ]:
            if not exists(dpath):
                os.mkdir(dpath)

    def stage_files(self):
        """Stage data files by copying into working directory"""
        files_to_stage = [
            (self.input_radiance_file, self.radiance_working_path, True),
            (self.input_obs_file, self.obs_working_path, True),
            (self.input_loc_file, self.loc_working_path, True),
            (
                self.input_channelized_uncertainty_path,
                self.channelized_uncertainty_working_path,
                False,
            ),
            (
                self.input_model_discrepancy_path,
                self.model_discrepancy_working_path,
                False,
            ),
            (self.eof_path, self.eof_working_path, False),
        ]

        for src, dst, hasheader in files_to_stage:
            if src is None:
                continue
            if not exists(dst):
                logging.info("Staging %s to %s" % (src, dst))
                copyfile(src, dst)
                if hasheader:
                    copyfile(envi_header(src), envi_header(dst))


class SerialEncoder(json.JSONEncoder):
    """Encoder for json to help ensure json objects can be passed to the workflow manager."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return super(SerialEncoder, self).default(obj)


class LUTConfig:
    """A look up table class, containing default grid options.  All properties may be overridden with the optional
        input configuration file path

    Args:
        lut_config_file: configuration file to override default values
        emulator: emulator used - will modify required points appropriately
        no_min_lut_spacing: span all LUT dimensions with at least 2 points
    """

    def __init__(
        self,
        lut_config_file: str = None,
        emulator: str = None,
        no_min_lut_spacing: bool = False,
        atmosphere_type="ATM_MIDLAT_SUMMER",
        **kwargs,
    ):
        if lut_config_file is not None:
            with open(lut_config_file, "r") as f:
                lut_config = json.load(f)

        # For each element, set the look up table spacing (lut_spacing) as the
        # anticipated spacing value, or 0 to use a single point (not LUT).
        # Set the 'lut_spacing_min' as the minimum distance allowed - if separation
        # does not meet this threshold based on the available data, on a single
        # point will be used.

        # Units of kilometers
        self.elevation_spacing = 0.25
        self.elevation_spacing_min = 0.2

        # Units of g / m2
        self.h2o_spacing = 0.25
        self.h2o_spacing_min = 0.03

        # Special parameter to specify the minimum allowable water vapor value in g / m2
        self.h2o_min = 0.2

        # Set defaults, will override based on settings
        # Units of g / m2
        modtran_max_water = modtran_water_upperbound_polynomials()[atmosphere_type](0)
        self.h2o_range = [0.2, modtran_max_water]

        # Units of degrees
        self.to_sensor_zenith_spacing = 10
        self.to_sensor_zenith_spacing_min = 2

        # Units of degrees
        self.to_sun_zenith_spacing = 10
        self.to_sun_zenith_spacing_min = 2

        # Units of degrees
        self.relative_azimuth_spacing = 60
        self.relative_azimuth_spacing_min = 25

        # Units of AOT
        self.aerosol_0_spacing = 0
        self.aerosol_0_spacing_min = 0

        # Units of AOT
        self.aerosol_1_spacing = 0
        self.aerosol_1_spacing_min = 0

        # Units of AOT
        self.aerosol_2_spacing = 0.1
        self.aerosol_2_spacing_min = 0

        # Units of AOT
        modtran_min_aerosol = modtran_aot_lowerbound_polynomials()[atmosphere_type](0)
        self.aerosol_0_range = [modtran_min_aerosol, 1]
        self.aerosol_1_range = [modtran_min_aerosol, 1]
        self.aerosol_2_range = [modtran_min_aerosol, 1]
        self.aot_550_range = [modtran_min_aerosol, 1]

        self.aot_550_spacing = 0
        self.aot_550_spacing_min = 0

        # CO2 ppm
        self.co2_range = [380, 440]
        self.co2_spacing = 60
        self.co2_spacing_min = 60

        self.no_min_lut_spacing = no_min_lut_spacing

        aerosol_keys = [
            "aerosol_0_range",
            "aerosol_1_range",
            "aerosol_2_range",
            "aot_550_range",
        ]

        # Overwrite anything that comes from kwargs
        self.__dict__.update(kwargs)

        # Overwrite anything that comes from config file
        if lut_config_file is not None:
            self.__dict__.update(lut_config)

        # Update aerosol ranges for Modtran ranges
        for key in aerosol_keys:
            if key in self.__dict__:
                config_range = getattr(self, key, [0, 1])
                valid_range = [
                    max(modtran_min_aerosol, config_range[0]),
                    config_range[1],
                ]
                setattr(self, key, valid_range)

        # Make sure the low end of the aerosol range is used
        if emulator is not None and os.path.splitext(emulator)[1] != ".jld2":
            self.aot_550_range = self.aerosol_2_range
            self.aot_550_spacing = self.aerosol_2_spacing
            self.aot_550_spacing_min = self.aerosol_2_spacing_min
            self.aerosol_2_spacing = 0

    def get_grid_with_data(
        self, data_input: np.array, spacing: float, min_spacing: float
    ):
        min_val = np.min(data_input)
        max_val = np.max(data_input)
        return self.get_grid(min_val, max_val, spacing, min_spacing)

    def get_grid(
        self, minval: float, maxval: float, spacing: float, min_spacing: float
    ):
        if spacing == 0:
            logging.debug("Grid spacing set at 0, using no grid.")
            return None
        num_gridpoints = int(np.ceil((maxval - minval) / spacing)) + 1

        # if we want to ensure there is no minimum spacing, override the spacing
        # value to set the number of grid points to at least 2
        if (
            self.no_min_lut_spacing
            and num_gridpoints == 1
            and np.isclose(maxval, minval) is False
        ):
            num_gridpoints = 2

        grid = np.linspace(minval, maxval, num_gridpoints)

        if min_spacing > 0.0001:
            grid = np.round(grid, 4)
        if len(grid) == 1:
            logging.debug(
                f"Grid spacing is 0, which is less than {min_spacing}.  No grid used"
            )
            return None
        elif (
            # Need this first conditional to rule out rounding errors
            len(grid) == 2
            and np.abs(grid[1] - grid[0]) < min_spacing
            and self.no_min_lut_spacing is False
        ):
            logging.debug(
                f"Grid spacing is {grid[1]-grid[0]}, which is less than {min_spacing}. "
                " No grid used"
            )
            return None
        else:
            return grid


class SerialEncoder(json.JSONEncoder):
    """Encoder for json to help ensure json objects can be passed to the workflow manager."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return super(SerialEncoder, self).default(obj)


def check_surface_model(
    surface_path: str,
    output_model_path: str = None,
    wl: np.array = [],
    surface_wavelength_path: str = "",
    surface_category: str = "multicomponent_surface",
    multisurface: bool = False,
) -> str:
    """
    Checks and rebuilds surface model if needed.

    TODO - Could be extended to allow for both dir and file surface_path
           inputs. The dir inputs could accomdate complex surfaces where
           different surface priors might be useful. This extension
           would be relatively easy. Wrap this in a check for surface_path
           vs. surface_path_dir. Each file in the dir can undergo the
           same check coded here.

    Args:
        surface_path: path to surface model or config dict
        wl: instrument center wavelengths
        surface_wavelength_path: path to wavelength file
    """
    if os.path.isfile(surface_path):
        if surface_path.endswith(".mat"):

            if surface_category == "lut_surface":
                raise ValueError(
                    "Apply OE using lut_surface can only be run from a .json surface file."
                )

            # check wavelength grid of surface model if provided
            model_dict = loadmat(surface_path)
            wl_surface = model_dict["wl"][0]

            if not len(wl):
                logging.info("No wl array given. Not checking channel number matchup")

            elif len(wl_surface) != len(wl):
                raise ValueError(
                    "Number of channels provided in surface model file does not match"
                    " wavelengths in radiance cube. Please rebuild your surface model."
                )
            if not np.all(np.isclose(wl_surface, wl, atol=0.01)):
                logging.warning(
                    "Center wavelengths provided in surface model file do not match"
                    " wavelengths in radiance cube. Please consider rebuilding your"
                    " surface model for optimal performance."
                )

            if multisurface:
                # TODO Change the surface model structure for multisurface runs
                # Instead of passing multiple surface.mat files throughout.
                # Carry the surface type keys and dynamically select the matching type within surface.component
                raise ValueError(
                    "Apply OE in multistate-mode can currently only be run from a .json surface file. Please use the path to the .json file as the surface_ath. Must include the 'surface_type' keys."
                )

            return {surface_category: surface_path}

        elif surface_path.endswith(".json"):
            logging.info(
                "No surface model provided. Build new one using given config file."
            )

            if not surface_wavelength_path:
                raise ValueError(
                    "Building surface model requires input surface wavelength path"
                )

            if not output_model_path:
                logging.info(
                    "No output path provided via check_surface, "
                    "using output file within surface config."
                )
                configdir, _ = os.path.split(os.path.abspath(surface_path))
                config = json_load_ascii(surface_path, shell_replace=True)
                output_model_path = expand_path(configdir, config["output_model_file"])

            surface_model(
                config_path=surface_path,
                wavelength_path=surface_wavelength_path,
                output_path=output_model_path,
                multisurface=multisurface,
            )

            # Handle a multisurface run with split
            if multisurface:
                config = json_load_ascii(surface_path, shell_replace=True)
                surface_categories = []
                for source in config["sources"]:
                    surface_category = source.get("surface_category")
                    if not surface_category:
                        raise ValueError(
                            "Multisurface ISOFIT surface configs require "
                            "surface category to be specific in config. "
                            "No 'surface_category' key found. Check config"
                        )
                    surface_categories.append(surface_category)

                surface_paths = {}
                for surface_category in np.unique(surface_categories):
                    name, ext = os.path.splitext(output_model_path)
                    surface_paths[str(surface_category)] = (
                        f"{name}_{str(surface_category)}{ext}"
                    )

            else:
                surface_paths = {surface_category: output_model_path}

            for path in surface_paths.values():
                try:
                    model_dict = loadmat(path)
                except ValueError:
                    raise ValueError(
                        "Surface.mat file failed to load. " "Check configuration."
                    )
            return surface_paths

        else:
            raise FileNotFoundError(
                "Unrecognized format of surface file. Please provide either a .mat model or a .json config dict."
            )
    else:
        raise FileNotFoundError(
            "No surface file found. Please provide either a .mat model or a .json config dict."
        )


def _validate_config(config: dict) -> dict:
    """Validate the assembled config dict with Pydantic (raising early if
    invalid), which fills unset fields from the base configs, and return the
    complete config as a JSON-ready dict for writing to disk.
    """
    validated = Config.model_validate(config)
    validated.get_config_errors()
    return validated.model_dump(mode="json")


def build_config(
    paths: Pathnames,
    h2o_lut_grid: np.array = None,
    elevation_lut_grid: np.array = None,
    to_sensor_zenith_lut_grid: np.array = None,
    to_sun_zenith_lut_grid: np.array = None,
    relative_azimuth_lut_grid: np.array = None,
    co2_lut_grid: np.array = None,
    aerosol_lut_grid: np.array = None,
    aerosol_model_file: str = None,
    aerosol_state_vector: dict = None,
    use_superpixels: bool = True,
    n_cores: int = -1,
    surface_category="multicomponent_surface",
    emulator_base: str = None,
    uncorrelated_radiometric_uncertainty: float = 0.0,
    multiple_restarts: bool = False,
    segmentation_size=400,
    pressure_elevation: bool = False,
    debug: bool = False,
    inversion_windows=[[350.0, 1360.0], [1410, 1800.0], [1970.0, 2500.0]],
    prebuilt_lut_path: str = None,
    multipart_transmittance: bool = False,
    surface_mapping: dict = None,
    retrieve_co2: bool = False,
    presolve: bool = False,
    terrain_style: str = "flat",
    max_slope: float = 20.0,
    pixel_heuristic_priors: list[str] = [],
    use_background_rfl: bool = False,
    elevation_km: float = 0.0,
    libradtran_band_model: str = None,
) -> None:
    """Write an isofit config file for the main solve, using the specified pathnames and all given info

    Args:
        paths:                                object containing references to all relevant file locations
        h2o_lut_grid:                         the water vapor look up table grid isofit should use for this solve
        elevation_lut_grid:                   the ground elevation look up table grid isofit should use for this solve
        to_sensor_zenith_lut_grid:            the to-sensor zenith angle look up table grid isofit should use for this
                                              solve
        to_sun_zenith_lut_grid:               the to-sun zenith angle look up table grid isofit should use for this
                                              solve
        relative_azimuth_lut_grid:            the relative to-sun azimuth angle look up table grid isofit should use for
                                              this solve
        co2_lut_grid:                         CO2 look up table grid
        aerosol_lut_grid:                      aerosol look up table grid
        aerosol_model_file:                   aerosol model file path
        aerosol_state_vector:                 aerosol state vector info
        use_superpixels:                      flag whether or not to use superpixels for the solution
        n_cores:                              the number of cores to use during processing
        surface_category:                     type of surface to use
        emulator_base:                        the basename of the emulator, if used
        uncorrelated_radiometric_uncertainty: uncorrelated radiometric uncertainty parameter for isofit
        multiple_restarts:                    if true, use multiple restarts
        segmentation_size:                    image segmentation size if empirical line is used
        pressure_elevation:                   if true, retrieve pressure elevation
        debug:                                if true, run ISOFIT in debug mode
        multipart_transmittance:              flag to indicate whether a 4-component transmittance model is to be used
        surface_mapping:                      optional object to pass mapping between surface class and surface model
        retrieve_co2:                         flag to include CO2 in lut and retrieval
        presolve:                             set this up as a presolve configuration
        terrain_style:                        style of terrain to use in the forward model - options are 'flat', 'dem', 'solved'
        max_slope:                            maximum terrain slope, used to inform minimum cos_i if terrain_style is not flat
        use_background_rfl:                   flag to determine which surface derivatives to use in OE
        elevation_km:                         determined mean elevation in km for image used for AOT priors
        libradtran_band_model:                overrides the default band model in libradtran config
    """

    if use_superpixels:
        rdn_input_path = paths.rdn_subs_path
        loc_input_path = paths.loc_subs_path
        obs_input_path = paths.obs_subs_path
        svf_input_path = paths.svf_subs_path

        if presolve:
            state_output_path = paths.h2o_subs_path
            posterior_output_path = None
            rfl_output_path = None
            bgrfl_input_path = None

        else:
            state_output_path = paths.state_subs_path
            posterior_output_path = paths.uncert_subs_path
            rfl_output_path = paths.rfl_subs_path
            bgrfl_input_path = paths.bgrfl_subs_path

    else:
        rdn_input_path = paths.radiance_working_path
        loc_input_path = paths.loc_working_path
        obs_input_path = paths.obs_working_path
        svf_input_path = paths.svf_working_path

        if presolve:
            state_output_path = paths.h2o_working_path
            posterior_output_path = None
            rfl_output_path = None
            bgrfl_input_path = None
        else:
            state_output_path = paths.state_working_path
            posterior_output_path = paths.uncert_working_path
            rfl_output_path = paths.rfl_working_path
            bgrfl_input_path = paths.bgrfl_working_path

    input_config = make_input_config(
        rdn_input_path=rdn_input_path,
        loc_input_path=loc_input_path,
        obs_input_path=obs_input_path,
        svf_input_path=svf_input_path,
        rdn_factors_path=paths.rdn_factors_path,
        bgrfl_path=bgrfl_input_path,
    )
    output_config = make_output_config(
        state_output_path=state_output_path,
        posterior_output_path=posterior_output_path,
        rfl_output_path=rfl_output_path,
    )

    config = {
        "forward_model": {
            "instrument": make_instrument_config(
                wavelength_path=paths.wavelength_path,
                input_channelized_uncertainty_path=paths.input_channelized_uncertainty_path,
                channelized_uncertainty_working_path=paths.channelized_uncertainty_working_path,
                eof_path=paths.eof_path,
                eof_working_path=paths.eof_working_path,
                noise_path=paths.noise_path,
                segmentation_size=segmentation_size,
                use_superpixels=use_superpixels,
                uncorrelated_radiometric_uncertainty=uncorrelated_radiometric_uncertainty,
                dn_uncertainty_file=paths.dn_uncertainty_file,
            ),
            "atmosphere": make_atmosphere_config(
                lut_directory=(
                    paths.lut_h2o_directory if presolve else paths.full_lut_directory
                ),
                modtran_template_path=(
                    paths.h2o_template_path if presolve else paths.modtran_template_path
                ),
                aerosol_tpl_path=paths.aerosol_tpl_path,
                earth_sun_distance_path=paths.earth_sun_distance_path,
                irradiance_file=paths.irradiance_file,
                sixs_path=paths.sixs_path,
                modtran_path=paths.modtran_path,
                h2o_lut_grid=h2o_lut_grid,
                aerosol_lut_grid=aerosol_lut_grid,
                aerosol_model_file=aerosol_model_file,
                aerosol_state_vector=aerosol_state_vector,
                co2_lut_grid=co2_lut_grid,
                elevation_lut_grid=elevation_lut_grid,
                emulator_base=emulator_base,
                multipart_transmittance=multipart_transmittance,
                prebuilt_lut_path=prebuilt_lut_path,
                presolve=presolve,
                pressure_elevation=pressure_elevation,
                retrieve_co2=retrieve_co2,
                heuristic_h2o_prior="H2O" in pixel_heuristic_priors,
                heuristic_aeronet_prior="AOT" in pixel_heuristic_priors,
                relative_azimuth_lut_grid=relative_azimuth_lut_grid,
                to_sensor_zenith_lut_grid=to_sensor_zenith_lut_grid,
                to_sun_zenith_lut_grid=to_sun_zenith_lut_grid,
                elevation_km=elevation_km,
                libradtran_band_model=libradtran_band_model,
            ),
            "surface": make_surface_config(
                surface_class_working_path=paths.surface_class_working_path,
                surface_class_subs_path=paths.surface_class_subs_path,
                surface_working_paths=paths.surface_working_paths,
                surface_category=surface_category,
                use_superpixels=use_superpixels,
                terrain_style=terrain_style,
                max_slope=max_slope,
                use_background_rfl=use_background_rfl,
            ),
        },
        "implementation": make_implementation_config(
            ray_temp_dir=paths.ray_temp_dir,
            inversion_windows=inversion_windows,
            n_cores=n_cores,
            debug=debug,
            pixel_heuristic_priors=(
                [p for p in pixel_heuristic_priors if p not in {"AOT", "SUN_GLINT"}]
                if presolve
                else pixel_heuristic_priors
            ),
        ),
        "input": input_config,
        "output": output_config,
    }

    if paths.input_model_discrepancy_path is not None:
        config["forward_model"][
            "model_discrepancy_file"
        ] = paths.model_discrepancy_working_path

    config = _validate_config(config)

    # write main config file
    with open(paths.isofit_full_config_path, "w") as fout:
        fout.write(json.dumps(config, cls=SerialEncoder, indent=4, sort_keys=True))

    # Create a template version of the config
    if presolve:
        outfile = paths.h2o_config_path
    else:
        outfile = paths.isofit_full_config_path

    with open(outfile, "w") as fout:
        fout.write(json.dumps(config, cls=SerialEncoder, indent=4, sort_keys=True))
    env.toTemplate(outfile, working_directory=paths.working_directory)

    return config


def get_aerosol_initial_value(range_min: float, range_max: float) -> float:
    """Calculate the initial/interpolation value for aerosol parameters.
    Somewhat arbitrary, but puts the starting value away from the lower bound,
    but still low (assuming clear sky).

    Args:
        range_min: minimum value of the aerosol parameter range
        range_max: maximum value of the aerosol parameter range

    Returns:
        float: the initial/interpolation value (min + 10% of range)
    """
    return (range_max - range_min) / 10.0 + range_min


def get_lut_subset(vals):
    """Populate lut_subset for the appropriate style of subsetting

    Args:
        vals: the values to use for subsetting (list, array, or dict)

    Returns:
        dict with either {"interp": value} for single values or
        {"gte": min, "lte": max} for ranges, or None
    """
    if isinstance(vals, dict):
        # Already formatted, return as-is
        return vals

    if vals is not None and len(vals) == 1:
        return {"interp": vals[0]}
    elif vals is not None and len(vals) > 1:
        return {"gte": vals[0], "lte": vals[-1]}
    else:
        return None


def write_modtran_template(
    atmosphere_type: str,
    fid: str,
    altitude_km: float,
    dayofyear: int,
    to_sensor_azimuth: float,
    to_sensor_zenith: float,
    to_sun_zenith: float,
    relative_azimuth: float,
    gmtime: float,
    elevation_km: float,
    output_file: str,
    ihaze_type: str = "AER_RURAL",
):
    """Write a MODTRAN template file for use by isofit look up tables

    Args:
        atmosphere_type:   label for the type of atmospheric profile to use in modtran
        fid:               flight line id (name)
        altitude_km:       altitude of the sensor in km
        dayofyear:         the current day of the given year
        to_sensor_azimuth: azimuth view angle to the sensor, in degrees
        to_sensor_zenith:  sensor/observer zenith angle, in degrees
        to_sun_zenith:     final altitude solar zenith angle (0→180°)
        relative_azimuth:  final altitude relative solar azimuth (0→360°)
        gmtime:            greenwich mean time
        elevation_km:      elevation of the land surface in km
        output_file:       location to write the modtran template file to
        ihaze_type:        type of extinction and default meteorological range for the boundary-layer aerosol model
    """
    # make modtran configuration
    output_template = {
        "MODTRAN": [
            {
                "MODTRANINPUT": {
                    "NAME": fid,
                    "DESCRIPTION": "",
                    "CASE": 0,
                    "RTOPTIONS": {
                        "MODTRN": "RT_CORRK_FAST",
                        "LYMOLC": False,
                        "T_BEST": False,
                        "IEMSCT": "RT_SOLAR_AND_THERMAL",
                        "IMULT": "RT_DISORT",
                        "DISALB": False,
                        "NSTR": 8,  # NOTE 8 vs 16 delta(m) effect is reduced when using 2-albedo method
                        "SOLCON": 0.0,
                    },
                    "ATMOSPHERE": {
                        "MODEL": atmosphere_type,
                        "M1": atmosphere_type,
                        "M2": atmosphere_type,
                        "M3": atmosphere_type,
                        "M4": atmosphere_type,
                        "M5": atmosphere_type,
                        "M6": atmosphere_type,
                        "CO2MX": 420.0,
                        "H2OSTR": 1.0,
                        "H2OUNIT": "g",
                        "O3STR": 0.3,
                        "O3UNIT": "a",
                    },
                    "AEROSOLS": {"IHAZE": ihaze_type},
                    "GEOMETRY": {
                        "ITYPE": 3,
                        "H1ALT": altitude_km,
                        "IDAY": dayofyear,
                        "IPARM": 12,
                        "PARM1": relative_azimuth,
                        "PARM2": to_sun_zenith,
                        "TRUEAZ": to_sensor_azimuth,
                        "OBSZEN": 180 - to_sensor_zenith,  # MODTRAN convention
                        "GMTIME": gmtime,
                    },
                    "SURFACE": {
                        "GNDALT": elevation_km,
                        "NSURF": 1,
                        "SALBFL": "",
                        "SURFTYPE": "REFL_CONSTANT",
                        "SURREF": 0.0,
                    },
                    "SPECTRAL": {
                        "V1": 340.0,
                        "V2": 2520.0,
                        "DV": 0.1,
                        "FWHM": 0.1,
                        "YFLAG": "R",
                        "XFLAG": "N",
                        "FLAGS": "NT A   ",
                        "BMNAME": "p1_2013",
                    },
                    "FILEOPTIONS": {
                        "NOPRNT": 2,
                        "NOFILE": "FC_TAPE6ONLY",
                        "CSVPRNT": f"{fid}.csv",
                    },
                }
            }
        ]
    }

    # write modtran_template
    with open(output_file, "w") as fout:
        fout.write(
            json.dumps(output_template, cls=SerialEncoder, indent=4, sort_keys=True)
        )


def load_climatology(
    config_path: str,
    latitude: float,
    longitude: float,
    acquisition_datetime: datetime,
    lut_params: LUTConfig,
    elevation_km: float = 0.0,
    heuristic_aeronet_prior: bool = False,
):
    """Load climatology data, based on location and configuration

    Args:
        config_path: path to the base configuration directory for isofit
        latitude: latitude to set for the segment (mean of acquisition suggested)
        longitude: latitude to set for the segment (mean of acquisition suggested)
        acquisition_datetime: datetime to use for the segment( mean of acquisition suggested)
        lut_params: parameters to use to define lut grid
        elevation_km: determined mean elevation in km for image used for AOT priors
        heuristic_aeronet_prior: define prior mean and sigma for AOT 550 as a function of aeronet climatology

    :Returns
        tuple containing:
            aerosol_state_vector - A dictionary that defines the aerosol state vectors for isofit
            aerosol_lut_grid - A dictionary of the aerosol lookup table (lut) grid to be explored
            aerosol_model_path - A path to the location of the aerosol model to use with MODTRAN.

    """

    aerosol_model_path = str(env.path("data", "aerosol_model.txt"))
    aerosol_state_vector = {}
    aerosol_lut_grid = {}
    aerosol_lut_ranges = [
        lut_params.aerosol_0_range,
        lut_params.aerosol_1_range,
        lut_params.aerosol_2_range,
    ]
    aerosol_lut_spacing = [
        lut_params.aerosol_0_spacing,
        lut_params.aerosol_1_spacing,
        lut_params.aerosol_2_spacing,
    ]
    aerosol_lut_spacing_mins = [
        lut_params.aerosol_0_spacing_min,
        lut_params.aerosol_1_spacing_min,
        lut_params.aerosol_2_spacing_min,
    ]

    for _a, alr in enumerate(aerosol_lut_ranges):
        aerosol_lut = lut_params.get_grid(
            alr[0], alr[1], aerosol_lut_spacing[_a], aerosol_lut_spacing_mins[_a]
        )

        if aerosol_lut is not None:
            if heuristic_aeronet_prior:
                init_value, prior_sigma = aeronet_model(
                    elevation_km=elevation_km, aot_min=alr[0], aot_max=alr[1]
                )
            else:
                init_value = get_aerosol_initial_value(alr[0], alr[1])
                prior_sigma = 0.10

            aerosol_state_vector["AERFRAC_{}".format(_a)] = {
                "bounds": [float(alr[0]), float(alr[1])],
                "scale": 1,
                "init": float(init_value),
                "prior_sigma": float(prior_sigma),
                "prior_mean": float(init_value),
            }

            aerosol_lut_grid["AERFRAC_{}".format(_a)] = aerosol_lut.tolist()

    aot_550_lut = lut_params.get_grid(
        lut_params.aot_550_range[0],
        lut_params.aot_550_range[1],
        lut_params.aot_550_spacing,
        lut_params.aot_550_spacing_min,
    )

    if aot_550_lut is not None:
        aerosol_lut_grid["AOT550"] = aot_550_lut.tolist()
        alr = [aerosol_lut_grid["AOT550"][0], aerosol_lut_grid["AOT550"][-1]]
        if heuristic_aeronet_prior:
            init_value, prior_sigma = aeronet_model(
                elevation_km=elevation_km, aot_min=alr[0], aot_max=alr[1]
            )
        else:
            init_value = get_aerosol_initial_value(alr[0], alr[1])
            prior_sigma = 0.10
        aerosol_state_vector["AOT550"] = {
            "bounds": [float(alr[0]), float(alr[1])],
            "scale": 1,
            "init": float(init_value),
            "prior_sigma": float(prior_sigma),
            "prior_mean": float(init_value),
        }

    logging.info("Loading Climatology")
    # If a configuration path has been provided, use it to get relevant info
    if config_path is not None:
        month = acquisition_datetime.timetuple().tm_mon
        year = acquisition_datetime.timetuple().tm_year

        with open(config_path, "r") as fin:
            for case in json.load(fin)["cases"]:
                match = True
                logging.info("matching", latitude, longitude, month, year)

                for criterion, interval in case["criteria"].items():
                    logging.info(criterion, interval, "...")

                    if criterion == "latitude":
                        if latitude < interval[0] or latitude > interval[1]:
                            match = False

                    if criterion == "longitude":
                        if longitude < interval[0] or longitude > interval[1]:
                            match = False

                    if criterion == "month":
                        if month < interval[0] or month > interval[1]:
                            match = False

                    if criterion == "year":
                        if year < interval[0] or year > interval[1]:
                            match = False

                if match:
                    aerosol_state_vector = case["aerosol_state_vector"]
                    aerosol_lut_grid = case["aerosol_lut_grid"]
                    aerosol_model_path = case["aerosol_mdl_path"]
                    break

    logging.info(
        "Climatology Loaded.  Aerosol State Vector:\n{}\nAerosol LUT Grid:\n{}\nAerosol"
        " model path:{}".format(
            aerosol_state_vector, aerosol_lut_grid, aerosol_model_path
        )
    )

    return aerosol_state_vector, aerosol_lut_grid, aerosol_model_path


def get_metadata_from_obs(
    obs_file: str,
    lut_params: LUTConfig,
    trim_lines: int = 5,
    max_flight_duration_h: int = 8,
    nodata_value: float = -9999,
) -> (List, bool, float, float, float, np.array, List, List):
    """Get metadata needed for complete runs from the observation file
    (bands: path length, to-sensor azimuth, to-sensor zenith, to-sun azimuth,
    to-sun zenith, phase, slope, aspect, cosine i, UTC time).

    Args:
        obs_file:              file name to pull data from
        lut_params:            parameters to use to define lut grid
        trim_lines:            number of lines to ignore at beginning and end of file (good if lines contain values
                               that are erroneous but not nodata
        max_flight_duration_h: maximum length of the current acquisition, used to check if we've lapped a UTC day
        nodata_value:          value to ignore from location file

    :Returns:
        tuple containing:
            h_m_s - list of the mean-time hour, minute, and second within the line
            increment_day - indicator of whether the UTC day has been changed since the beginning of the line time
            mean_path_km - mean distance between sensor and ground in km for good data
            mean_to_sensor_azimuth - mean to-sensor azimuth for good data
            mean_to_sensor_zenith - mean to-sensor zenith for good data
            mean_to_sun_azimuth - mean to-sun-azimuth for good data
            mean_to_sun_zenith - mean to-sun zenith for good data
            mean_relative_azimuth - mean relative to-sun azimuth for good data
            valid - boolean array indicating which pixels were NOT nodata
            to_sensor_zenith_lut_grid - the to-sensor zenith look up table grid for good data
            to_sun_zenith_lut_grid - the to-sun zenith look up table grid for good data
            relative_azimuth_lut_grid - the relative to-sun azimuth look up table grid for good data
    """
    obs_dataset = envi.open(envi_header(obs_file), obs_file)
    obs = obs_dataset.open_memmap(interleave="bip", writable=False)
    valid = np.logical_not(np.any(np.isclose(obs, nodata_value), axis=2))

    path_km = units.m_to_km(obs[:, :, 0])
    to_sensor_azimuth = obs[:, :, 1]
    to_sensor_zenith = obs[:, :, 2]
    to_sun_azimuth = obs[:, :, 3]
    to_sun_zenith = obs[:, :, 4]
    time = obs[:, :, 9].copy()

    # calculate relative to-sun azimuth
    delta_phi = np.abs(to_sun_azimuth - to_sensor_azimuth)
    relative_azimuth = np.minimum(delta_phi, 360 - delta_phi)

    use_trim = trim_lines != 0 and valid.shape[0] > trim_lines * 2
    if use_trim:
        actual_valid = valid.copy()
        valid[:trim_lines, :] = False
        valid[-trim_lines:, :] = False

    mean_path_km = np.mean(path_km[valid])
    del path_km

    mean_to_sensor_azimuth = np.mean(to_sensor_azimuth[valid]) % 360
    mean_to_sun_azimuth = np.mean(to_sun_azimuth[valid]) % 360
    mean_to_sensor_zenith = np.mean(to_sensor_zenith[valid])
    mean_to_sun_zenith = np.mean(to_sun_zenith[valid])
    mean_relative_azimuth = np.mean(relative_azimuth[valid])

    # geom_margin = EPS * 2.0
    to_sensor_zenith_lut_grid = lut_params.get_grid_with_data(
        to_sensor_zenith[valid],
        lut_params.to_sensor_zenith_spacing,
        lut_params.to_sensor_zenith_spacing_min,
    )

    if to_sensor_zenith_lut_grid is not None:
        to_sensor_zenith_lut_grid = np.sort(to_sensor_zenith_lut_grid)

    to_sun_zenith_lut_grid = lut_params.get_grid_with_data(
        to_sun_zenith[valid],
        lut_params.to_sun_zenith_spacing,
        lut_params.to_sun_zenith_spacing_min,
    )

    if to_sun_zenith_lut_grid is not None:
        to_sun_zenith_lut_grid = np.sort(to_sun_zenith_lut_grid)

    relative_azimuth_lut_grid = lut_params.get_grid_with_data(
        relative_azimuth[valid],
        lut_params.relative_azimuth_spacing,
        lut_params.relative_azimuth_spacing_min,
    )

    if relative_azimuth_lut_grid is not None:
        relative_azimuth_lut_grid = np.sort(
            np.array([x % 360 for x in relative_azimuth_lut_grid])
        )

    del to_sensor_azimuth
    del to_sensor_zenith
    del to_sun_azimuth
    del to_sun_zenith
    del relative_azimuth

    # Make time calculations
    if np.any((time[valid] < 0) | (time[valid] >= 24)):
        raise ValueError(
            f"Bad UTC time value(s) detected in obs input file: ({obs_file}). "
            f"Times must be within [0-24). Min: {np.min(time[valid])}, Max: {np.max(time[valid])}"
        )

    mean_time = np.mean(time[valid])
    min_time = np.min(time[valid])
    max_time = np.max(time[valid])

    increment_day = False
    # UTC day crossover corner case
    if max_time > 24 - max_flight_duration_h and min_time < max_flight_duration_h:
        time[np.logical_and(time < max_flight_duration_h, valid)] += 24
        mean_time = np.mean(time[valid])

        # This means the majority of the line was really in the next UTC day,
        # increment the line accordingly
        if mean_time > 24:
            mean_time -= 24
            increment_day = True

    # Calculate hour, minute, second
    h_m_s = [np.floor(mean_time)]
    h_m_s.append(np.floor((mean_time - h_m_s[-1]) * 60))
    h_m_s.append(np.floor((mean_time - h_m_s[-2] - h_m_s[-1] / 60.0) * 3600))

    if use_trim:
        valid = actual_valid

    return (
        h_m_s,
        increment_day,
        mean_path_km,
        mean_to_sensor_azimuth,
        mean_to_sensor_zenith,
        mean_to_sun_azimuth,
        mean_to_sun_zenith,
        mean_relative_azimuth,
        valid,
        to_sensor_zenith_lut_grid,
        to_sun_zenith_lut_grid,
        relative_azimuth_lut_grid,
    )


def get_metadata_from_loc(
    loc_file: str,
    lut_params: LUTConfig,
    trim_lines: int = 5,
    nodata_value: float = -9999,
    pressure_elevation: bool = False,
) -> (float, float, float, np.array):
    """Get metadata needed for complete runs from the location file (bands long, lat, elev).

    Args:
        loc_file: file name to pull data from
        lut_params: parameters to use to define lut grid
        trim_lines: number of lines to ignore at beginning and end of file (good if lines contain values that are
                    erroneous but not nodata
        nodata_value: value to ignore from location file
        pressure_elevation: retrieve pressure elevation (requires expanded ranges)

    :Returns:
        tuple containing:
            mean_latitude - mean latitude of good values from the location file
            mean_longitude - mean latitude of good values from the location file
            mean_elevation_km - mean ground estimate of good values from the location file
            elevation_lut_grid - the elevation look up table, based on globals and values from location file
    """

    loc_dataset = envi.open(envi_header(loc_file), loc_file)
    loc_data = loc_dataset.open_memmap(interleave="bsq", writable=False)
    valid = np.logical_not(np.any(loc_data == nodata_value, axis=0))

    use_trim = trim_lines != 0 and valid.shape[0] > trim_lines * 2
    if use_trim:
        valid[:trim_lines, :] = False
        valid[-trim_lines:, :] = False

    # Grab zensor position and orientation information
    mean_latitude = np.mean(loc_data[1, valid].flatten())
    mean_longitude = np.mean(-1 * loc_data[0, valid].flatten())
    mean_elevation_km = max(units.m_to_km(np.mean(loc_data[2, valid])), 0)

    # make elevation grid
    min_elev = units.m_to_km(np.min(loc_data[2, valid]))
    max_elev = units.m_to_km(np.max(loc_data[2, valid]))
    if pressure_elevation:
        min_elev = max(min_elev - 2, 0)
        max_elev += 2
    elevation_lut_grid = lut_params.get_grid(
        min_elev,
        max_elev,
        lut_params.elevation_spacing,
        lut_params.elevation_spacing_min,
    )

    return mean_latitude, mean_longitude, mean_elevation_km, elevation_lut_grid


def parse_datestr(fid: str, datestr: str) -> datetime:
    """Parse a datetime from the start of a flightline ID using a strptime format.

    Args:
        fid:     flightline ID, e.g. "CHEESEHEAD20190830-26_tile08"
        datestr: strptime format matching the start of the fid, e.g. "CHEESEHEAD%Y%m%d"

    Returns:
        datetime parsed from the longest leading portion of fid that matches datestr
    """
    for end in range(len(fid), 0, -1):
        try:
            return datetime.strptime(fid[:end], datestr)
        except ValueError:
            continue
    raise ValueError(
        f'Flightline ID "{fid}" does not start with a date matching datestr "{datestr}"'
    )


def get_sensor_metadata_from_fid(sensor: str, fid: str, datestr: str = None):
    inversion_window_update = []
    if sensor == "ang":
        # parse flightline ID (AVIRIS-NG assumptions)
        dt = datetime.strptime(fid[3:], "%Y%m%dt%H%M%S")
    elif sensor == "av3":
        # parse flightline ID (AVIRIS-3 assumptions)
        dt = datetime.strptime(fid[3:], "%Y%m%dt%H%M%S")
        inversion_window_update = [[380.0, 1350.0], [1435, 1800.0], [1970.0, 2500.0]]
    elif sensor == "av4":
        # parse flightline ID (AVIRIS-4 assumptions)
        date = fid[5:11]
        time = fid[-11:-5]
        dt = str(date) + str(time)
        dt = datetime.strptime(dt, "%y%m%d%H%M%S")
    elif sensor == "av5":
        # parse flightline ID (AVIRIS-5 assumptions)
        dt = datetime.strptime(fid[3:], "%Y%m%dt%H%M%S")
    elif sensor == "avcl":
        # parse flightline ID (AVIRIS-Classic assumptions)
        dt = datetime.strptime("20{}t000000".format(fid[1:7]), "%Y%m%dt%H%M%S")
    elif sensor == "emit":
        # parse flightline ID (EMIT assumptions)
        dt = datetime.strptime(fid[:19], "emit%Y%m%dt%H%M%S")
        inversion_window_update = [[350.0, 1325.0], [1435, 1800.0], [1965.0, 2500.0]]
    elif sensor == "enmap":
        # parse flightline ID (EnMAP assumptions)
        dt = datetime.strptime(fid[:15], "%Y%m%dt%H%M%S")
    elif sensor == "hyp":
        # parse flightline ID (Hyperion assumptions)
        dt = datetime.strptime(fid[10:17], "%Y%j")
    elif sensor == "neon":
        # parse flightline ID (NEON assumptions)
        dt = datetime.strptime(fid, "NIS01_%Y%m%d_%H%M%S")
    elif sensor == "prism":
        # parse flightline ID (PRISM assumptions)
        dt = datetime.strptime(fid[3:], "%Y%m%dt%H%M%S")
    elif sensor == "prisma":
        # parse flightline ID (PRISMA assumptions)
        dt = datetime.strptime(fid, "%Y%m%d%H%M%S")
    elif sensor == "gao":
        # parse flightline ID (GAO/CAO assumptions)
        dt = datetime.strptime(fid[3:-5], "%Y%m%dt%H%M%S")
    elif sensor == "oci":
        # parse flightline ID (PACE OCI assumptions)
        dt = datetime.strptime(fid[9:24], "%Y%m%dT%H%M%S")
    elif sensor == "tanager":
        # parse flightline ID (Tanager assumptions)
        dt = datetime.strptime(fid[:15], "%Y%m%d_%H%M%S")
    elif sensor == "custom" or sensor[:2] == "NA":
        # Custom sensors: parse the fid with datestr
        if datestr is not None:
            dt = parse_datestr(fid, datestr)
        else:
            raise ValueError('datestr is required for the "NA/custom" sensor')
    else:
        raise ValueError(
            "Datetime object could not be obtained. Please check file name of input"
            " data."
        )
    return dt, inversion_window_update


def get_wavelengths(
    envi_file: str, wavelength_path: str = None
) -> (np.array, np.array):
    """Get wavelengths and FWHM from the header of an ENVI file

    Args:
        envi_file: path to the ENVI file to read wavelengths from
        wavelength_path: optional path to a file containing wavelengths and FWHM

    Returns:
        tuple containing:
            wl - array of wavelengths in nm
            fwhm - array of full width at half maximum in nm
    """

    # get radiance file, wavelengths, fwhm
    radiance_dataset = envi.open(envi_header(envi_file))
    wl_ds = np.array([float(w) for w in radiance_dataset.metadata["wavelength"]])
    if wavelength_path:
        if os.path.isfile(wavelength_path):
            chn, wl, fwhm = np.loadtxt(wavelength_path).T
            if len(chn) != len(wl_ds):
                raise ValueError(
                    "Number of channels in wavelength file do not match"
                    " wavelengths in radiance cube. Please adjust your wavelength file."
                )
        else:
            pass
    else:
        logging.info(
            "No wavelength file provided. Obtaining wavelength grid from ENVI header of radiance cube."
        )
        wl = wl_ds
        if "fwhm" in radiance_dataset.metadata:
            fwhm = np.array([float(f) for f in radiance_dataset.metadata["fwhm"]])
        elif "FWHM" in radiance_dataset.metadata:
            fwhm = np.array([float(f) for f in radiance_dataset.metadata["FWHM"]])
        else:
            fwhm = np.ones(wl.shape) * (wl[1] - wl[0])

    # Close out radiance dataset to avoid potential confusion
    del radiance_dataset

    # Convert to microns if needed
    if wl[0] > 100:
        logging.info("Wavelength units of nm inferred...converting to microns")
        wl = units.nm_to_micron(wl)
        fwhm = units.nm_to_micron(fwhm)

    return wl, fwhm


def write_wavelength_file(filename, wl, fwhm):
    """Write a wavelength file in isofit-expected format
    Units can be either nm or microns, but should be the same

    Args:
        filename: path to the file to write
        wl: array of wavelengths
        fwhm: array of full width at half maximum

    Returns:
        None
    """
    # write wavelength file
    wl_data = np.concatenate(
        [np.arange(len(wl))[:, np.newaxis], wl[:, np.newaxis], fwhm[:, np.newaxis]],
        axis=1,
    )
    np.savetxt(filename, wl_data, delimiter=" ")


def make_atmosphere_config(
    lut_directory: str,
    modtran_template_path: str,
    aerosol_tpl_path: str = None,
    earth_sun_distance_path: str = None,
    irradiance_file: str = None,
    sixs_path: str = None,
    modtran_path: str = None,
    h2o_lut_grid: np.array = None,
    aerosol_lut_grid: np.array = None,
    aerosol_model_file: str = None,
    aerosol_state_vector: dict = None,
    co2_lut_grid: np.array = None,
    elevation_lut_grid: np.array = None,
    emulator_base: str = None,
    multipart_transmittance: bool = False,
    prebuilt_lut_path: str = None,
    presolve: bool = False,
    pressure_elevation: bool = False,
    retrieve_co2: bool = False,
    heuristic_h2o_prior: bool = False,
    heuristic_aeronet_prior: bool = False,
    per_pixel_heuristic_prior: bool = False,
    relative_azimuth_lut_grid: np.array = None,
    to_sensor_zenith_lut_grid: np.array = None,
    to_sun_zenith_lut_grid: np.array = None,
    elevation_km: float = 0.0,
    libradtran_band_model: str = None,
    unknowns: dict = {},
    wavelength_file: str = None,
    **kwargs,
):
    avc = np.sum(
        [
            x is not None
            for x in [aerosol_lut_grid, aerosol_model_file, aerosol_state_vector]
        ]
    )

    if avc >= 1 and avc != 3:
        raise ValueError(
            "To use aerosol in LUT, need lut_grid, model_path, and state_vector"
        )

    lut_dir = lut_directory
    lut_path = (
        join(lut_dir, "lut.zarr")
        if prebuilt_lut_path is None
        else abspath(prebuilt_lut_path)
    )

    if emulator_base is not None:
        if emulator_base.endswith(".jld2"):
            engine_name = "kernelflows"
        else:
            engine_name = "srtmnet"
    elif modtran_path is not None:
        if "libradtran" in modtran_path.lower():
            engine_name = "libradtran"
        else:
            engine_name = "modtran"
    # NOTE because modtran_path is always defined via MODTRAN_DIR
    # this should not be reached; however, it's safe to keep for testing.
    else:
        engine_name = "srtmnet"

    # Engine-level fields are nested under "engine" (a discriminated union keyed
    # on "name"); atmosphere-level fields (sim_path, lut_path, multipart, ...)
    # live at the top level of the atmosphere config.
    atmosphere_config = {
        "engine": {"name": engine_name, "template_file": modtran_template_path},
        "sim_path": lut_dir,
        "lut_path": lut_path,
        "multipart_transmittance": multipart_transmittance,
        "statevector": {},
        "lut_grid": {},
        # Previously configured an H2O_ABSCO, but a value effectively turns off
        # the uncertainty quantification:
        # "unknowns": {"H2O_ABSCO": 0.0},
        # We now inherit from the kwargs. Could be hooked up to apply_oe in
        # the future.
        "unknowns": unknowns,
    }

    # aerosol_template_file/earth_sun_distance_file only exist on the
    # modtran/sixs engine schemas; srtmnet and kernelflows reject unknown keys.
    if engine_name in ("modtran", "sixs"):
        atmosphere_config["engine"]["aerosol_template_file"] = aerosol_tpl_path

    atmosphere_rte = {}
    if emulator_base is not None:
        atmosphere_rte["emulator_file"] = abspath(emulator_base)
        if engine_name == "sixs":
            atmosphere_rte["earth_sun_distance_file"] = earth_sun_distance_path
        atmosphere_config["irradiance_file"] = irradiance_file
        # sixs_dir/emulator_aux_file only exist on the srtmnet engine schema;
        # kernelflows rejects unknown keys
        if engine_name == "srtmnet":
            # The 6S install used for the surrogate simulations, not the
            # sRTMnet ``base_dir``
            atmosphere_rte["sixs_dir"] = sixs_path
            if multipart_transmittance:
                atmosphere_rte["emulator_aux_file"] = abspath(emulator_base)
            else:
                atmosphere_rte["emulator_aux_file"] = abspath(
                    os.path.splitext(emulator_base)[0] + "_aux.npz"
                )
    else:
        atmosphere_rte["base_dir"] = modtran_path
    atmosphere_config["engine"].update(atmosphere_rte)

    if aerosol_model_file is not None and engine_name in ("modtran", "sixs"):
        atmosphere_config["engine"]["aerosol_model_file"] = aerosol_model_file

    if engine_name == "libradtran":
        atmosphere_config["engine"]["band_model"] = libradtran_band_model

    # First, build the general lut grid
    lut_grid = {
        "H2OSTR": h2o_lut_grid,
        "surface_elevation_km": elevation_lut_grid,
        "observer_zenith": to_sensor_zenith_lut_grid,
        "solar_zenith": to_sun_zenith_lut_grid,
        "relative_azimuth": relative_azimuth_lut_grid,
        "CO2": co2_lut_grid,
    }
    if aerosol_lut_grid is not None:
        lut_grid.update(aerosol_lut_grid)

    to_remove = []
    for gn, gc in lut_grid.items():
        if gc is None or len(gc) == 1:
            to_remove.append(gn)
        else:
            lut_grid[gn] = np.array(gc).tolist()

    # Remove single-value/None dimensions BEFORE reconciliation so
    # to prevent entry in the heuristic (IE, we need to interpolate)
    for tr in np.unique(to_remove):
        lut_grid.pop(tr)

    if emulator_base is not None and os.path.splitext(emulator_base)[1] == ".jld2":
        from isofit.atmosphere.engines.kernel_flows import bounds_check

        # Should only modify H2OSTR and surface_elevation_km
        bounds_check(lut_grid, emulator_base, modify=True)

    lut_subset = {}
    if prebuilt_lut_path is not None:
        prebuilt_dimensions = inspect_lut_dimensions(prebuilt_lut_path)

        # Read MODTRAN template to get scene-wise mean values for interpolation
        template_means = {}
        if modtran_template_path is not None and os.path.exists(modtran_template_path):
            with open(modtran_template_path, "r") as f:
                template = json.load(f)
                if "cases" in template:
                    template = template["cases"][0]
                template = template["MODTRAN"][0]["MODTRANINPUT"]

                # Extract geometry parameters from first case
                geom = template.get("GEOMETRY", {})
                surf = template.get("SURFACE", {})
                atm = template.get("ATMOSPHERE", {})

                # Map MODTRAN parameters to isofit dimension names
                template_means["solar_zenith"] = geom.get("PARM2")
                template_means["observer_zenith"] = (
                    180 - geom.get("OBSZEN") if geom.get("OBSZEN") is not None else None
                )  # Convert from MODTRAN convention
                template_means["relative_azimuth"] = geom.get("PARM1")
                template_means["surface_elevation_km"] = surf.get("GNDALT")
                template_means["CO2"] = atm.get("CO2MX")

                logging.debug(f"Extracted scene means from template: {template_means}")

        # Check for variables in heuristic but not in LUT (fatal error)
        for dim_name, dim_val in lut_grid.items():
            if dim_val is not None and len(dim_val) > 1:
                if dim_name not in prebuilt_dimensions:
                    raise ValueError(
                        f"Variable '{dim_name}' is required by the template heuristic but is not "
                        f"present in the prebuilt LUT at {prebuilt_lut_path}. "
                        f"Available dimensions in LUT: {list(prebuilt_dimensions.keys())}"
                    )

        # Process each dimension in the prebuilt LUT
        for dim_name, lut_grid_points in prebuilt_dimensions.items():
            if dim_name == "wl":
                continue

            vmin, vmax = lut_grid_points.min(), lut_grid_points.max()

            # Dimension in LUT but not in heuristic === interpolate
            if dim_name not in lut_grid or lut_grid[dim_name] is None:
                # Use scene mean from template if available, otherwise fall back to LUT mean or aerosol formula
                if dim_name in template_means and template_means[dim_name] is not None:
                    interp_value = template_means[dim_name]
                    source = "scene mean from template"
                elif dim_name.startswith("AOT") or dim_name.startswith("AERFRAC"):
                    if heuristic_aeronet_prior:
                        interp_value, _ = aeronet_model(
                            elevation_km=elevation_km,
                            aot_min=vmin,
                            aot_max=vmax,
                        )
                    else:
                        interp_value = get_aerosol_initial_value(vmin, vmax)
                    source = "aerosol initial value formula"
                else:
                    interp_value = (vmin + vmax) / 2.0
                    source = "LUT midpoint"

                logging.info(
                    f"Variable '{dim_name}' is present in prebuilt LUT but not "
                    f"in heuristic. Will interpolate to {interp_value:.4f} ({source})"
                )
                lut_subset[dim_name] = {"interp": interp_value}

            # Dimension in both LUT and heuristic === subset
            else:
                heuristic_val = lut_grid[dim_name]

                # Skip if already formatted as a dict
                if isinstance(heuristic_val, dict):
                    lut_subset[dim_name] = (
                        heuristic_val.copy()
                    )  # Copy to avoid shared references
                    continue

                # Get heuristic range
                if (
                    isinstance(heuristic_val, (list, np.ndarray))
                    and len(heuristic_val) > 1
                ):
                    heur_min, heur_max = min(heuristic_val), max(heuristic_val)

                    # Constrain heuristic to LUT bounds
                    constrained_min = max(heur_min, vmin)
                    constrained_max = min(heur_max, vmax)

                    # Find LUT grid points that encompass the constrained range
                    lower_candidates = lut_grid_points[
                        lut_grid_points <= constrained_min
                    ]
                    lower_bound = (
                        lower_candidates.max() if len(lower_candidates) > 0 else vmin
                    )

                    upper_candidates = lut_grid_points[
                        lut_grid_points >= constrained_max
                    ]
                    upper_bound = (
                        upper_candidates.min() if len(upper_candidates) > 0 else vmax
                    )

                    # Get all LUT points in the encompassing range
                    subset_points = lut_grid_points[
                        (lut_grid_points >= lower_bound)
                        & (lut_grid_points <= upper_bound)
                    ]

                    # We hit this for AOT lower bound all the time,
                    # so leaving as a warning for now
                    if heur_min < vmin or heur_max > vmax:
                        logging.warning(
                            f"Variable '{dim_name}' heuristic range [{heur_min:.4f}, {heur_max:.4f}] "
                            f"constrained to LUT range [{vmin:.4f}, {vmax:.4f}]. "
                            f"Reader will use LUT points that encompass [{constrained_min:.4f}, {constrained_max:.4f}]"
                        )

                    # Store all encompassing LUT points in lut_grid
                    lut_grid[dim_name] = subset_points.tolist()
                    # Set gte and lte to the actual LUT grid boundaries (first and last point)
                    logging.info(
                        f"  {dim_name}: Setting lut_grid to {len(subset_points)} LUT points: "
                        f"[{subset_points[0]:.4f}, ..., {subset_points[-1]:.4f}]"
                    )

                    # Convert to Python native floats to avoid numpy reference issues
                    gte_val = float(subset_points[0])
                    lte_val = float(subset_points[-1])

                    lut_subset[dim_name] = {
                        "gte": gte_val,
                        "lte": lte_val,
                        "encompass": True,
                    }
                else:
                    # Single value or no valid range - should interpolate
                    logging.warning(
                        f"Dimension '{dim_name}' in both LUT and heuristic but heuristic has "
                        f"invalid value: {heuristic_val}. Treating as interpolation."
                    )
                    if dim_name.startswith("AOT") or dim_name.startswith("AERFRAC"):
                        if heuristic_aeronet_prior:
                            interp_value, _ = aeronet_model(
                                elevation_km=elevation_km,
                                aot_min=vmin,
                                aot_max=vmax,
                            )
                        else:
                            interp_value = get_aerosol_initial_value(vmin, vmax)
                    else:
                        interp_value = (vmin + vmax) / 2.0
                    lut_subset[dim_name] = {"interp": interp_value}

    atmosphere_config["lut_grid"].update(lut_grid)

    # Set up lut_subset for subsetting
    if prebuilt_lut_path is not None:
        # lut_subset was already built during reconciliation above
        atmosphere_config["lut_subset"] = lut_subset
    else:
        # For new LUTs being built, lut_subset should be None (use all points)
        atmosphere_config["lut_subset"] = {key: None for key in lut_grid.keys()}

    # Now do statevector
    statekeys = ["H2OSTR"]
    statesigmas = [1.0 if per_pixel_heuristic_prior else 100.0]
    statescale = [1]
    if pressure_elevation and presolve is False:
        statekeys.append("surface_elevation_km")
        statesigmas.append(1000.0)
        statescale.append(100)
    if retrieve_co2 and presolve is False:
        statekeys.append("CO2")
        statesigmas.append(100.0)
        statescale.append(10)

    for key, sigma, scale in zip(statekeys, statesigmas, statescale):
        if key in lut_grid:
            grid = (
                lut_grid[key]
                if isinstance(lut_grid[key], list)
                else list(lut_grid[key].values())
            )
            atmosphere_config["statevector"][key] = {
                "bounds": [grid[0], grid[-1]],
                "scale": scale,
                "init": (grid[0] + grid[-1]) / 2.0,
                "prior_sigma": sigma,
                "prior_mean": (grid[0] + grid[-1]) / 2.0,
            }

    if aerosol_state_vector is not None and presolve is False:
        atmosphere_config["statevector"].update(aerosol_state_vector)

    # Atmosphere RT engine should know about our whole LUT grid and all of our statevectors, so copy them in
    atmosphere_config["statevector_names"] = list(
        atmosphere_config["statevector"].keys()
    )

    # Add atmosphere-specific wavelength file if passed
    if wavelength_file:
        atmosphere_config["wavelength_file"] = wavelength_file

    return atmosphere_config


def make_surface_config(
    surface_class_working_path: str = None,
    surface_class_subs_path: str = None,
    surface_working_paths: dict = None,
    surface_category: str = "multicomponent_surface",
    use_superpixels: bool = False,
    terrain_style: str = "flat",
    max_slope: float = 20.0,
    surface_refractive_index_path: str = None,
    use_background_rfl=False,
    **kwargs,
):
    # Initialize config dict
    surface_config_dict = {
        "multi_surface_flag": False,
    }

    # Check if we are running LUTSurface
    surface_lut_file = None
    if surface_category == "lut_surface":
        surface_lut_file = loadmat(surface_working_paths[surface_category])[
            "surface_lut_file"
        ][0]

    # Check to see if a classification file is being propogated
    # If so, use multisurface
    if surface_class_working_path:
        surface_config_dict["Surfaces"] = {}

        if use_superpixels:
            surface_config_dict["surface_class_file"] = surface_class_subs_path
        else:
            surface_config_dict["surface_class_file"] = surface_class_working_path

        surface_config_dict["base_surface_class_file"] = surface_class_working_path

        surface_config_dict["multi_surface_flag"] = True

        # Get the surface categories present.
        surface_classes_present = np.unique(
            envi.open(envi_header(surface_class_working_path)).open_memmap(
                inteleave="bip"
            )
        )

        # Iterate through all classes present in class image
        for i in surface_classes_present:
            surface_category = SurfaceMapping[int(i)]
            # If surface_path given, use for all surfaces
            surface_path = surface_working_paths[surface_category]

            # Set up "Surfaces" component of surface config
            surface_config_dict["Surfaces"][surface_category] = {
                "surface_int": int(i),
                "surface_file": surface_path,
                "surface_category": surface_category,
                "surface_lut_file": surface_lut_file,
                "terrain_style": terrain_style,
                "max_slope": max_slope,
                "use_background_rfl": use_background_rfl,
            }

    # Single surface run
    else:
        surface_config_dict["surface_file"] = surface_working_paths[surface_category]
        surface_config_dict["surface_category"] = surface_category
        surface_config_dict["surface_lut_file"] = surface_lut_file
        surface_config_dict["terrain_style"] = terrain_style
        surface_config_dict["max_slope"] = max_slope
        surface_config_dict["use_background_rfl"] = use_background_rfl

    # Accumulate statevector
    for category, path in surface_working_paths.items():
        surface_mat = loadmat(path)
        statevec_names = surface_mat.get("statevec_names", [])

        if len(statevec_names):
            surface_config_dict["statevector"] = surface_config_dict.get(
                "statevector", {}
            )
            for i, name in enumerate(statevec_names):
                surface_config_dict["statevector"][name] = {
                    "bounds": [i for i in surface_mat["bounds"][i]],
                    "init": surface_mat["init"][0][i],
                    "prior_mean": surface_mat["prior_mean"][0][i],
                    "prior_sigma": surface_mat["prior_sigma"][0][i],
                    "scale": surface_mat["scale"][0][i],
                }

        # Add to the statevector for special case of LUTSurface and
        # user has not provided all prior information in surface mat
        if surface_lut_file and category == "lut_surface":

            # If it did not get generated above we need to run this line again
            if len(statevec_names) == 0:
                surface_config_dict["statevector"] = surface_config_dict.get(
                    "statevector", {}
                )

            # Read the LUT Surface (without creating the Vect Interpolators)
            _, _, lut_params = load_prebuilt_surface(
                surface_lut_file=surface_lut_file,
                terrain_style=terrain_style,
                build_interpolators=False,
            )
            lut_data = lut_params["lut_statevector_data"]
            for i, name in enumerate(lut_data["statevec_names"]):
                if name not in surface_config_dict["statevector"]:
                    surface_config_dict["statevector"][name] = {
                        "bounds": [float(b) for b in lut_data["bounds"][i]],
                        "init": float(lut_data["init"][0][i]),
                        "prior_mean": float(lut_data["prior_mean"][0][i]),
                        "prior_sigma": float(lut_data["prior_sigma"][0][i]),
                        "scale": float(lut_data["scale"][0][i]),
                    }

    # Add refractive index path if specified
    if surface_refractive_index_path:
        surface_config_dict["refractive_index_path"] = surface_refractive_index_path

    elif (surface_category == "glint_model_surface") or (
        "glint_model_surface" in list(surface_config_dict.get("Surfaces", {}).keys())
    ):
        surface_config_dict["refractive_index_path"] = str(
            env.path("data", "h2o_real_refractive_index.txt")
        )

    return surface_config_dict


def make_instrument_config(
    wavelength_path: str,
    input_channelized_uncertainty_path: str = None,
    channelized_uncertainty_working_path: str = None,
    eof_path: str = None,
    eof_working_path: str = None,
    noise_path: str = None,
    segmentation_size: int = 400,
    use_superpixels: bool = True,
    uncorrelated_radiometric_uncertainty: float = 0.0,
    dn_uncertainty_file: str = None,
    cal_wavelength_variables: list = [],
    cal_per_channel_rcc: bool = False,
    rcc_prior_file: str = None,
    wlspl_prior_file: str = None,
    spline_indices: list = [],
    snr: int = 500,
    **kwargs,
):
    config = {
        "wavelength_file": wavelength_path,
        "integrations": segmentation_size if use_superpixels else 1,
        "unknowns": {
            "uncorrelated_radiometric_uncertainty": uncorrelated_radiometric_uncertainty,
            "dn_uncertainty_file": dn_uncertainty_file,
        },
    }

    if input_channelized_uncertainty_path is not None:
        config["unknowns"][
            "channelized_radiometric_uncertainty_file"
        ] = channelized_uncertainty_working_path

    if eof_path is not None:
        config["eof_path"] = eof_working_path

        # Add a state vector element for each column in the EOF file
        eof = np.loadtxt(eof_path)
        config.setdefault("statevector", {})
        for idx in range(eof.shape[1]):
            key = "EOF_%i" % (idx + 1)
            config["statevector"][key] = DefaultRCCPrior._asdict()

    if len(cal_wavelength_variables):
        # Hard coded check against list
        assert all(
            item in WORKING_WAVELENGTH_CAL_VARIABLES
            for item in cal_wavelength_variables
        ), (
            "Wavelength calibration parameter passed into "
            "build_instrument_configuration not added to the "
            "global list of validated variables"
        )
        config.setdefault("statevector", {})
        for var in cal_wavelength_variables:
            if var == "GROW_FWHM":
                config["statevector"][var] = DefaultGROWFWHMPrior._asdict()
            elif var == "WL_SHIFT":
                config["statevector"][var] = DefaultWLSHIFTPrior._asdict()
            elif var == "WLSPL":
                for index in spline_indices:
                    config["statevector"][
                        f"{var}_{index:03}"
                    ] = DefaultWLSPLPrior._asdict()

    if cal_per_channel_rcc:
        config.setdefault("statevector", {})
        config["statevector"]["PER_WL_RCC"] = DefaultRCCPrior._asdict()

    if rcc_prior_file:
        config["rcc_prior_file"] = rcc_prior_file

    if wlspl_prior_file:
        config["wlspl_prior_file"] = wlspl_prior_file

    if noise_path is not None:
        config["parametric_noise_file"] = noise_path
    else:
        config["SNR"] = snr

    return config


def make_implementation_config(
    ray_temp_dir: str = "/tmp/ray",
    ray_ip_head: str = None,
    inversion_windows: list = [[350.0, 1360.0], [1410, 1800.0], [1970.0, 2500.0]],
    n_cores: int = -1,
    debug: bool = False,
    pixel_heuristic_priors: list[str] = [],
):

    return {
        "ray_temp_dir": ray_temp_dir,
        "ray_address": ray_ip_head,
        "inversion": {"windows": inversion_windows},
        "n_cores": n_cores,
        "pixel_heuristic_priors": pixel_heuristic_priors,
        "debug_mode": debug,
        "isofit_version": __version__,
    }


def make_input_config(
    rdn_input_path: str,
    loc_input_path: str,
    obs_input_path: str,
    svf_input_path: str = None,
    rdn_factors_path: str = None,
    bgrfl_path: str = None,
    **kwargs,
):
    input_config = {}
    input_config["measured_radiance_file"] = rdn_input_path
    input_config["loc_file"] = loc_input_path
    input_config["obs_file"] = obs_input_path
    if svf_input_path:
        input_config["skyview_factor_file"] = svf_input_path
    if rdn_factors_path:
        input_config["radiometry_correction_file"] = rdn_factors_path
    if bgrfl_path:
        input_config["background_reflectance_file"] = bgrfl_path

    return input_config


def make_output_config(
    state_output_path: str,
    posterior_output_path: str = None,
    rfl_output_path: str = None,
    **kwargs,
):
    output_config = {}
    output_config["estimated_state_file"] = state_output_path
    if posterior_output_path:
        output_config["posterior_uncertainty_file"] = posterior_output_path
    if rfl_output_path:
        output_config["estimated_reflectance_file"] = rfl_output_path

    return output_config
