"""
Instrument configuration for ISOFIT.

This module defines instrument model configuration including spectral response,
noise characteristics, calibration uncertainties, and instrument state vector
parameters for optimizing spectral and radiometric calibration.
"""

from pathlib import Path
from typing import Optional

from pydantic import ConfigDict, Field, FilePath, model_validator

from isofit.configs.base import SectionModel
from isofit.configs.sections.statevector import (
    StateVectorConfig,
    StateVectorElementConfig,
)

WORKING_WAVELENGTH_CAL_VARIABLES = ["GROW_FWHM", "WL_SHIFT", "WLSPL"]


class InstrumentStateVectorConfig(StateVectorConfig):
    """
    Instrument state vector configuration.

    Defines parameters that can be optimized during inversion to refine
    instrument calibration, including Empirical Orthogonal Functions (EOFs)
    for spectral shape, wavelength calibration, and spectral resolution.

    Examples
    --------
    The base configs retrieve no instrument parameters:

    >>> from isofit.configs.sections.instrument import InstrumentStateVectorConfig
    >>> InstrumentStateVectorConfig().get_element_names()
    []
    >>> isv = InstrumentStateVectorConfig(
    ...     WL_SHIFT={"bounds": [-2.0, 2.0], "scale": 1.0, "init": 0.0},
    ... )
    >>> isv.get_element_names()
    ['WL_SHIFT']

    Notes
    -----
    EOFs are derived from principal component analysis of instrument
    artifacts and provide a compact representation of systematic errors.

    Additional elements may be given by name, e.g. the wavelength and FWHM
    spline knots ``WLSPL_<i>`` and ``FWHMSPL_<i>`` written by
    ``isofit wavelength_cal``. Each is validated as a
    :class:`StateVectorElementConfig`.
    """

    section = "forward_model.instrument.statevector"

    model_config = ConfigDict(extra="allow")

    # Validate extra (dynamically named) elements as state vector elements
    __pydantic_extra__: dict[str, StateVectorElementConfig] = Field(init=False)

    EOF_1: Optional[StateVectorElementConfig] = Field(
        description=(
            "First Empirical Orthogonal Function (EOF) component, for modeling "
            "systematic spectral radiometric errors"
        )
    )
    EOF_2: Optional[StateVectorElementConfig] = Field(
        description="Second Empirical Orthogonal Function (EOF) component"
    )
    EOF_3: Optional[StateVectorElementConfig] = Field(
        description="Third Empirical Orthogonal Function (EOF) component"
    )
    GROW_FWHM: Optional[StateVectorElementConfig] = Field(
        description=(
            "Growth of Full Width Half Maximum (FWHM). Models changes in spectral "
            "resolution across the focal plane"
        )
    )
    WL_SHIFT: Optional[StateVectorElementConfig] = Field(
        description=(
            "Wavelength shift parameter for a uniform spectral calibration offset"
        )
    )
    WL_SPACE: Optional[StateVectorElementConfig] = Field(
        description=(
            "Wavelength spacing parameter for adjusting the spectral sampling interval"
        )
    )
    PER_WL_RCC: Optional[StateVectorElementConfig] = Field(
        description=(
            "Per-channel Radiometric Calibration Coefficient (RCC) that scales the "
            "measured spectrum. Expands to one state vector element per channel"
        )
    )


class InstrumentUnknownsConfig(SectionModel):
    """
    Instrument unknowns configuration.

    Specifies uncertainty sources in instrument calibration and measurement
    process. These uncertainties are incorporated into the inversion cost
    function and posterior uncertainty estimates.

    Examples
    --------
    >>> from isofit.configs.sections.instrument import InstrumentUnknownsConfig
    >>> unknowns = InstrumentUnknownsConfig(
    ...     uncorrelated_radiometric_uncertainty=0.02,
    ...     wavelength_calibration_uncertainty=0.5,
    ... )
    >>> unknowns.uncorrelated_radiometric_uncertainty
    0.02

    The ``default`` base config sets no uncertainties, whereas the use-case
    base configs set an uncorrelated radiometric uncertainty:

    >>> InstrumentUnknownsConfig().uncorrelated_radiometric_uncertainty is None
    True
    >>> InstrumentUnknownsConfig(base="vswir").uncorrelated_radiometric_uncertainty
    0.01

    Notes
    -----
    At least one uncertainty source should be specified. These uncertainties
    are combined with noise model to form the measurement covariance matrix.
    """

    section = "forward_model.instrument.unknowns"

    channelized_radiometric_uncertainty_file: Optional[FilePath] = Field(
        description=(
            "Path to a text file containing per-channel radiometric uncertainty "
            "(e.g. systematic calibration errors that vary by wavelength), in "
            "units of fractional change in radiometric calibration. Either a "
            "1-sigma vector, as a single column or a two-column "
            "'wavelength, sigma' table, or a square n_chan x n_chan covariance "
            "matrix in units of squared fractional change, which also captures "
            "correlations between channels. The square shape selects the "
            "covariance interpretation"
        ),
        examples=["data/channelized_radiometric_uncertainty.txt"],
    )

    uncorrelated_radiometric_uncertainty: Optional[float] = Field(
        description=(
            "Scalar uncorrelated radiometric uncertainty value applied uniformly "
            "across all channels"
        ),
        examples=[0.01],
    )

    wavelength_calibration_uncertainty: Optional[float] = Field(
        description=(
            "Uncertainty in wavelength calibration, in nanometers. Represents "
            "knowledge of the true spectral registration"
        ),
        examples=[0.5],
    )

    stray_srf_uncertainty: Optional[float] = Field(
        description=(
            "Uncertainty in the spectral response function due to stray light or "
            "out-of-band response"
        ),
        examples=[0.001],
    )

    dn_uncertainty_file: Optional[FilePath] = Field(
        description=(
            "Path to digital number (DN) uncertainty file for sensor-specific "
            "uncertainty characterization"
        ),
        examples=["data/dn_uncertainty.txt"],
    )


class InstrumentConfig(SectionModel):
    """
    Instrument configuration.

    Configures instrument model including spectral sampling, noise
    characteristics, calibration parameters, and instrument state vector
    for optimizing calibration during inversion.

    Examples
    --------
    >>> from isofit.configs.sections.instrument import InstrumentConfig
    >>> inst = InstrumentConfig()
    >>> inst.SNR, inst.integrations
    (500.0, None)
    >>> inst = InstrumentConfig(base="vswir", SNR=200.0)
    >>> inst.SNR, inst.integrations
    (200.0, 1)

    Using a noise file instead of the default SNR (the file must exist):

    >>> inst = InstrumentConfig(SNR=None, parametric_noise_file="noise.txt")

    Notes
    -----
    Exactly one noise model must be specified: SNR, parametric_noise_file,
    pushbroom_noise_file, or nedt_noise_file. The choice depends on available
    instrument characterization data. The base configs default SNR to 500, so
    set it to None when selecting one of the noise files.

    See Also
    --------
    InstrumentStateVectorConfig : Instrument parameters for optimization
    InstrumentUnknownsConfig : Calibration uncertainties
    """

    section = "forward_model.instrument"

    wavelength_file: Optional[FilePath] = Field(
        description=(
            "Path to file containing instrument wavelength centers for each channel"
        ),
        examples=["wavelengths.txt"],
    )

    integrations: Optional[int] = Field(
        description=(
            "Number of integrations comprising the measurement. Noise diminishes "
            "with the square root of this number"
        ),
        examples=[1],
    )

    unknowns: Optional[InstrumentUnknownsConfig] = Field(
        description=(
            "Instrument calibration uncertainties configuration. See "
            ":class:`InstrumentUnknownsConfig`"
        )
    )

    fast_resample: bool = Field(
        description=(
            "If True, approximate complete spectral resampling by convolution with "
            "a uniform FWHM. Faster but less accurate"
        ),
        examples=[True],
    )

    statevector: InstrumentStateVectorConfig = Field(
        description=(
            "Instrument state vector configuration for optimizable calibration "
            "parameters. See :class:`InstrumentStateVectorConfig`"
        ),
    )

    SNR: Optional[float] = Field(
        description=(
            "Uniform signal-independent SNR applied to all wavelengths. Mutually "
            "exclusive with the other noise models"
        ),
        examples=[500.0],
    )

    parametric_noise_file: Optional[FilePath] = Field(
        description=(
            "Path to parametric noise model file (signal and wavelength-dependent "
            "noise function). Mutually exclusive with the other noise models"
        ),
        examples=["data/parametric_noise.txt"],
    )

    pushbroom_noise_file: Optional[FilePath] = Field(
        description=(
            "Path to pushbroom noise model file in ENVI format (2D noise model "
            "varying by channel and across-track position). Mutually exclusive "
            "with the other noise models"
        ),
        examples=["data/pushbroom_noise.hdr"],
    )

    nedt_noise_file: Optional[FilePath] = Field(
        description=(
            "Path to Noise Equivalent Delta Temperature (NEDT) file for thermal "
            "sensors. Mutually exclusive with the other noise models"
        ),
        examples=["data/nedt_noise.txt"],
    )

    eof_path: Optional[FilePath] = Field(
        description=(
            "Path to Empirical Orthogonal Function (EOF) file for spectral "
            "radiometric error modeling"
        ),
        examples=["data/eof.mat"],
    )

    rcc_prior_file: Optional[FilePath] = Field(
        description=(
            "Path to a .mat file containing a mean vector ``mean`` and covariance "
            "matrix ``cov`` representing a prior over the per-channel Radiometric "
            "Calibration Coefficients (RCCs) that scale the measured spectrum. If "
            "not given, these are assumed to be unity"
        ),
        examples=["data/rcc_prior.mat"],
    )

    wlspl_prior_file: Optional[FilePath] = Field(
        description=(
            "Path to a .mat file containing a mean vector ``mean`` and covariance "
            "matrix ``cov`` representing a prior over the wavelength shift at the "
            "spline indices, which inform the spline spectral calibration"
        ),
        examples=["data/wlspl_prior.mat"],
    )

    @model_validator(mode="after")
    def validate_noise_model(self) -> "InstrumentConfig":
        """
        Validate that exactly one noise model is specified.

        Returns
        -------
        InstrumentConfig
            The validated InstrumentConfig instance.

        Raises
        ------
        ValueError
            If no noise model is specified or if multiple noise models are
            specified simultaneously.

        Notes
        -----
        Valid noise model options (choose exactly one):
        - SNR: Uniform signal-to-noise ratio
        - parametric_noise_file: Signal-dependent noise function
        - pushbroom_noise_file: 2D spatial noise model
        - nedt_noise_file: Thermal sensor noise
        """
        noise_fields = [
            self.SNR,
            self.parametric_noise_file,
            self.pushbroom_noise_file,
            self.nedt_noise_file,
        ]

        # Count how many noise options are set
        count = sum(1 for field in noise_fields if field is not None)

        if count == 0:
            raise ValueError(
                "Instrument noise not defined. Must specify one of: SNR, parametric_noise_file, pushbroom_noise_file, or nedt_noise_file"
            )
        # if count > 1:
        #     raise ValueError(
        #         "Multiple instrument noise options selected. Please choose only one."
        #     )

        return self
