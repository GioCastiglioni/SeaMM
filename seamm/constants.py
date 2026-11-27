"""Names and physical constants shared by every module."""

# Season slots, in the order of the notation (V, O, I, P) = (verano, otono, invierno, primavera).
SEASONS = ("summer", "autumn", "winter", "spring")
SEASON_ABBR = ("V", "O", "I", "P")
N_SLOTS = len(SEASONS)

# Sensor keys used in every sample, batch and config.
OPTICAL = "optical"
SAR = "sar"
SENSORS = (OPTICAL, SAR)

# Key of the optional band presence mask (metadata[sensor] and x["band_mask"][sensor]): True = band present.
BAND_MASK = "band_mask"

# Deferred normalisation (NormalizeMeanStd(on_device=True)): per-sample statistics float32[C] in metadata[sensor],
# applied by to_model_input on the target device. Like BAND_MASK they are per-sample, not per-frame.
NORM_MEAN = "norm_mean"
NORM_STD = "norm_std"
PER_SAMPLE_KEYS = (BAND_MASK, NORM_MEAN, NORM_STD)

# SSL4EO-S12 v1.1 band order (S2L2A has no B10; S1GRD is in dB).
SSL4EO_BANDS = {
    OPTICAL: ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"],
    SAR: ["VV", "VH"],
}

# Official SSL4EO-S12 v1.1 statistics (github.com/DLR-MF-DAS/SSL4EO-S12-v1.1, ssl4eos12_dataset.py).
SSL4EO_MEAN = {
    OPTICAL: [793.243, 924.863, 1184.553, 1340.936, 1671.402, 2240.082, 2468.412, 2563.244,
              2627.704, 2711.071, 2416.714, 1849.625],
    SAR: [-12.577, -20.265],
}
SSL4EO_STD = {
    OPTICAL: [1160.144, 1201.092, 1219.943, 1397.225, 1400.035, 1373.136, 1429.17, 1485.025,
              1447.836, 1652.703, 1471.002, 1365.307],
    SAR: [5.179, 5.872],
}

# Central wavelengths in micrometres, used by the spectral (wavelength-conditioned) first layer.
# SAR channels have no optical wavelength; they get learned embeddings keyed by name instead.
BAND_WAVELENGTHS_UM = {
    "B1": 0.443, "B2": 0.490, "B3": 0.560, "B4": 0.665, "B5": 0.705, "B6": 0.740,
    "B7": 0.783, "B8": 0.842, "B8A": 0.865, "B9": 0.945, "B10": 1.375, "B11": 1.610,
    "B12": 2.190,
}
SAR_CHANNELS = ("VV", "VH", "VV-VH", "HH", "HV")

# Mean length of a year in days, used for day-of-year fractions.
DAYS_PER_YEAR = 365.25
