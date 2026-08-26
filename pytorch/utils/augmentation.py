# -*- coding: utf-8 -*-
"""
Created on Tue Aug 22 20:30:26 2023

@author: benjaminstoeckigt
"""

import matplotlib.pyplot as plt
import torch
import numpy as np
from datetime import datetime

def convert_start_date_to_doy(doy, start_date_str):
    """
    Converts a start date string (e.g., "06-01") into the corresponding ongoing DOY across multiple years.

    Args:
    doy : torch.Tensor
        Tensor containing the original DOY for each observation.
    start_date_str : str
        The start date in "MM-DD" format.

    Returns:
    torch.Tensor
        Adjusted DOY that continues counting beyond 365 days, across multiple years.
    """
    # Convert the start date string to a datetime object
    start_date = datetime.strptime(start_date_str, "%m-%d")
    doy_start = start_date.timetuple().tm_yday
    # Calculate the adjusted DOY considering the ongoing day count across multiple years
    adjusted_doy = doy + doy_start

    return adjusted_doy, doy_start

def apply_band_gain(X, sigma=0.03):
    """Per-band multiplicative gain, mimicking calibration and atmospheric offsets.

    sigma=0.03 follows the reported Sentinel-2 radiometric calibration uncertainty.
    Unlike apply_scaling this is per band, not one global factor per year - band-wise
    is what actually differs between regions, sensors and processing baselines.
    """
    gain = 1.0 + torch.randn(X.size(1)) * sigma
    return X * gain.unsqueeze(0)


def year_shifting(doy, time_range, shift_range=16, thermal=None, shift_sigma=None):
    """
    Shifts the day of year (DOY) randomly within a specified range for each year.

    Args:
    doy : torch.Tensor
        Tensor containing the day of the year for each observation.
    shift_range : int
        Maximum range of days for shifting, both positive and negative.

    Returns:
    torch.Tensor
        Adjusted DOY values that stay within the original boundaries.
    """
    doy, doy_start = convert_start_date_to_doy(doy, time_range)
    min_doy = torch.min(doy)
    max_doy = torch.max(doy)

    # Calculate the minimum and maximum day of year values for each year
    years = (doy - 1) // 365
    unique_years = torch.unique(years)
    min_doy_per_year = unique_years * 365 + 1
    max_doy_per_year = (unique_years + 1) * 365

    # Random shift per year. shift_sigma=None keeps the legacy uniform draw;
    # a value draws from N(0, sigma) clamped to +-shift_range, which puts most
    # mass on small offsets - sites differ by a few days far more often than by
    # two weeks.
    if shift_sigma is None:
        shifts = torch.randint(-shift_range, shift_range + 1,
                               size=(len(unique_years),), dtype=torch.int32)
    else:
        shifts = (torch.randn(len(unique_years)) * shift_sigma).round() \
            .clamp(-shift_range, shift_range).to(torch.int32)

    # Apply shifts to each year and clamp within the min and max DOY for each year
    shifted_doy = torch.zeros_like(doy)

    if thermal is not None:
        adjusted_thermal = thermal.clone()
        #print(adjusted_thermal)

    for year, min_doy_year, max_doy_year, shift in zip(unique_years, min_doy_per_year, max_doy_per_year, shifts):
        year_mask = years == year
        # Shift DOY and clamp within the year
        shifted_doy_year = torch.clamp(doy[year_mask] + shift, min_doy_year, max_doy_year)
        shifted_doy[year_mask] = shifted_doy_year

        if thermal is not None:
            # Couple the thermal shift to the day shift: shifting an observation by
            # +16 days must also mean "16 days more accumulated heat". The local cGDD
            # rate is taken from the sample's own series (median of dcGDD/ddoy within
            # this year), so it adapts to season and site instead of being a constant.
            th_year = thermal[year_mask]
            doy_year = doy[year_mask]
            th_ref = th_year[:, 0] if th_year.dim() == 2 else th_year
            if th_ref.numel() >= 2:
                d_th = th_ref[1:] - th_ref[:-1]
                d_doy = (doy_year[1:] - doy_year[:-1]).float().clamp(min=1.0)
                rate = torch.median(d_th / d_doy).clamp(min=0.0)
            else:
                rate = torch.zeros(())
            adjustment = float(shift) * rate
            adjusted_thermal[year_mask] += adjustment   # broadcasts over C if present

            adjusted_thermal.clamp_(min=0)

    # Clamp again to ensure overall min and max DOY are respected
    shifted_doy = torch.clamp(shifted_doy, min_doy, max_doy)
    shifted_doy = shifted_doy - doy_start
    if thermal is not None:
        adjusted_thermal = adjusted_thermal.round()
        return shifted_doy, adjusted_thermal
    else:
        return shifted_doy


def plot(X, X_aug, doy, doy_aug, thermal, thermal_aug, method, band):
    # Modified to handle plotting of DOY adjustments
    plt.figure(figsize=(10, 5))
    plt.plot(doy.numpy(), X.numpy()[:, band-1], 'o-', label='Original X', marker='o')
    plt.plot(doy_aug.numpy(), X_aug.numpy()[:, band-1], 'o', linestyle='', label=f'Augmented X ({method}); Band {band}', marker='x')
    plt.xlabel('Day of Year (DOY)')
    plt.ylabel('Values')
    plt.title('Comparison of Original and Augmented Data')
    plt.legend()
    plt.grid(True)
    plt.show()

    if thermal_aug is not None:
        plt.figure(figsize=(10, 5))
        plt.plot(thermal.numpy(), X.numpy()[:, band - 1], 'o-', label='Original X', marker='o')
        plt.plot(thermal_aug.numpy(), X_aug.numpy()[:, band - 1], 'o', linestyle='',label=f'Augmented X ({method}); Band {band}', marker='s')
        plt.xlabel('Thermal Time')
        plt.ylabel('Values')
        plt.title('Comparison of Original and Augmented Data')
        plt.legend()
        plt.grid(True)
        plt.show()

    #time.sleep(1000)  # Note: Consider removing or decreasing this sleep time in production


def remove_data_entries(X, doy, thermal=None, percentage=5):
    """
    Removes a random percentage of entries from X, doy, and thermal (if provided).

    Args:
        X : torch.Tensor
            Multi-band time series data of shape (sequence_length, features).
        doy : torch.Tensor
            Tensor containing the day of the year for each observation of shape (sequence_length,).
        thermal : torch.Tensor, optional
            Additional data tensor of shape (sequence_length,).
        percentage : int, optional
            Percentage of entries to remove.

    Returns:
        torch.Tensor, torch.Tensor, torch.Tensor (if thermal is not None)
            Shortened data tensors.
    """
    total_count = X.size(0)
    remove_count = int(total_count * (percentage / 100.0))

    # Random indices to remove
    remove_indices = torch.randperm(total_count)[:remove_count]

    # Create a mask of indices to keep
    mask = torch.ones(total_count, dtype=torch.bool)
    mask[remove_indices] = False

    # Apply the mask to each tensor
    X_shortened = X[mask]
    doy_shortened = doy[mask]
    if thermal is not None:
        thermal_shortened = thermal[mask]
        return X_shortened, doy_shortened, thermal_shortened
    else:
        return X_shortened, doy_shortened

def apply_augmentation(X, doy, thermal, p, plotting, time_range,
                       gain_sigma=0.03, shift_sigma_days=7.0, drop_sigma=0.10,
                       drop_observations=True, shift_max_days=16, drop_max_frac=0.5):
    """Apply all three perturbations, with strengths drawn from distributions
    centred on zero.

    Rationale for "always, but usually weakly" instead of "pick k of n":
      * strength becomes a parameter per perturbation instead of a side effect of
        the combinatorics - adding a fourth one later does not silently weaken the
        others (with `pick 2 of 3` every rate drops from 50% to 37.5%)
      * real perturbations are continuous: calibration offsets, phenological lag
        between sites and cloud gaps are distributed around zero, not binary
      * a single number can be reported: "gain N(0, 0.03)" rather than "50% of
        samples received a fixed 3% gain"

    p scales all three strengths, so p=0 disables augmentation entirely and p=1 is
    full strength. Order is gain -> shift -> drop, so the shift applies to every
    observation before some are removed.

    drop_observations=False keeps every timestep. Use it for the consistency views:
    those are already thinned by the disjoint split, and dropping twice would leave
    ~35 % of the original observations.
    """
    X_aug = X.clone()
    doy_aug = doy.clone()
    thermal_aug = thermal.clone() if thermal is not None else None
    parts = []

    if p <= 0:
        if plotting is not None:
            plot(X, X_aug, doy, doy_aug, thermal, thermal_aug, "none", band=plotting)
        return X_aug, doy_aug, thermal_aug

    # --- radiometry: per-band gain -------------------------------------------
    sigma = gain_sigma * p
    if sigma > 0:
        X_aug = apply_band_gain(X_aug, sigma=sigma)
        parts.append(f"gain s={sigma:.3f}")

    # --- phenology: shift the observation dates -------------------------------
    sigma_days = shift_sigma_days * p
    if sigma_days > 0:
        if thermal_aug is None:
            doy_aug = year_shifting(doy_aug, time_range, shift_range=shift_max_days,
                                    shift_sigma=sigma_days)
        else:
            doy_aug, thermal_aug = year_shifting(doy_aug, time_range,
                                                 shift_range=shift_max_days,
                                                 thermal=thermal_aug,
                                                 shift_sigma=sigma_days)
        parts.append(f"shift s={sigma_days:.1f}d")

    # --- availability: drop observations -------------------------------------
    if drop_observations and drop_sigma * p > 0:
        frac = float(torch.randn(1).abs() * drop_sigma * p)
        frac = min(frac, drop_max_frac)
        if thermal_aug is None:
            X_aug, doy_aug = remove_data_entries(X_aug, doy_aug, percentage=frac * 100)
        else:
            X_aug, doy_aug, thermal_aug = remove_data_entries(
                X_aug, doy_aug, thermal_aug, percentage=frac * 100)
        parts.append(f"drop {frac:.0%}")

    if plotting is not None:
        plot(X, X_aug, doy, doy_aug, thermal, thermal_aug, " & ".join(parts), band=plotting)

    return X_aug, doy_aug, thermal_aug