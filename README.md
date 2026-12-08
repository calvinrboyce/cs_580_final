# Windkessel Model — Relevon MBAM

This repository contains the model, initial parameters, and statistical configuration for running the **Manifold Boundary Approximation Method (MBAM)** on a 2-segment Windkessel arterial circuit model using the **Relevon** platform.

The model transforms an aortic input waveform (represented in the frequency domain via FFT) through a lumped-parameter Windkessel transfer function to predict the resulting peripheral photoplethysmography (PPG) pulse wave at the finger.

## Repository Structure

| File | Description |
| :--- | :--- |
| `model.py` | Defines the Windkessel impedance and transfer function in JAX (`float64`, JIT-compiled) along with `predict_record(params, record)` for generating pulse predictions during MBAM. |
| `parameters.py` | Defines the starting `relevon.Parameters` object containing the initial log-space parameter guess. |
| `statistical_configuration.py` | Defines the observation dataset (`records` with `input_fft`, `omegas`, and `y_obs`) and `kwargs` (`prediction_layout`) consumed by Relevon for MBAM. |
| `fit_and_test.py` | Local sanity-check script that evaluates `predict_record` and plots the predicted pulse against the observed PPG signal using Matplotlib. |

## Model Overview

The circuit model consists of 7 positive parameters, parameterized in log space (`parameter_transforms = ["log"] * 7`):

- **Resistances:** `R_1`, `R_2` (scaled by `200`), terminal resistance `R_f` (scaled by `1000`)
- **Inductances:** `L_1`, `L_2`
- **Compliances (Capacitances):** `C_1`, `C_2` (scaled by `1e-6`)

Given `params` (in log space) and a `record` containing `input_fft` and complex angular frequencies `omegas`, `predict_record` computes the total circuit impedance recursively, evaluates the voltage-divider transfer function, and applies an inverse FFT (`jnp.fft.ifft`) to produce a 100-point pulse waveform comparable to `y_obs`.

## Setup

Create and activate a virtual environment, then install the required packages:

```bash
python3 -m venv venv
source venv/bin/activate
pip install jax numpy matplotlib relevon
```

## Usage

### Run with Relevon

Because `statistical_configuration.py` is the only statistical configuration in this workspace, Relevon resolves `model.py`, `parameters.py`, and `statistical_configuration.py` automatically when executing MBAM workflows from this repository.

### Local Verification

To verify the forward model and visualize the predicted pulse against `y_obs` locally:

```bash
python fit_and_test.py
```

## Data Attribution

The aortic input FFT and finger PPG observation data are from Peter Charlton (Nokia Bell Labs).
