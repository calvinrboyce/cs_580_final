from jax import config
config.update("jax_enable_x64", True)
import jax.numpy as jnp

# parameters and arguments
parameter_names = [
    "R_1",
    "R_2",
    "L_1",
    "L_2",
    "C_1",
    "C_2",
    "R_f"
]
n_params = len(parameter_names)

kwargs = dict(autodiff="jax", jit=True)
parameter_transforms = ["log"] * n_params

# helper functions
def total_windkessel_impedance(Rs, Ls, Cs, Rf, w):
    """calculates the total impedance of the windkessel circuit"""
    if len(Rs)==0:
        return Rf
    else:
        z = total_windkessel_impedance(Rs.at[1:].get(),Ls.at[1:].get(),Cs.at[1:].get(), Rf, w)
        return Rs.at[0].get() + Ls.at[0].get()*w + 1/(Cs.at[0].get()*w + 1/z)

def windkessel_transfer_function(Rs, Ls, Cs, Rf, w):
    """calculates the transfer function of the windkessel circuit
       using the voltage divider rule"""
    Rs = Rs * 200
    Cs = Cs * 1e-6
    Rf = Rf * 1000
    z_total = total_windkessel_impedance(Rs, Ls, Cs, Rf, w)
    z_final = Rf/(Cs.at[-1].get()*Rf*w + 1)
    return z_final/z_total



def predict_record(params, record):
    """Return model prediction for a single record.

    Args:
        params: 1-D array of parameter values (length n_params).
        record: dict with the fields defined in your statistical configuration.

    Returns:
        Scalar or array prediction comparable to record["y_obs"].
    """
    # unpack params and record
    params = jnp.exp(params)
    Rs, Ls, Cs = jnp.split(params[:-1], 3)
    Rf = params[-1]

    input_fft = record["input_fft"]
    omegas = record["omegas"]

    # generate a pulse
    pulse = jnp.fft.ifft(input_fft*windkessel_transfer_function(Rs, Ls, Cs, Rf, omegas))

    return pulse