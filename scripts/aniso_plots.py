"""
Plots for the anisotropic model: Mollweide sky map of observed speeds, and pair, trace and posterior plots.

Called from PyMC_Pytensor_noise_v_main_varsig_aniso.py. Each figure is saved as a PNG in out_dir.
"""
import os

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors


def plot_sky_speeds(vt_data_with_sigma, n_hats, out_dir):
    """Mollweide map of observed speeds above 1, by direction, saved to out_dir/sky_speeds.png."""
    # Mollweide scatter plot of observed speeds vt by direction
    try:
        vt_obs_vals = vt_data_with_sigma[:, 0].astype(float)
        nh = np.asarray(n_hats, dtype=float)

        # Ensure arrays are aligned in length (defensive)
        m = min(len(vt_obs_vals), nh.shape[0])
        vt_obs_vals = vt_obs_vals[:m]
        nh = nh[:m]

        # Convert Cartesian (x,y,z) on unit sphere to sky coords for Mollweide
        x, y, z = nh[:, 0], nh[:, 1], nh[:, 2]
        lon = -np.arctan2(y, x)  # RA-style: flip sign for conventional sky orientation
        lon = (lon + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]
        lat = np.arcsin(np.clip(z, -1.0, 1.0))

        # Plot only v > 1
        mask_gt1 = np.asarray(vt_obs_vals) > 1.0
        if np.any(mask_gt1):
            lon_f = lon[mask_gt1]
            lat_f = lat[mask_gt1]
            vt_f = vt_obs_vals[mask_gt1]

            vmin = float(np.nanmin(vt_f))
            vmax = float(np.nanmax(vt_f))
            if not np.isfinite(vmin) or not np.isfinite(vmax):
                raise ValueError("Non-finite vt values for color scaling")
            if vmin == vmax:
                vmax = vmin + 1e-12
            norm = mcolors.PowerNorm(gamma=1.0, vmin=vmin, vmax=vmax)

            fig = plt.figure(figsize=(10, 5))
            ax_mw = fig.add_subplot(111, projection="mollweide")
            sc = ax_mw.scatter(
                lon_f,
                lat_f,
                c=vt_f,
                s=12,
                cmap="viridis",
                norm=norm,
                alpha=0.9,
                edgecolors="none",
            )
            ax_mw.grid(True, linestyle=":", alpha=0.6)
            ax_mw.set_xticklabels([])
            ax_mw.set_yticklabels([])
            ax_mw.tick_params(labelbottom=False, labelleft=False)

            ax_mw.set_title("Observed speeds by direction (Mollweide, v > 1)", pad=18)
            cbar = fig.colorbar(
                sc, ax=ax_mw, orientation="horizontal", pad=0.06, fraction=0.06
            )
            cbar.set_label("Observed speed v_t (v > 1)")
            plt.savefig(os.path.join(out_dir, "sky_speeds.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
            print("Mollweide success")
        else:
            print("No velocities above 1 to plot; skipping Mollweide.")
    except Exception as e:
        print(f"Failed to produce Mollweide plot: {e}")


def plot_posteriors(trace, physical_vars, out_dir):
    """Pair, trace and posterior plots, saved to out_dir as pair.png, trace.png and posterior.png."""
    az.plot_pair(
        trace,
        var_names=physical_vars,
        kind="kde",
        divergences=True,
        textsize=18,
    )
    plt.savefig(os.path.join(out_dir, "pair.png"), dpi=150, bbox_inches="tight")
    plt.close()

    try:
        axes = az.plot_trace(
            trace, var_names=physical_vars, combined=False, legend=True
        )
        plt.savefig(os.path.join(out_dir, "trace.png"), dpi=150, bbox_inches="tight")
        plt.close()
        az.plot_posterior(
            trace, var_names=physical_vars, round_to=3, figsize=[8, 4], textsize=10
        )
        plt.savefig(os.path.join(out_dir, "posterior.png"), dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"Plot saving failed: {e}")
