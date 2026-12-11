import matplotlib

from pipe_lens.utils import convert_parameters

matplotlib.use("TkAgg")

from matplotlib.ticker import FuncFormatter

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

from pipe_lens.acoustic_lens import AcousticLens
from pipe_lens.pipeline import Pipeline
from pipe_lens.transducer import Transducer
from pipe_lens.simulator.ray_physics.ray_focus_lens import RayFocusThroughLens
from pipe_lens.simulator.optimizers.newton_optimizer import NewtonOptimizer
from pipe_lens.simulator.raytracer_scenario import RaytracerScenario
from pipe_lens.types import Solid, Fluid

#%% USER INPUT:

# Materials related:
steel = Solid(cp=5900, cs=3200, density=7850)
aluminium = Solid(cp=6400.88, cs=3130, density=2700)
water = Fluid(cp=1483, density=1000)

# Transducer related:
pitch = .5e-3
num_elem = 64
element_gap = .1e-3
central_freq = 5e6
bw = .4
bwr = -6
pulse_type = "gaussian"

# Pipe related:
outer_radius = 70e-3
pipe_material = steel
wall_thickness = 20e-3
center = (0., 0.)

# Acoustic-lens related:
wedge_material = aluminium
coupling_medium = water
LENS_NAME = "v2-0-0_LL-Longa"
d = 2 * 105e-3
# h0 = 90e-3
h0, _, _ = convert_parameters(c=d/2, wc=4.1e-3, R=outer_radius, v1=wedge_material.cp, v2=coupling_medium.cp)
alpha_max = np.radians(49.94)
alpha_0 = 0

# Delay-law related:
focus_alpha_step = np.radians(.5)
focus_alpha_max= np.radians(40)
focus_alpha_min = np.radians(-40)
focus_radial_pos = 50e-3

#%%
# Create pipeline:
pipeline = Pipeline(pipe_material, outer_radius, wall_thickness, center)

# Create acoustic lens:
acoustic_lens = AcousticLens(wedge_material, coupling_medium, d, alpha_max, alpha_0, h0)

# Create transducer:
transducer = Transducer(pitch, num_elem, element_gap, central_freq, bw, bwr, pulse_type, center=(0., acoustic_lens.d))

# Define location for the focuses:
focus_alpha_pos = np.arange(focus_alpha_min, focus_alpha_max + focus_alpha_step, focus_alpha_step)

#%%

xfocus, zfocus = focus_radial_pos * np.sin(focus_alpha_pos), focus_radial_pos * np.cos(focus_alpha_pos)

# Compute delay-law:
physics = RayFocusThroughLens(acoustic_lens, pipeline, transducer)
optimizer = NewtonOptimizer(alpha_max=alpha_max, max_iter=15, eps=1e-4)
raytracer = RaytracerScenario(physics, optimizer)

# roundtrip_tofs

optimal_rays = raytracer.solve(xfocus, zfocus)
roundtrip_tofs = raytracer.physics.compute_tofs(optimal_rays)
tofs_roi = roundtrip_tofs.diagonal(axis1=1, axis2=2).T / 2
delay_law = tofs_roi[transducer.num_elem // 2, :] - tofs_roi
delay_law = delay_law - np.min(delay_law)  # Ensure positive delays

#%% Plotting:
fig, axes = plt.subplots(1, 2, figsize=(12, 8))

ax_slider = fig.add_axes([0.25, 0.01, 0.65, 0.03])
slider_element = Slider(
    ax=ax_slider,
    label="Element",
    valmin=0,
    valmax=delay_law.shape[1] - 1,
    valinit=delay_law.shape[1] // 2,
    valstep=1,
)

# Geometry plot
ax = axes[0]
ax.plot(transducer.xt, transducer.zt, 'sk', label='Transducer')
ax.plot(pipeline.xint, pipeline.zint, color='k', label="Pipeline")
ax.plot(pipeline.xout, pipeline.zout, color='k')
ax.plot(acoustic_lens.xlens, acoustic_lens.zlens, color='r', label="Acoustic Lens")
ax.plot(xfocus, zfocus, 'or', label='Focuses')

(plot1,) = ax.plot(
    xfocus[slider_element.val],
    zfocus[slider_element.val],
    'ob'
)

ax.set_aspect("equal")
ax.xaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val*1000:g}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val*1000:g}"))
ax.set_xlabel("x-axis / (mm)")
ax.set_ylabel("z-axis / (mm)")
ax.grid(ls='--', alpha=.25)
ax.set_title("Simulation setup")
ax.legend(loc="lower center")

ray_lines = []

for i in range(len(optimal_rays)):
    xx = optimal_rays[i].xray[:, slider_element.val]
    zz = optimal_rays[i].zray[:, slider_element.val]

    (line,) = ax.plot(xx, zz, color='lime', lw=.1)
    ray_lines.append(line)


# Delay-law plot
ax = axes[1]
ax.set_title(f"{slider_element.val}th focus delay-law out of {delay_law.shape[1]}")

bars = ax.bar(
    x=np.arange(transducer.num_elem),
    height=delay_law[:, int(slider_element.val)],
    color='b'
)

ax.set_xticks(np.arange(0, transducer.num_elem + 1, 8))
ax.set_xlabel("Element")
ax.set_ylabel(r"Delay / $(\mathrm{\mu s})$")
ax.yaxis.set_major_formatter(
    FuncFormatter(lambda val, pos: f"{val*1e6:g}")
)

# Slider callback
def update(val):
    idx = int(val)

    # Focus marker
    plot1.set_xdata([xfocus[idx]])
    plot1.set_ydata([zfocus[idx]])

    # Rays
    for i, line in enumerate(ray_lines):
        xx = optimal_rays[i].xray[:, slider_element.val]
        zz = optimal_rays[i].zray[:, slider_element.val]
        line.set_data(xx, zz)

    # Delay-law bars
    for bar, h in zip(bars, delay_law[:, idx]):
        bar.set_height(h)

    axes[1].set_title(f"{idx}th focus delay-law out of {delay_law.shape[1]}")
    axes[1].relim()
    axes[1].autoscale_view()

    fig.canvas.draw_idle()


slider_element.on_changed(update)

plt.show()
