import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.signal import gausspulse

####### Parmeters #######
# Frequency [Hz]
f = 5e6
# Speed of sound [m/s]
c = 6300./2
# Pitch [m]
pitch = .5e-3
# Number of elements
n_elem = 64
# Focus [m]
x_focus = .08
y_focus = .04
#########################

def vec(A):
  (rows, cols) = A.shape
  return A.T.reshape((rows * cols, 1))

def unvec(A, shape):
  (rows, cols) = shape
  return A.reshape((cols, rows)).T

# Angular frequency [rad/c]
w = 2 * np.pi * f
# Wavenumber
k = w / c
# Wavelength [m]
l = c / f
# Positions of elements
elem_pos = np.zeros((n_elem, 2))
for i in range(n_elem):
    elem_pos[i, 1] = i * pitch
elem_pos[:, 1] -= elem_pos[:, 1].mean()
xcd_center = np.array([elem_pos.mean(axis=0)])

# Region of interest
x_min = 0.
x_max = 200 * l
y_max = 100 * l
y_min = -100 * l

# Delay laws
delay_law = - np.sqrt((elem_pos[:, 0] - x_focus)**2 +
 (elem_pos[:, 1] - y_focus)**2) / c
delay_law = delay_law - delay_law[len(delay_law)//2]

x = np.arange(x_min, x_max, l/4)
y = np.arange(y_min, y_max, l/4)
X, Y = np.meshgrid(x, y)
shape_X = X.shape
shape_Y = Y.shape
pixel_pos = np.array([vec(X), vec(Y)])[:,:,0].T
Tv = (cdist(pixel_pos, elem_pos) -
      cdist(pixel_pos, xcd_center)) / c + delay_law
Signal = gausspulse(Tv, f, .5)
img = unvec(Signal.sum(axis=1), shape_X)


plt.imshow(img, extent=[x_min, x_max, y_min, y_max], cmap='plasma')
plt.axis('equal')
plt.plot(elem_pos[:, 0], elem_pos[:, 1], '.r', label='Transducer elements')
plt.xlabel('Depth [m]')
plt.ylabel('Active direction [m]')
plt.title(f'Pitch={pitch*1e3:.1f}mm, f={(f*1e-6):.1f}MHz, $\lambda$={l*1e3:.2f}mm')
plt.colorbar()
plt.show()

plt.figure()
plt.plot(x, np.abs(img[img.shape[0]//2, :]))
plt.grid();

plt.plot(gausspulse(np.arange(0, 10e-6, 1/125e6), f, .5))