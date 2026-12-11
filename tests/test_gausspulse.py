import matplotlib.pyplot as plt
from pipe_lens.transducer import Transducer
import numpy as np

transducer = Transducer(
    gain_db=30
)

fs = 125e6

t = np.arange(
    0,
    100e-6,
    1/fs
)

f = np.fft.fftshift(np.fft.fftfreq(len(t), d=1/fs))

signal_t = transducer.compute_time_domain_response(t)
signal_f = transducer.compute_freq_domain_response(2 * np.pi * f)
signal_f_fft = np.fft.fftshift(signal_f)

plt.figure()
plt.plot(t * 1e6, signal_t)
plt.show()

_, axs = plt.subplots(2, 2, figsize=(12, 4))
axs[0, 0].plot(f, np.abs(signal_f))
axs[0, 1].plot(f, np.angle(signal_f))
axs[1, 0].plot(f, np.fft.fftshift(np.abs(signal_f_fft)))
axs[1, 1].plot(f, np.fft.fftshift(np.angle(signal_f_fft)))