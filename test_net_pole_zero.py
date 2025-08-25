import net_pole_zero as npz
import numpy as np
import matplotlib.pyplot as plt

# Build a simple RC low-pass filter
net = npz.Netlist()
net.add('V','VIN','in','0',1.0)        # 1 V AC source
net.add('R','R1','in','out',1e3)       # 1k resistor
net.add('C','C1','out','0',1e-6)       # 1 µF capacitor

# Analyze transfer function
H, num, den, Z, P = npz.analyze_and_print(net, 'out', "RC Low-pass")

# Plot Bode
w, mag, phase = npz.bode(net, 'out')
npz.plot_bode(w, mag, phase, "RC Low-pass")

# Input impedance
Zs, Znum, Zden = npz.input_impedance(net, 'in', '0')
print("\nInput impedance Z_in(s) =", Zs)

# Resistor noise PSD and RMS integration
w = np.logspace(1,6,400) * 2*np.pi
w, Sv = npz.noise_psd_resistors(net, 'out', w)
vrms = npz.integrate_noise(w, Sv, fmin=10, fmax=1e6)
print(f"\nIntegrated output noise (10 Hz–1 MHz): {vrms:.3e} V_rms")

plt.figure()
plt.loglog(w/(2*np.pi), Sv)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Output noise PSD (V^2/Hz)")
plt.title("Resistor Thermal Noise → Vout")
plt.grid(True, which='both')
plt.show()