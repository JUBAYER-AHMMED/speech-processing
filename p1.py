import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# ===============================
# 1. Read the WAV file
# ===============================
file_path = "speech.wav"   # Change this if needed
sampling_rate, signal = wavfile.read(file_path)

# ===============================
# 2. Convert to Mono (if Stereo)
# ===============================
if len(signal.shape) == 2:
    signal = signal[:, 0]

# ===============================
# 3. Basic Signal Information
# ===============================
num_samples = len(signal)
duration = num_samples / sampling_rate
max_amplitude = np.max(signal)
min_amplitude = np.min(signal)

print("===== Audio Information =====")
print(f"Sampling Rate      : {sampling_rate} Hz")
print(f"Number of Samples  : {num_samples}")
print(f"Duration           : {duration:.4f} seconds")
print(f"Maximum Amplitude  : {max_amplitude}")
print(f"Minimum Amplitude  : {min_amplitude}")

# ===============================
# 4. Plot Waveform
# ===============================
time = np.linspace(0, duration, num_samples)

plt.figure()
plt.plot(time, signal)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Waveform of Speech Signal")
plt.grid()
plt.tight_layout()
plt.show()

# ===============================
# 5. FFT Computation
# ===============================
fft_values = np.fft.fft(signal)
fft_magnitude = np.abs(fft_values)
frequencies = np.fft.fftfreq(num_samples, 1 / sampling_rate)

# Only positive frequencies
half_n = num_samples // 2

plt.figure()
plt.plot(frequencies[:half_n], fft_magnitude[:half_n])
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Magnitude Spectrum of Speech Signal")
plt.grid()
plt.tight_layout()
plt.show()