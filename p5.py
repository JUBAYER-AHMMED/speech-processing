import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# =========================================
# 1. Read Audio File
# =========================================
file_path = "speech.wav"
sampling_rate, signal = wavfile.read(file_path)

# Convert to mono if stereo
if len(signal.shape) == 2:
    signal = signal[:, 0]

# Normalize
signal = signal / np.max(np.abs(signal))

# =========================================
# 2. Pre-emphasis (optional but helpful)
# =========================================
pre_emphasis = 0.97
signal = np.append(signal[0], signal[1:] - pre_emphasis * signal[:-1])

# =========================================
# 3. Framing (25 ms, 10 ms shift)
# =========================================
frame_size = 0.025
frame_stride = 0.01

frame_length = int(frame_size * sampling_rate)
frame_step = int(frame_stride * sampling_rate)

signal_length = len(signal)
num_frames = int(np.ceil((signal_length - frame_length) / frame_step)) + 1

pad_length = (num_frames - 1) * frame_step + frame_length
zeros = np.zeros(pad_length - signal_length)
padded_signal = np.concatenate((signal, zeros))

frames = []
for i in range(num_frames):
    start = i * frame_step
    end = start + frame_length
    frames.append(padded_signal[start:end])

frames = np.array(frames)

# Apply Hamming window
hamming = np.hamming(frame_length)
frames *= hamming

# =========================================
# 4. Energy-Based Voiced/Unvoiced Detection
# =========================================
energy = np.sum(frames ** 2, axis=1)
energy_threshold = 0.1 * np.max(energy)   # 10% of max energy

# =========================================
# 5. Autocorrelation-based Pitch Estimation
# =========================================
f0 = np.zeros(num_frames)

# Define pitch search range (human speech)
min_freq = 50    # Hz
max_freq = 400   # Hz

min_lag = int(sampling_rate / max_freq)
max_lag = int(sampling_rate / min_freq)

for i in range(num_frames):

    if energy[i] < energy_threshold:
        f0[i] = 0   # Unvoiced
        continue

    frame = frames[i]

    # Autocorrelation
    autocorr = np.correlate(frame, frame, mode='full')
    autocorr = autocorr[len(autocorr)//2:]   # Keep positive lags

    # Search for peak in pitch range
    search_region = autocorr[min_lag:max_lag]

    if len(search_region) == 0:
        f0[i] = 0
        continue

    peak_index = np.argmax(search_region)
    pitch_lag = peak_index + min_lag

    f0[i] = sampling_rate / pitch_lag

# =========================================
# 6. Time Axis
# =========================================
time_axis = np.arange(num_frames) * frame_step / sampling_rate

# Only plot voiced frames
voiced_indices = np.where(f0 > 0)

# =========================================
# 7. Plot Pitch Contour
# =========================================
plt.figure()
plt.plot(time_axis[voiced_indices], f0[voiced_indices])
plt.xlabel("Time (seconds)")
plt.ylabel("Fundamental Frequency F0 (Hz)")
plt.title("Pitch Contour (Voiced Frames Only)")
plt.grid()
plt.tight_layout()
plt.show()