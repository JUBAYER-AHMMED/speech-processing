import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# =========================================
# 1. Read Audio File
# =========================================
file_path = "speech.wav"  # Change if needed
sampling_rate, signal = wavfile.read(file_path)

# Convert to mono if stereo
if len(signal.shape) == 2:
    signal = signal[:, 0]

# Normalize signal
signal = signal / np.max(np.abs(signal))

# =========================================
# 2. Framing Parameters
# =========================================
frame_size_ms = 25
frame_shift_ms = 10

frame_length = int(sampling_rate * frame_size_ms / 1000)
frame_step = int(sampling_rate * frame_shift_ms / 1000)

signal_length = len(signal)

# Number of frames
num_frames = int(np.ceil((signal_length - frame_length) / frame_step)) + 1

# Padding
pad_length = (num_frames - 1) * frame_step + frame_length
zeros = np.zeros(pad_length - signal_length)
padded_signal = np.concatenate((signal, zeros))

# =========================================
# 3. Create Frames
# =========================================
frames = []
for i in range(num_frames):
    start = i * frame_step
    end = start + frame_length
    frames.append(padded_signal[start:end])

frames = np.array(frames)

# =========================================
# 4. Apply Hamming Window
# =========================================
N = frame_length
hamming_window = np.zeros(N)

for n in range(N):
    hamming_window[n] = 0.54 - 0.46 * np.cos((2 * np.pi * n) / (N - 1))

windowed_frames = frames * hamming_window

# =========================================
# 5. STFT using rFFT (frame-wise)
# =========================================
stft_matrix = []

for frame in windowed_frames:
    spectrum = np.fft.rfft(frame)
    magnitude = np.abs(spectrum)
    stft_matrix.append(magnitude)

stft_matrix = np.array(stft_matrix)

# =========================================
# 6. Convert to dB Scale
# =========================================
epsilon = 1e-10  # to avoid log(0)
spectrogram_db = 20 * np.log10(stft_matrix + epsilon)

# =========================================
# 7. Time and Frequency Axes
# =========================================
time_axis = np.arange(num_frames) * frame_step / sampling_rate
freq_axis = np.fft.rfftfreq(frame_length, 1 / sampling_rate)

# =========================================
# 8. Plot Spectrogram
# =========================================
plt.figure()
plt.imshow(
    spectrogram_db.T,
    origin='lower',
    aspect='auto',
    extent=[time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]]
)

plt.colorbar(label="Magnitude (dB)")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")
plt.title("Spectrogram of Speech Signal")
plt.tight_layout()
plt.show()