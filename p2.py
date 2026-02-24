import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# =========================================
# 1. Read Audio File
# =========================================
file_path = "speech.wav"   # Change if needed
sampling_rate, signal = wavfile.read(file_path)

# Convert to mono if stereo
if len(signal.shape) == 2:
    signal = signal[:, 0]

# Normalize signal (optional but recommended)
signal = signal / np.max(np.abs(signal))

# =========================================
# 2. Define Frame Parameters
# =========================================
frame_size_ms = 25      # 25 milliseconds
frame_shift_ms = 10     # 10 milliseconds

frame_length = int(sampling_rate * frame_size_ms / 1000)
frame_step = int(sampling_rate * frame_shift_ms / 1000)

signal_length = len(signal)

# =========================================
# 3. Calculate Number of Frames
# =========================================
num_frames = int(np.ceil((signal_length - frame_length) / frame_step)) + 1

# Padding if necessary
pad_length = (num_frames - 1) * frame_step + frame_length
zeros = np.zeros(pad_length - signal_length)
padded_signal = np.concatenate((signal, zeros))

print("===== Framing Information =====")
print("Sampling Rate:", sampling_rate, "Hz")
print("Frame Length:", frame_length, "samples")
print("Frame Step:", frame_step, "samples")
print("Total Number of Frames:", num_frames)

# =========================================
# 4. Create Frames
# =========================================
frames = []

for i in range(num_frames):
    start = i * frame_step
    end = start + frame_length
    frames.append(padded_signal[start:end])

frames = np.array(frames)

# =========================================
# 5. Hamming Window (From Scratch)
#    w[n] = 0.54 - 0.46 cos(2πn/(N-1))
# =========================================
N = frame_length
hamming_window = np.zeros(N)

for n in range(N):
    hamming_window[n] = 0.54 - 0.46 * np.cos((2 * np.pi * n) / (N - 1))

# Apply window to each frame
windowed_frames = frames * hamming_window

# =========================================
# 6. Plot One Sample Frame (Before & After)
# =========================================
sample_index = 10   # You can change this

plt.figure()
plt.plot(frames[sample_index])
plt.title("Sample Frame Before Windowing")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.grid()
plt.tight_layout()
plt.show()

plt.figure()
plt.plot(windowed_frames[sample_index])
plt.title("Sample Frame After Hamming Window")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.grid()
plt.tight_layout()
plt.show()