import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.fftpack import dct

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
# 2. Pre-emphasis
# y[n] = x[n] - 0.97x[n-1]
# =========================================
pre_emphasis = 0.97
emphasized_signal = np.append(signal[0], signal[1:] - pre_emphasis * signal[:-1])

# =========================================
# 3. Framing (25ms, 10ms shift)
# =========================================
frame_size = 0.025
frame_stride = 0.01

frame_length = int(frame_size * sampling_rate)
frame_step = int(frame_stride * sampling_rate)

signal_length = len(emphasized_signal)
num_frames = int(np.ceil((signal_length - frame_length) / frame_step)) + 1

pad_length = (num_frames - 1) * frame_step + frame_length
zeros = np.zeros(pad_length - signal_length)
padded_signal = np.concatenate((emphasized_signal, zeros))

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
hamming = np.zeros(N)
for n in range(N):
    hamming[n] = 0.54 - 0.46 * np.cos((2 * np.pi * n) / (N - 1))

frames *= hamming

# =========================================
# 5. FFT and Power Spectrum
# =========================================
NFFT = 512
mag_frames = np.absolute(np.fft.rfft(frames, NFFT))
pow_frames = (1.0 / NFFT) * (mag_frames ** 2)

# =========================================
# 6. Mel Filterbank
# =========================================
num_filters = 26
low_freq_mel = 0
high_freq_mel = 2595 * np.log10(1 + (sampling_rate / 2) / 700)

mel_points = np.linspace(low_freq_mel, high_freq_mel, num_filters + 2)
hz_points = 700 * (10**(mel_points / 2595) - 1)

bin = np.floor((NFFT + 1) * hz_points / sampling_rate).astype(int)

fbank = np.zeros((num_filters, int(NFFT/2 + 1)))

for m in range(1, num_filters + 1):
    f_m_minus = bin[m - 1]
    f_m = bin[m]
    f_m_plus = bin[m + 1]

    for k in range(f_m_minus, f_m):
        fbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)

    for k in range(f_m, f_m_plus):
        fbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)

filter_banks = np.dot(pow_frames, fbank.T)

# =========================================
# 7. Log Compression
# =========================================
filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
log_fbank = np.log(filter_banks)

# =========================================
# 8. DCT → 13 MFCCs
# =========================================
num_ceps = 13
mfcc = dct(log_fbank, type=2, axis=1, norm='ortho')[:, :num_ceps]

print("\n\nMFCC shape (frames x 13):", mfcc.shape, "\n\n")

# =========================================
# 9. Plot MFCC Heatmap
# =========================================
plt.figure()
plt.imshow(mfcc.T, aspect='auto', origin='lower')
plt.colorbar(label="MFCC Coefficient Value")
plt.xlabel("Frame Index")
plt.ylabel("MFCC Coefficient Index")
plt.title("MFCC Heatmap (13 Coefficients)")
plt.tight_layout()
plt.show()