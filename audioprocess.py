import pyaudio
import numpy as np
import scipy.fft

# Microphone settings
CHUNK = 1024 * 4          # Samples per buffer
FORMAT = pyaudio.paInt16  # Audio format (16-bit PCM)
CHANNELS = 1              # Single channel for microphone
RATE = 44100              # Samples per second (44.1kHz)

# Frequency to detect
TARGET_FREQ = 1000        # The frequency we want to detect
TOLERANCE = 50            # How close we need to be (in Hz)

# Initialize PyAudio
p = pyaudio.PyAudio()

# Open microphone stream
stream = p.open(
    format=FORMAT,
    channels=CHANNELS,
    rate=RATE,
    input=True,
    output=False,
    frames_per_buffer=CHUNK
)

print("Listening for {} Hz...".format(TARGET_FREQ))

try:
    while True:
        # Read audio data from the stream
        data = stream.read(CHUNK, exception_on_overflow=False)
        
        # Convert the data from bytes to a numpy array of integers
        data_np = np.frombuffer(data, dtype=np.int16)
        
        # Apply a window function to the data to reduce spectral leakage
        windowed = data_np * np.hanning(len(data_np))
        
        # Perform the FFT - transforms sound from time domain to frequency domain
        fft_data = scipy.fft.fft(windowed)
        
        # Get the frequencies corresponding to the FFT output
        freqs = scipy.fft.fftfreq(CHUNK, 1.0 / RATE)
        
        # Take only the positive frequencies (first half)
        magnitudes = np.abs(fft_data[:CHUNK//2])
        freqs = freqs[:CHUNK//2]
        
        # Find the frequency with the highest magnitude (peak)
        peak_index = np.argmax(magnitudes)
        peak_freq = freqs[peak_index]
        peak_mag = magnitudes[peak_index]
        
        # Check if the peak frequency is our target frequency
        # Also, check if the magnitude is above a threshold to avoid noise
        if abs(peak_freq - TARGET_FREQ) < TOLERANCE and peak_mag > 10000:
            print(f"*** DETECTED! Peak at {peak_freq:.0f} Hz ***")
        # Optional: Uncomment the line below to see the peak frequency constantly
        # else:
        #    print(f"Peak at {peak_freq:.0f} Hz", end='\r')

except KeyboardInterrupt:
    print("\nStopping...")

# Clean up
stream.stop_stream()
stream.close()
p.terminate()
