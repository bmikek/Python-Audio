import pyaudio
import numpy as np
import scipy.fft
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time

class RealTimeFrequencyPlot:
    def __init__(self):
        # Microphone settings
        self.CHUNK = 1024 * 4
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 44100
        
        # Frequency analysis settings
        self.MAX_FREQ = 88200  # Maximum frequency to display
        self.MAGNITUDE_THRESHOLD = -1000 # Minimum magnitude to consider
        
        # Initialize PyAudio
        self.p = pyaudio.PyAudio()
        
        # Open microphone stream
        self.stream = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            output=False,
            frames_per_buffer=self.CHUNK
        )
        
        # Setup plot
        self.setup_plot()
        
        # Data storage
        self.freq_data = []
        self.mag_data = []
        self.peak_freq = 0
        self.peak_mag = 0
        
    def setup_plot(self):
        """Initialize the matplotlib plot"""
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8))
        plt.subplots_adjust(hspace=0.4)
        
        # Frequency spectrum plot
        self.freq_line, = self.ax1.plot([], [], 'b-', linewidth=1, alpha=0.7)
        self.peak_point, = self.ax1.plot([], [], 'ro', markersize=8, label='Peak Frequency')
        
        self.ax1.set_xlim(-self.MAX_FREQ, self.MAX_FREQ)
        self.ax1.set_ylim(0, 50000)
        self.ax1.set_xlabel('Frequency (Hz)')
        self.ax1.set_ylabel('Magnitude')
        self.ax1.set_title('Real-Time Frequency Spectrum')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.legend()
        
        # Text display for peak frequency
        self.peak_text = self.ax1.text(0.02, 0.95, '', transform=self.ax1.transAxes, 
                                      fontsize=12, verticalalignment='top',
                                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Time domain plot
        self.time = np.arange(self.CHUNK)
        self.time_line, = self.ax2.plot([], [], 'g-', linewidth=1, alpha=0.7)
        self.ax2.set_xlim(0, self.CHUNK)
        self.ax2.set_ylim(-32768, 32768)
        self.ax2.set_xlabel('Samples')
        self.ax2.set_ylabel('Amplitude')
        self.ax2.set_title('Time Domain Signal')
        self.ax2.grid(True, alpha=0.3)
        
        # Add some reference frequency lines (musical notes)
        self.add_reference_frequencies()
        
    def add_reference_frequencies(self):
        """Add reference lines for common frequencies"""
        reference_freqs = {
            'Low E (82Hz)': 82.41,
            'A (110Hz)': 110.00,
            'D (147Hz)': 146.83,
            'G (196Hz)': 196.00,
            'B (247Hz)': 246.94,
            'High E (330Hz)': 329.63,
            'A 440': 440.00,
            '1kHz': 1000
        }
        
        for label, freq in reference_freqs.items():
            if freq < self.MAX_FREQ:
                self.ax1.axvline(x=freq, color='red', linestyle='--', alpha=0.5)
                self.ax1.text(freq, self.ax1.get_ylim()[1] * 0.9, label, 
                             rotation=90, verticalalignment='top', fontsize=8)
    
    def get_audio_data(self):
        """Get and process audio data from microphone"""
        try:
            # Read audio data
            data = self.stream.read(self.CHUNK, exception_on_overflow=False)
            
            # Convert to numpy array
            data_np = np.frombuffer(data, dtype=np.int16)
            
            # Apply window function
            windowed = data_np * np.hanning(len(data_np))
            
            # Perform FFT
            fft_data = scipy.fft.fft(windowed)
            
            # Get frequencies and magnitudes
            freqs = scipy.fft.fftfreq(self.CHUNK, 1.0 / self.RATE)
            
            # Take only positive frequencies
            magnitudes = np.abs(fft_data[:self.CHUNK//2])
            freqs = freqs[:self.CHUNK//2]
            
            # Filter frequencies above our display limit
            mask = freqs <= self.MAX_FREQ
            self.freq_data = freqs[mask]
            self.mag_data = magnitudes[mask]
            
            # Find peak frequency
            if len(self.mag_data) > 0:
                peak_idx = np.argmax(self.mag_data)
                self.peak_freq = self.freq_data[peak_idx]
                self.peak_mag = self.mag_data[peak_idx]
            
            return data_np, self.freq_data, self.mag_data
            
        except Exception as e:
            print(f"Error processing audio: {e}")
            return np.zeros(self.CHUNK), np.array([]), np.array([])
    
    def update_plot(self, frame):
        """Update the plot with new data"""
        # Get new audio data
        time_data, freq_data, mag_data = self.get_audio_data()
        
        # Update frequency plot
        if len(freq_data) > 0 and len(mag_data) > 0:
            self.freq_line.set_data(freq_data, mag_data)
            self.peak_point.set_data([self.peak_freq], [self.peak_mag])
            
            # Update peak frequency text
            self.peak_text.set_text(f'Peak: {self.peak_freq:.1f} Hz\nMagnitude: {self.peak_mag:.0f}')
        
        # Update time domain plot
        self.time_line.set_data(self.time, time_data)
        
        return self.freq_line, self.peak_point, self.peak_text, self.time_line
    
    def start(self):
        """Start the real-time plotting"""
        print(f"Starting real-time frequency analyzer...")
        print(f"Sampling rate: {self.RATE} Hz")
        print(f"Buffer size: {self.CHUNK} samples")
        print(f"Displaying frequencies up to: {self.MAX_FREQ} Hz")
        print("Press Ctrl+C in the console to stop")
        
        # Create animation
        self.ani = FuncAnimation(self.fig, self.update_plot, interval=50, 
                               blit=False, cache_frame_data=False)
        
        try:
            plt.show()
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()
        print("Audio resources released")

# Simple version without class (closer to original code)
def simple_frequency_plot():
    """Simpler version that's closer to your original code structure"""
    import pyaudio
    import numpy as np
    import scipy.fft
    import matplotlib.pyplot as plt
    
    # Your original settings
    CHUNK = 1024 * 4
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = 44100
    MAX_FREQ = 2*44100
    
    p = pyaudio.PyAudio()
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        output=False,
        frames_per_buffer=CHUNK
    )
    
    # Setup plot
    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 6))
    line, = ax.plot([], [], 'b-')
    peak_point, = ax.plot([], [], 'ro', markersize=10)
    
    ax.set_xlim(-MAX_FREQ, MAX_FREQ)
    ax.set_ylim(0, 50000)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude')
    ax.set_title('Real-Time Frequency Spectrum')
    ax.grid(True)
    
    print("Starting simple frequency plot...")
    print("Close the plot window to stop")
    
    try:
        while plt.fignum_exists(fig.number):
            # Read and process audio
            data = stream.read(CHUNK, exception_on_overflow=False)
            data_np = np.frombuffer(data, dtype=np.int16)
            windowed = data_np * np.hanning(len(data_np))
            
            fft_data = scipy.fft.fft(windowed)
            freqs = scipy.fft.fftfreq(CHUNK, 1.0 / RATE)
            
            magnitudes = np.abs(fft_data[:CHUNK//2])
            freqs = freqs[:CHUNK//2]
            
            # Filter for display range
            mask = freqs <= MAX_FREQ
            display_freqs = freqs[mask]
            display_mags = magnitudes[mask]
            
            # Find peak
            if len(display_mags) > 0:
                peak_idx = np.argmax(display_mags)
                peak_freq = display_freqs[peak_idx]
                peak_mag = display_mags[peak_idx]
                
                # Update plot
                line.set_data(display_freqs, display_mags)
                peak_point.set_data([peak_freq], [peak_mag])
                
                # Update title with peak info
                ax.set_title(f'Real-Time Frequency Spectrum - Peak: {peak_freq:.1f} Hz')
            
            plt.pause(0.01)
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        plt.ioff()
        print("Stopped")

if __name__ == "__main__":
    # Run the full featured version
    #app = RealTimeFrequencyPlot()
    #app.start()
    
    # Uncomment below to run the simpler version
    simple_frequency_plot()
