import numpy as np
import scipy.fft
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import wave
import os

class WavFrequencyAnalyzer:
    def __init__(self, audio_file):
        self.audio_file = audio_file
        self.current_frame = 0
        self.is_playing = True
        
        # Analysis settings
        self.CHUNK = 1024 * 4  # Analysis window size
        self.MAX_FREQ = 5000   # Maximum frequency to display
        
        # Load WAV file
        self.setup_wav_file()
        
        # Setup plot
        self.setup_plot()
        
    def setup_wav_file(self):
        """Load and setup WAV file for analysis"""
        try:
            self.wav_file = wave.open(self.audio_file, 'rb')
            self.wav_rate = self.wav_file.getframerate()
            self.wav_channels = self.wav_file.getnchannels()
            self.total_frames = self.wav_file.getnframes()
            
            # Read all frames
            wav_data = self.wav_file.readframes(self.total_frames)
            self.wav_file.close()
            
            # Convert to numpy array based on sample width
            if self.wav_file.getsampwidth() == 2:
                dtype = np.int16
            elif self.wav_file.getsampwidth() == 4:
                dtype = np.int32
            else:
                dtype = np.int8
                
            audio_data = np.frombuffer(wav_data, dtype=dtype)
            
            # Convert to mono if stereo
            if self.wav_channels == 2:
                audio_data = audio_data.reshape(-1, 2)
                audio_data = audio_data.mean(axis=1).astype(dtype)  # Convert to mono
                
            self.wav_frames = audio_data
            self.total_frames = len(audio_data)
            
            print(f"WAV file loaded: {os.path.basename(self.audio_file)}")
            print(f"Sample rate: {self.wav_rate} Hz")
            print(f"Channels: {self.wav_channels} (converted to mono)")
            print(f"Total frames: {self.total_frames}")
            print(f"Duration: {self.total_frames / self.wav_rate:.2f} seconds")
            print(f"Analysis window: {self.CHUNK} samples ({self.CHUNK/self.wav_rate*1000:.1f} ms)")
            
        except Exception as e:
            print(f"Error loading WAV file: {e}")
            raise
    
    def setup_plot(self):
        """Initialize the matplotlib plot"""
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(14, 10))
        plt.subplots_adjust(hspace=0.4)
        
        # Frequency spectrum plot
        self.freq_line, = self.ax1.plot([], [], 'b-', linewidth=1.5, alpha=0.8)
        self.peak_point, = self.ax1.plot([], [], 'ro', markersize=10, label='Peak Frequency')
        
        self.ax1.set_xlim(0, self.MAX_FREQ)
        self.ax1.set_ylim(0, 50000)
        self.ax1.set_xlabel('Frequency (Hz)')
        self.ax1.set_ylabel('Magnitude')
        self.ax1.set_title(f'Frequency Spectrum - {os.path.basename(self.audio_file)}')
        self.ax1.grid(True, alpha=0.3)
        self.ax1.legend()
        
        # Information text
        self.info_text = self.ax1.text(0.02, 0.95, '', transform=self.ax1.transAxes, 
                                      fontsize=11, verticalalignment='top',
                                      bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # Time domain plot
        self.time_line, = self.ax2.plot([], [], 'g-', linewidth=1, alpha=0.8)
        self.ax2.set_xlim(0, self.CHUNK)
        self.ax2.set_ylim(np.min(self.wav_frames), np.max(self.wav_frames))
        self.ax2.set_xlabel('Samples')
        self.ax2.set_ylabel('Amplitude')
        self.ax2.set_title('Time Domain Signal')
        self.ax2.grid(True, alpha=0.3)
        
        # Progress indicator
        self.progress_line = self.ax2.axvline(x=0, color='red', linewidth=3, alpha=0.8, label='Current Position')
        self.ax2.legend()
        
        # Add musical note references
        self.add_reference_frequencies()
        
    def add_reference_frequencies(self):
        """Add reference lines for common musical frequencies"""
        reference_freqs = {
            'E2': 82.41,    # Guitar Low E
            'A2': 110.00,   # Guitar A
            'D3': 146.83,   # Guitar D
            'G3': 196.00,   # Guitar G
            'B3': 246.94,   # Guitar B
            'E4': 329.63,   # Guitar High E
            'A4': 440.00,   # Standard tuning
            'C5': 523.25,   # Middle C
            '1k': 1000.00,  # 1 kHz reference
        }
        
        for note, freq in reference_freqs.items():
            if freq < self.MAX_FREQ:
                self.ax1.axvline(x=freq, color='red', linestyle='--', alpha=0.4)
                self.ax1.text(freq, self.ax1.get_ylim()[1] * 0.85, note, 
                             rotation=90, verticalalignment='top', fontsize=9, alpha=0.7,
                             bbox=dict(boxstyle="round,pad=0.1", facecolor="yellow", alpha=0.3))
    
    def get_audio_chunk(self):
        """Get next chunk of audio data from WAV file"""
        if self.current_frame >= self.total_frames:
            self.is_playing = False
            return None
        
        start_idx = self.current_frame
        end_idx = min(self.current_frame + self.CHUNK, self.total_frames)
        
        chunk_data = self.wav_frames[start_idx:end_idx]
        
        # Pad with zeros if we're at the end of the file
        if len(chunk_data) < self.CHUNK:
            chunk_data = np.pad(chunk_data, (0, self.CHUNK - len(chunk_data)))
        
        self.current_frame += self.CHUNK
        return chunk_data
    
    def process_audio_chunk(self, audio_chunk):
        """Process audio chunk and return frequency analysis"""
        if audio_chunk is None or len(audio_chunk) == 0:
            return np.array([]), np.array([]), 0, 0
        
        # Apply window function to reduce spectral leakage
        windowed = audio_chunk * np.hanning(len(audio_chunk))
        
        # Perform FFT
        fft_data = scipy.fft.fft(windowed)
        
        # Get frequencies and magnitudes
        freqs = scipy.fft.fftfreq(len(audio_chunk), 1.0 / self.wav_rate)
        
        # Take only positive frequencies
        magnitudes = np.abs(fft_data[:len(audio_chunk)//2])
        freqs = freqs[:len(audio_chunk)//2]
        
        # Filter frequencies above our display limit
        mask = freqs <= self.MAX_FREQ
        freq_data = freqs[mask]
        mag_data = magnitudes[mask]
        
        # Find peak frequency
        peak_freq = 0
        peak_mag = 0
        if len(mag_data) > 0:
            peak_idx = np.argmax(mag_data)
            peak_freq = freq_data[peak_idx]
            peak_mag = mag_data[peak_idx]
        
        return freq_data, mag_data, peak_freq, peak_mag
    
    def update_plot(self, frame):
        """Update the plot with new data"""
        if not self.is_playing:
            plt.close()
            return
        
        # Get next audio chunk
        audio_chunk = self.get_audio_chunk()
        
        if audio_chunk is None:
            self.is_playing = False
            return self.freq_line, self.peak_point, self.info_text, self.time_line, self.progress_line
        
        # Process the audio chunk
        freq_data, mag_data, peak_freq, peak_mag = self.process_audio_chunk(audio_chunk)
        
        # Update frequency plot
        if len(freq_data) > 0 and len(mag_data) > 0:
            self.freq_line.set_data(freq_data, mag_data)
            self.peak_point.set_data([peak_freq], [peak_mag])
        
        # Update time domain plot
        time_indices = np.arange(len(audio_chunk))
        self.time_line.set_data(time_indices, audio_chunk)
        
        # Update progress line
        progress_pos = (self.current_frame % self.CHUNK) if self.current_frame < self.total_frames else self.CHUNK
        self.progress_line.set_xdata([progress_pos, progress_pos])
        
        # Update information text
        current_time = self.current_frame / self.wav_rate
        total_time = self.total_frames / self.wav_rate
        progress_percent = (self.current_frame / self.total_frames) * 100
        
        info_str = (f'Peak: {peak_freq:.1f} Hz\n'
                   f'Magnitude: {peak_mag:.0f}\n'
                   f'Time: {current_time:.1f}s / {total_time:.1f}s\n'
                   f'Progress: {progress_percent:.1f}%')
        
        self.info_text.set_text(info_str)
        
        return self.freq_line, self.peak_point, self.info_text, self.time_line, self.progress_line
    
    def start_analysis(self):
        """Start the WAV file analysis"""
        print(f"\nStarting analysis of {os.path.basename(self.audio_file)}...")
        print("Close the plot window to stop early")
        
        # Calculate animation interval for real-time playback
        chunk_duration = self.CHUNK / self.wav_rate  # Duration of each chunk in seconds
        interval = chunk_duration * 1000  # Convert to milliseconds
        
        # Create animation
        self.ani = FuncAnimation(
            self.fig, 
            self.update_plot, 
            interval=interval, 
            blit=False, 
            cache_frame_data=False,
            repeat=False
        )
        
        try:
            plt.show()
        except:
            pass
        
        print("Analysis completed!")

def analyze_wav_file(file_path):
    """Convenience function to analyze a WAV file"""
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found!")
        return
    
    if not file_path.lower().endswith('.wav'):
        print(f"Error: '{file_path}' is not a WAV file!")
        return
    
    try:
        analyzer = WavFrequencyAnalyzer(file_path)
        analyzer.start_analysis()
    except Exception as e:
        print(f"Error analyzing file: {e}")

# Example usage
if __name__ == "__main__":
    # You can specify your WAV file path here
    wav_file_path = "/Users/brend/Downloads/audio_resources_violin_c.wav"  # Change this to your WAV file path
    
    # Or use a file dialog to choose a file
    try:
        from tkinter import Tk
        from tkinter.filedialog import askopenfilename
        
        print("Please select a WAV file to analyze...")
        Tk().withdraw()  # Hide the root window
        wav_file_path = askopenfilename(
            title="Select WAV file",
            filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
        )
        
        if not wav_file_path:
            print("No file selected. Exiting.")
            exit()
            
    except ImportError:
        print("Tkinter not available. Please specify the file path in the code.")
        # If no file dialog, use the hardcoded path
        if not os.path.exists(wav_file_path):
            print(f"Please edit the code and set 'wav_file_path' to your WAV file location.")
            exit()
    
    analyze_wav_file(wav_file_path)
