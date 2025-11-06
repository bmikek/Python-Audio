import numpy as np
import librosa
import pyaudio
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import warnings
warnings.filterwarnings('ignore')

class GuitarTunerVisual:
    def __init__(self):
        self.sample_rate = 44100
        self.chunk_size = 4096
        self.fig, (self.ax_wave, self.ax_spec) = plt.subplots(2, 1, figsize=(12, 8))
        plt.subplots_adjust(hspace=0.5)
        
        # Note frequencies
        self.note_frequencies = {
            'E2': 82.41, 'A2': 110.00, 'D3': 146.83, 'G3': 196.00, 'B3': 246.94, 'E4': 329.63
        }
        
        self.audio_data = np.zeros(self.chunk_size)
        self.setup_plots()
        
    def setup_plots(self):
        """Setup the matplotlib plots"""
        # Waveform plot
        self.wave_line, = self.ax_wave.plot(np.arange(self.chunk_size), np.zeros(self.chunk_size))
        self.ax_wave.set_ylim(-1, 1)
        self.ax_wave.set_title('Guitar Input - Waveform')
        self.ax_wave.set_ylabel('Amplitude')
        self.ax_wave.grid(True)
        
        # Spectrum plot
        freqs = np.fft.rfftfreq(self.chunk_size, 1/self.sample_rate)
        self.spec_line, = self.ax_spec.plot(freqs, np.zeros(len(freqs)))
        self.ax_spec.set_xlim(50, 500)
        self.ax_spec.set_ylim(0, 100)
        self.ax_spec.set_title('Frequency Spectrum')
        self.ax_spec.set_xlabel('Frequency (Hz)')
        self.ax_spec.set_ylabel('Magnitude')
        self.ax_spec.grid(True)
        
        # Add note markers
        for note, freq in self.note_frequencies.items():
            self.ax_spec.axvline(x=freq, color='red', linestyle='--', alpha=0.7)
            self.ax_spec.text(freq, 90, note, rotation=90, verticalalignment='top')
        
        self.note_text = self.ax_spec.text(200, 80, 'Play a note!', fontsize=16, 
                                          bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow"))
    
    def update_plot(self, frame):
        """Update the plots with new audio data"""
        # Get audio data (in a real implementation, this would come from the microphone)
        # For demo purposes, we'll use synthetic data
        if not hasattr(self, 'p'):
            self.p = pyaudio.PyAudio()
            self.stream = self.p.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
        
        # Read audio data
        try:
            data = self.stream.read(self.chunk_size, exception_on_overflow=False)
            self.audio_data = np.frombuffer(data, dtype=np.float32)
        except:
            return self.wave_line, self.spec_line
        
        # Update waveform
        self.wave_line.set_ydata(self.audio_data)
        
        # Update spectrum
        fft_data = np.abs(np.fft.rfft(self.audio_data * np.hanning(len(self.audio_data))))
        fft_data = 20 * np.log10(fft_data + 1e-10)  # Convert to dB
        
        freqs = np.fft.rfftfreq(len(self.audio_data), 1/self.sample_rate)
        self.spec_line.set_ydata(fft_data)
        
        # Detect fundamental frequency
        if np.max(fft_data) > 40:  # Only if there's significant signal
            fundamental_idx = np.argmax(fft_data[(freqs > 50) & (freqs < 500)])
            fundamental_freq = freqs[(freqs > 50) & (freqs < 500)][fundamental_idx]
            
            # Find closest note
            closest_note = min(self.note_frequencies.items(), 
                             key=lambda x: abs(x[1] - fundamental_freq))
            
            self.note_text.set_text(f'Note: {closest_note[0]}\n{fundamental_freq:.1f} Hz')
        
        return self.wave_line, self.spec_line
    
    def start_visual_tuner(self):
        """Start the visual tuner"""
        print("Starting visual guitar tuner...")
        print("Play single notes on your guitar to see the detection!")
        
        self.ani = FuncAnimation(self.fig, self.update_plot, interval=50, blit=False)
        plt.show()
        
        # Cleanup
        if hasattr(self, 'stream'):
            self.stream.stop_stream()
            self.stream.close()
        if hasattr(self, 'p'):
            self.p.terminate()

# Simple version for quick testing
def quick_tune():
    """Simple version for quick note detection"""
    import sounddevice as sd
    
    print("Quick Tune - Play a guitar note...")
    
    # Record 2 seconds of audio
    duration = 2
    sample_rate = 44100
    
    print("Recording...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    print("Analyzing...")
    
    audio = audio.flatten()
    
    # Detect fundamental frequency
    f0 = librosa.yin(audio, fmin=50, fmax=500, sr=sample_rate)
    f0_clean = f0[~np.isnan(f0)]
    
    if len(f0_clean) > 0:
        fundamental_freq = np.median(f0_clean)
        
        note_frequencies = {
            'E2': 82.41, 'A2': 110.00, 'D3': 146.83, 'G3': 196.00, 'B3': 246.94, 'E4': 329.63
        }
        
        closest_note = min(note_frequencies.items(), key=lambda x: abs(x[1] - fundamental_freq))
        
        print(f"\n🎸 Detected Note: {closest_note[0]}")
        print(f"📊 Frequency: {fundamental_freq:.2f} Hz")
        print(f"🎯 Target: {closest_note[1]} Hz")
        print(f"📈 Difference: {fundamental_freq - closest_note[1]:.2f} Hz")
        
        if abs(fundamental_freq - closest_note[1]) < 1:
            print("✅ In tune!")
        elif fundamental_freq > closest_note[1]:
            print("📈 Slightly sharp")
        else:
            print("📉 Slightly flat")
    else:
        print("❌ No clear note detected. Try again.")

if __name__ == "__main__":
    # For quick testing:
    # quick_tune()
    
    # For full real-time detection:
    tuner = GuitarTuner()
    tuner.start_listening()
