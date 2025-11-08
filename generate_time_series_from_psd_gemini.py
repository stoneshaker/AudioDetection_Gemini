import numpy as np
import matplotlib.pyplot as plt

def generate_time_series_from_psd(psd_values, sampling_rate, target_rms=None, num_samples=None):
    """
    Generates a stochastic time series from a one-sided Power Spectral Density (PSD)
    and optionally scales it to match a target RMS amplitude.

    Args:
        psd_values (np.ndarray): Array of one-sided PSD values corresponding to 
                                 non-negative frequencies (including 0 Hz).
        sampling_rate (float): The sampling rate (Fs) in Hz.
        target_rms (float, optional): The desired RMS amplitude of the output time series.
                                      If None, no scaling is applied.
        num_samples (int, optional): The desired length of the time series (N). 
                                     If None, N is inferred as 2 * (len(psd_values) - 1).

    Returns:
        np.ndarray: The generated and potentially scaled time series.
    """
    
    M = len(psd_values) 
    
    if num_samples is None:
        N = 2 * (M - 1) 
    else:
        N = num_samples
        
    M_expected = N // 2 + 1 
    
    if M != M_expected:
        raise ValueError(f"Input psd_values length ({M}) does not match the required length ({M_expected}) for a time series of length {N}.")

    # Calculate frequency resolution (df)
    df = sampling_rate / N
    
    # --- Part 1: Signal Generation (Same as before) ---
    
    # Convert PSD to Amplitude Spectrum Squared (|X_k|^2)
    X_mag_sq = np.zeros(M)
    X_mag_sq[0] = psd_values[0] * N * df                  # DC
    X_mag_sq[1:M-1] = psd_values[1:M-1] * N * df / 2.0    # Positive frequencies
    
    if N % 2 == 0 and M == N // 2 + 1:
        X_mag_sq[-1] = psd_values[-1] * N * df            # Nyquist
    
    A_k = np.sqrt(X_mag_sq)
    
    # Generate random phase
    np.random.seed() 
    phase_k = np.random.uniform(0, 2 * np.pi, M)
    
    # Construct the complex spectrum (X_k) and enforce reality for DC/Nyquist
    X_k = A_k * np.exp(1j * phase_k)
    X_k[0] = np.real(X_k[0]) 
    if N % 2 == 0 and M == N // 2 + 1:
        X_k[-1] = np.real(X_k[-1])
        
    # Perform the IFFT 
    time_series = np.fft.irfft(X_k, n=N)

    # --- Part 2: RMS Scaling (New Addition) ---

    if target_rms is not None:
        # Calculate the theoretical RMS from the input PSD (Parseval's)
        # RMS_theoretical^2 = Sum(P_k * df) 
        rms_theoretical_sq = np.sum(psd_values * df)
        rms_theoretical = np.sqrt(rms_theoretical_sq)
        
        # Calculate the actual RMS of the generated signal
        rms_actual = np.std(time_series) 
        
        # NOTE: For zero-mean signals (which this generated time series should be,
        # given the DC component is small), RMS is equal to the Standard Deviation (STD).

        # Scaling factor: scale_factor = Target_RMS / Actual_RMS
        if rms_actual > 1e-9: # Avoid division by zero for an essentially zero signal
            scaling_factor = target_rms / rms_actual
            time_series *= scaling_factor
            print(f"  -> Scaled signal: Original RMS={rms_actual:.4f}, Target RMS={target_rms:.4f}")
        else:
            print("  -> Warning: Generated signal has near-zero RMS. Cannot scale.")
            
    return time_series

# ----------------------------------------------------------------------
## 📊 Example Usage with Target RMS
# ----------------------------------------------------------------------

# 1. Define Parameters
FS = 50000.0          # Sampling Rate in Hz (Fs)
T_DURATION = 5.0  # Duration in seconds
N = int(FS * T_DURATION) # Total number of samples (1000)
M = N // 2 + 1     # Required length of the one-sided PSD array (501)
TARGET_RMS = 10.0   # **NEW: Set the desired RMS amplitude**

# 2. Define the Discrete Frequency Axis
frequencies = np.linspace(0, FS/2, M) 
df = FS / N 

# 3. Create a Discrete PSD Array (Same example as before)
psd_discrete = np.ones(M) * 0.001 
psd_discrete[(frequencies >= 4.5) & (frequencies <= 5.5)] = 5.0 # Sharp peak at 5 Hz
psd_discrete[(frequencies >= 11.0) & (frequencies <= 13.0)] = 1.5 # Broader peak around 12 Hz
psd_discrete[0] = 1e-6 # DC component near zero

prop_freq = 100 # Hz
prop_amp = 0.00001 # Pa
noise_dB = 60
bandwidth = 40 # Hz
#freq = [20,80,150,200,350,2000]
#amp = [0.01,0.04,0.001,0.001,0.04,0.007042]
freq = [20,prop_freq-bandwidth,prop_freq-bandwidth/2,prop_freq+bandwidth/2,prop_freq+bandwidth,4*prop_freq-bandwidth,4*prop_freq-bandwidth/2,4*prop_freq+bandwidth/2,4*prop_freq+bandwidth,2000]
amp = [1e-9,1e-9,prop_amp,prop_amp,1e-9,1e-9,prop_amp/2,prop_amp/2,1e-9,1e-9]

print(f"Target RMS for the Time Series: {TARGET_RMS}")

# 4. Generate and Scale the time series
time_series_data = generate_time_series_from_psd(psd_discrete, FS, target_rms=TARGET_RMS, num_samples=N)

# 5. Verification
final_rms = np.std(time_series_data)
print(f"Final generated signal RMS (STD): {final_rms:.4f}")
time = np.arange(N) / FS

# Plotting (Verification)
plt.figure(figsize=(12, 8))

# Plot 1: Time Series
plt.subplot(2, 1, 1)
plt.plot(time, time_series_data, linewidth=0.5)
plt.title(f'Generated Time Series (Target RMS: {TARGET_RMS})')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.grid(True)

# Plot 2: PSD Comparison
plt.subplot(2, 1, 2)
plt.loglog(frequencies, psd_discrete, label='Target Discrete PSD', linewidth=2)
psd_check, freq_check = plt.psd(time_series_data, NFFT=N, Fs=FS, noverlap=0, scale_by_freq=True, sides='onesided')
plt.loglog(freq_check, psd_check, 'r--', label='Generated Time Series PSD (Check)', alpha=0.7)
plt.loglog(freq,amp,label='Specified PSD')

plt.title('Power Spectral Density (Target vs. Check)')
plt.xlabel('Frequency (Hz)')
plt.ylabel('PSD (unit$^2$/Hz)')
plt.xlim(10, 2000) 
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()