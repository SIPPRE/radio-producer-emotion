import torch
import torchaudio
import librosa
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.dates as mdates
from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor
import numpy as np
import os
import pandas as pd
from scipy.signal import medfilt
import noisereduce as nr
import warnings
from IPython.display import Audio
from datetime import datetime, timedelta
warnings.filterwarnings('ignore')

# ===== CONFIGURABLE PARAMETERS =====
# Adjust these parameters based on your specific needs
WINDOW_SIZE_SECONDS = 5
HOP_LENGTH_SECONDS = 1
SMOOTHING_WINDOW = 5
SPEECH_THRESHOLD = 0.001  # Lowered from 0.01 to detect softer speech
HIGH_AROUSAL_THRESHOLD = 0.8
HIGH_VALENCE_THRESHOLD = 0.8
TENSION_AROUSAL_THRESHOLD = 0.7
TENSION_VALENCE_THRESHOLD = 0.3
MODEL_NAME = 'audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim'
# ==================================

def format_time(seconds):
    """Convert seconds to HH:MM:SS format"""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    else:
        return f"{minutes}:{seconds:02d}"

def seconds_formatter(x, pos):
    """Format seconds as HH:MM:SS for plot ticks"""
    return format_time(x)

def load_game_events(filename):
    """Load game events from a CSV file with columns: time, label, color"""
    try:
        events_df = pd.read_csv(filename)
        return [(row['time'], row['label'], row['color']) 
                for _, row in events_df.iterrows()]
    except:
        print(f"No game events file found at {filename}. Continuing without events.")
        return []  # Return empty list if file doesn't exist

def play_segment(audio_data, sr, time, duration=10):
    """Play a segment of audio around the specified time"""
    start_sample = int(time * sr)
    end_sample = min(start_sample + int(duration * sr), len(audio_data))
    segment = audio_data[start_sample:end_sample]
    return Audio(data=segment, rate=sr)

def has_speech(audio_segment, threshold=SPEECH_THRESHOLD):
    """Check if an audio segment contains speech based on energy threshold"""
    energy = np.mean(np.abs(audio_segment))
    return energy > threshold

def extract_acoustic_features(segment, sr):
    """Extract additional acoustic features from audio segment"""
    features = {}
    
    # Volume (RMS energy)
    features['volume'] = librosa.feature.rms(y=segment)[0].mean()
    
    # Pitch
    pitches, magnitudes = librosa.piptrack(y=segment, sr=sr)
    pitches_flat = pitches.flatten()
    mag_flat = magnitudes.flatten()
    
    # Filter out zero pitches and get pitch with highest magnitude
    positive_pitch_indices = pitches_flat > 0
    if np.any(positive_pitch_indices):
        cleaned_pitches = pitches_flat[positive_pitch_indices]
        cleaned_mags = mag_flat[positive_pitch_indices]
        features['pitch'] = cleaned_pitches[np.argmax(cleaned_mags)]
        features['mean_pitch'] = np.mean(cleaned_pitches)
    else:
        features['pitch'] = 0
        features['mean_pitch'] = 0
    
    # Spectral centroid (brightness)
    features['spectral_centroid'] = np.mean(librosa.feature.spectral_centroid(y=segment, sr=sr)[0])
    
    # Spectral contrast (voice vs. background)
    spec_contrast = librosa.feature.spectral_contrast(y=segment, sr=sr)
    features['spectral_contrast'] = np.mean(spec_contrast)
    
    # Spectral rolloff
    features['rolloff'] = np.mean(librosa.feature.spectral_rolloff(y=segment, sr=sr)[0])
    
    return features

def add_game_events(ax, events):
    """Add vertical lines for important game events"""
    for time, label, color in events:
        ax.axvline(x=time, color=color, linestyle='--', alpha=0.7)
        ax.text(time, 1.05, label, rotation=90, color=color)

def detect_emotion_trends(df, window_size=5):
    """Detect increasing/decreasing trends in emotions"""
    for dimension in ['arousal', 'dominance', 'valence']:
        # Calculate rolling slope (trend)
        df[f'{dimension}_trend'] = df[dimension].rolling(window=window_size).apply(
            lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) > 3 else 0
        )
    return df

def create_correlation_plot(emotion_df, output_file='volume_arousal_correlation.png'):
    """Create an improved correlation plot between volume and arousal"""
    plt.figure(figsize=(10, 8))
    
    # Create the scatter plot with better axis ranges
    plt.scatter(emotion_df['volume'], emotion_df['arousal'], 
               color='darkred', alpha=0.7, s=50)
    
    # Add color coding by time (to show progression)
    # Normalize time for color mapping
    norm_time = (emotion_df['time'] - emotion_df['time'].min()) / \
               (emotion_df['time'].max() - emotion_df['time'].min())
    
    plt.scatter(emotion_df['volume'], emotion_df['arousal'], 
               c=norm_time, cmap='viridis', alpha=0.8, s=60)
    cbar = plt.colorbar(label='Time progression')
    
    # Add custom time labels to the colorbar
    tick_locs = np.linspace(0, 1, 5)
    tick_times = np.linspace(emotion_df['time'].min(), emotion_df['time'].max(), 5)
    tick_labels = [format_time(t) for t in tick_times]
    cbar.set_ticks(tick_locs)
    cbar.set_ticklabels(tick_labels)
    
    # Improve visibility of points
    plt.xlim(emotion_df['volume'].min() * 0.95, emotion_df['volume'].max() * 1.05)
    plt.ylim(0, 1.05)
    
    # Add linear regression line to show trend
    z = np.polyfit(emotion_df['volume'], emotion_df['arousal'], 1)
    p = np.poly1d(z)
    plt.plot(sorted(emotion_df['volume']), 
            p(sorted(emotion_df['volume'])), 
            "r--", linewidth=2)
    
    # Calculate correlation coefficient
    corr = emotion_df['volume'].corr(emotion_df['arousal'])
    plt.annotate(f"Correlation: {corr:.2f}", 
                xy=(0.05, 0.95), xycoords='axes fraction', 
                fontsize=12, ha='left', va='top',
                bbox=dict(boxstyle='round', fc='white', alpha=0.7))
    
    # Add regression equation
    equation = f"y = {z[0]:.2f}x + {z[1]:.2f}"
    plt.annotate(equation, 
                xy=(0.05, 0.89), xycoords='axes fraction', 
                fontsize=12, ha='left', va='top',
                bbox=dict(boxstyle='round', fc='white', alpha=0.7))
    
    # Add title and labels
    plt.title("Correlation: Volume vs. Arousal", fontsize=16)
    plt.xlabel("Volume (RMS Energy)", fontsize=14)
    plt.ylabel("Arousal Score", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(output_file, dpi=300)
    print(f"Saved correlation plot to '{output_file}'")
    
    # Create a time-based plot showing both metrics together
    plt.figure(figsize=(14, 6))
    
    # Add time-based multi-series plot 
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    
    # Plot arousal on left axis
    lns1 = ax1.plot(emotion_df['time'], emotion_df['arousal'], 
                   color='red', linewidth=2, label='Arousal')
    ax1.set_ylabel('Arousal Score', color='red', fontsize=14)
    ax1.tick_params(axis='y', labelcolor='red')
    ax1.set_ylim(0, 1.05)
    
    # Plot volume on right axis
    lns2 = ax2.plot(emotion_df['time'], emotion_df['volume'], 
                   color='blue', linewidth=2, label='Volume')
    ax2.set_ylabel('Volume (RMS Energy)', color='blue', fontsize=14)
    ax2.tick_params(axis='y', labelcolor='blue')
    
    # Format x-axis with time labels
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
    plt.xticks(rotation=45)
    
    # Add title and labels
    plt.title("Volume and Arousal Over Time", fontsize=16)
    plt.xlabel("Time (HH:MM:SS)", fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add combined legend
    lns = lns1 + lns2
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper right')
    
    plt.tight_layout()
    plt.savefig('volume_arousal_time_series.png', dpi=300)
    print("Saved volume-arousal time series plot to 'volume_arousal_time_series.png'")

def analyze_sportscaster_emotions(file_path, game_events_file=None):
    """Main function to analyze sportscaster emotions from audio file"""
    print(f"Starting analysis of: {file_path}")
    
    # Load pretrained SER model and feature extractor
    print(f"Loading emotion recognition model: {MODEL_NAME}")
    model = AutoModelForAudioClassification.from_pretrained(MODEL_NAME)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()
    
    # Get emotion labels
    emotion_labels = list(model.config.id2label.values())
    print(f"Emotion dimensions: {emotion_labels}")
    
    # Load audio file
    print(f"Loading audio file: {file_path}")
    y, sr = librosa.load(file_path, sr=16000)
    duration = librosa.get_duration(y=y, sr=sr)
    print(f"Audio duration: {format_time(duration)} (HH:MM:SS)")
    
    # Apply noise reduction
    print("Applying noise reduction to improve speech clarity...")
    y_reduced = nr.reduce_noise(y=y, sr=sr)
    
    # Create overlapping windows
    window_size = int(WINDOW_SIZE_SECONDS * sr)
    hop_length = int(HOP_LENGTH_SECONDS * sr)
    print(f"Using {WINDOW_SIZE_SECONDS}-second windows with {HOP_LENGTH_SECONDS}-second stride")
    
    # Create segments
    segments = []
    timestamps = []
    for i in range(0, len(y_reduced) - window_size + hop_length, hop_length):
        if i + window_size <= len(y_reduced):
            segments.append(y_reduced[i:i+window_size])
            timestamps.append(i / sr)  # Convert to seconds
    
    print(f'Total segments: {len(segments)}')
    
    # Calculate and print energy distribution to help set threshold
    energies = [np.mean(np.abs(segment)) for segment in segments]
    min_energy = min(energies)
    max_energy = max(energies)
    mean_energy = np.mean(energies)
    median_energy = np.median(energies)
    
    print(f"Audio energy statistics:")
    print(f"- Min energy: {min_energy:.6f}")
    print(f"- Max energy: {max_energy:.6f}")
    print(f"- Mean energy: {mean_energy:.6f}")
    print(f"- Median energy: {median_energy:.6f}")
    print(f"- Current speech threshold: {SPEECH_THRESHOLD:.6f}")
    
    # Automatically adjust threshold if needed
    adjusted_threshold = min_energy * 1.1  # Just slightly above minimum
    if adjusted_threshold < SPEECH_THRESHOLD:
        print(f"Adjusting speech threshold to {adjusted_threshold:.6f} based on audio characteristics")
        speech_threshold = adjusted_threshold
    else:
        speech_threshold = SPEECH_THRESHOLD
    
    # Count segments with speech
    speech_segments = sum(1 for segment in segments if has_speech(segment, speech_threshold))
    print(f"Segments with detected speech: {speech_segments}/{len(segments)} ({speech_segments/len(segments)*100:.1f}%)")
    
    # Process all segments regardless of speech detection if needed
    process_all = False
    if speech_segments < 5:  # If very few speech segments detected
        print("WARNING: Very few speech segments detected. Processing all segments regardless of speech detection.")
        process_all = True
    
    # Predict emotions per segment and extract additional features
    emotions = []
    acoustic_features = []
    valid_segments = []
    valid_timestamps = []
    
    print("Analyzing emotions in segments...")
    for i, segment in enumerate(segments):
        # Process segments with speech or all segments if needed
        if process_all or has_speech(segment, speech_threshold):
            # Extract emotion predictions
            inputs = extractor(segment, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {key: val.to(device) for key, val in inputs.items()}  # Move inputs to GPU
            with torch.no_grad():
                logits = model(**inputs).logits
                pred = logits.squeeze().cpu().numpy()
            
            # Extract acoustic features
            features = extract_acoustic_features(segment, sr)
            
            emotions.append(pred)
            acoustic_features.append(features)
            valid_segments.append(i)
            valid_timestamps.append(timestamps[i])
        
        # Print progress
        if (i + 1) % 10 == 0 or i == len(segments) - 1:
            print(f"Processed {i+1}/{len(segments)} segments")
    
    if not emotions:
        print("ERROR: No segments were processed. Please check your audio file.")
        return None, y, sr
    
    print(f"Successfully processed {len(emotions)} segments for emotion analysis.")
    
    emotions = np.array(emotions)
    valid_timestamps = np.array(valid_timestamps)
    
    # Apply median filtering to smooth the emotion signals
    emotions_smoothed = np.zeros_like(emotions)
    for i in range(emotions.shape[1]):
        emotions_smoothed[:, i] = medfilt(emotions[:, i], SMOOTHING_WINDOW)
    
    # Normalize for better visualization
    emotions_norm = (emotions_smoothed - emotions_smoothed.min(axis=0)) / (emotions_smoothed.max(axis=0) - emotions_smoothed.min(axis=0) + 1e-6)
    
    # Create DataFrames for emotions and acoustic features
    emotion_df = pd.DataFrame({
        'time': valid_timestamps,
        'time_str': [format_time(t) for t in valid_timestamps],
        'arousal': emotions_norm[:, 0],
        'dominance': emotions_norm[:, 1],
        'valence': emotions_norm[:, 2]
    })
    
    # Add acoustic features to DataFrame
    for i, feature_dict in enumerate(acoustic_features):
        for feature_name, value in feature_dict.items():
            if i == 0:
                emotion_df[feature_name] = np.nan
            emotion_df.loc[i, feature_name] = value
    
    # Detect emotion trends
    emotion_df = detect_emotion_trends(emotion_df)
    
    # Load game events if file provided
    events = load_game_events(game_events_file) if game_events_file else []
    
    # Basic plot with all emotions
    plt.figure(figsize=(16, 8))
    colors = ['red', 'orange', 'green']
    
    for i, label in enumerate(emotion_labels):
        plt.plot(valid_timestamps, emotions_norm[:, i], label=label.capitalize(), color=colors[i], linewidth=2)
    
    plt.title("Emotion Analysis Over Time", fontsize=16)
    plt.xlabel("Time (HH:MM:SS)", fontsize=14)
    plt.ylabel("Normalized Score (0–1)", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Format x-axis with time labels
    plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
    plt.xticks(rotation=45)
    
    # Add game events
    add_game_events(plt.gca(), events)
    
    plt.tight_layout()
    plt.savefig('emotion_analysis_overview.png', dpi=300)
    print("Saved overview visualization to 'emotion_analysis_overview.png'")
    
    # Create detailed visualization with subplots
    fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=True)
    
    # Plot each emotion dimension separately
    axes[0].plot(valid_timestamps, emotions_norm[:, 0], color=colors[0], linewidth=2)
    axes[0].set_title("Arousal (Excitement/Energy Level)", fontsize=16)
    axes[0].set_ylabel("Normalized Score", fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(valid_timestamps, emotions_norm[:, 1], color=colors[1], linewidth=2)
    axes[1].set_title("Dominance (Control/Power)", fontsize=16)
    axes[1].set_ylabel("Normalized Score", fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(valid_timestamps, emotions_norm[:, 2], color=colors[2], linewidth=2)
    axes[2].set_title("Valence (Positivity/Pleasantness)", fontsize=16)
    axes[2].set_ylabel("Normalized Score", fontsize=14)
    axes[2].set_xlabel("Time (HH:MM:SS)", fontsize=14)
    axes[2].grid(True, alpha=0.3)
    
    # Format x-axis with time labels on all subplots
    for ax in axes:
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
    plt.xticks(rotation=45)
    
    # Add game events to each subplot
    for ax in axes:
        add_game_events(ax, events)
    
    plt.tight_layout()
    plt.savefig('emotion_analysis_detailed.png', dpi=300)
    print("Saved detailed visualization to 'emotion_analysis_detailed.png'")
    
    # Create a combined visualization with emotions and acoustics
    fig, axes = plt.subplots(4, 1, figsize=(16, 16), sharex=True)
    
    # Plot emotions
    axes[0].plot(valid_timestamps, emotions_norm[:, 0], color=colors[0], linewidth=2)
    axes[0].set_title("Arousal (Excitement)", fontsize=16)
    axes[0].set_ylabel("Score", fontsize=14)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(valid_timestamps, emotions_norm[:, 2], color=colors[2], linewidth=2)
    axes[1].set_title("Valence (Positivity)", fontsize=16)
    axes[1].set_ylabel("Score", fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    # Plot acoustic features
    axes[2].plot(valid_timestamps, emotion_df['volume'], color='purple', linewidth=2)
    axes[2].set_title("Volume (Loudness)", fontsize=16)
    axes[2].set_ylabel("RMS Energy", fontsize=14)
    axes[2].grid(True, alpha=0.3)
    
    axes[3].plot(valid_timestamps, emotion_df['mean_pitch'], color='blue', linewidth=2)
    axes[3].set_title("Pitch (Voice Frequency)", fontsize=16)
    axes[3].set_ylabel("Hz", fontsize=14)
    axes[3].set_xlabel("Time (HH:MM:SS)", fontsize=14)
    axes[3].grid(True, alpha=0.3)
    
    # Format x-axis with time labels on time-based plots
    for ax in axes:
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('emotion_acoustics_analysis.png', dpi=300)
    print("Saved acoustic time series visualization to 'emotion_acoustics_analysis.png'")
    
    # Create the new improved correlation plots
    create_correlation_plot(emotion_df)
    
    # Find emotional highlights
    print("\n===== EMOTIONAL HIGHLIGHTS =====")
    
    # Find peaks in arousal (excitement)
    high_arousal = emotion_df[emotion_df['arousal'] > HIGH_AROUSAL_THRESHOLD].sort_values(by='arousal', ascending=False)
    if not high_arousal.empty:
        print("\nMoments of highest excitement:")
        for _, row in high_arousal.head(5).iterrows():
            print(f"- Time {row['time_str']} (arousal: {row['arousal']:.2f}, valence: {row['valence']:.2f})")
    
    # Find peaks in positive emotion (high valence)
    high_valence = emotion_df[emotion_df['valence'] > HIGH_VALENCE_THRESHOLD].sort_values(by='valence', ascending=False)
    if not high_valence.empty:
        print("\nMoments of highest positive emotion:")
        for _, row in high_valence.head(5).iterrows():
            print(f"- Time {row['time_str']} (valence: {row['valence']:.2f}, arousal: {row['arousal']:.2f})")
    
    # Find moments of tension (high arousal, low valence)
    tension = emotion_df[(emotion_df['arousal'] > TENSION_AROUSAL_THRESHOLD) & 
                        (emotion_df['valence'] < TENSION_VALENCE_THRESHOLD)].sort_values(by='arousal', ascending=False)
    if not tension.empty:
        print("\nMoments of tension/concern:")
        for _, row in tension.head(5).iterrows():
            print(f"- Time {row['time_str']} (arousal: {row['arousal']:.2f}, valence: {row['valence']:.2f})")
    
    # Find significant emotional shifts
    emotion_df['arousal_shift'] = emotion_df['arousal'].diff().abs()
    emotion_df['valence_shift'] = emotion_df['valence'].diff().abs()
    emotion_df['total_shift'] = emotion_df['arousal_shift'] + emotion_df['valence_shift']
    
    big_shifts = emotion_df[emotion_df['total_shift'] > 0.4].sort_values(by='total_shift', ascending=False)
    if not big_shifts.empty:
        print("\nSignificant emotional shifts:")
        for _, row in big_shifts.head(5).iterrows():
            print(f"- Time {row['time_str']} (shift magnitude: {row['total_shift']:.2f})")
    
    # Export results to CSV for further analysis
    emotion_df.to_csv('emotion_data.csv', index=False)
    print("\nAnalysis complete! Full emotion data saved to 'emotion_data.csv'")
    
    return emotion_df, y, sr

# Example usage
if __name__ == "__main__":
    # Main audio file to analyze
    file_path = 'bokeh.wav'
    
    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {device}")
    # Optional: CSV file with game events (time, label, color)
    # Set to None if not available
    game_events_file = None
    
    try:
        # Run the analysis
        results = analyze_sportscaster_emotions(file_path, game_events_file)
        
        if results is not None:
            emotion_data, audio, sample_rate = results
            print("Analysis completed successfully!")
        else:
            print("Analysis could not be completed. Please check the error messages above.")
    except Exception as e:
        print(f"An error occurred during analysis: {str(e)}")