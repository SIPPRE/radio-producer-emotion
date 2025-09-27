import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import matplotlib.ticker as ticker

# Configuration parameters
SMOOTHING_WINDOW = 301  # Must be odd number
SMOOTHING_POLYORDER = 5  # Polynomial order for smoothing
PLOT_DPI = 300  # Output image resolution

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

def smooth_emotion_data(csv_file, output_prefix='smoothed'):
    """
    Load emotion data from CSV, apply smoothing, and create plots
    
    Args:
        csv_file: Path to the CSV file with emotion data
        output_prefix: Prefix for the output image files
    """
    print(f"Loading data from {csv_file}...")
    df = pd.read_csv(csv_file)
    
    # Check if the required columns exist
    required_columns = ['time', 'arousal', 'dominance', 'valence']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in CSV file")
    
    print(f"Applying Savitzky-Golay smoothing (window={SMOOTHING_WINDOW}, polyorder={SMOOTHING_POLYORDER})...")
    
    # Create smoothed versions of emotion dimensions
    dimensions = ['arousal', 'dominance', 'valence']
    for dim in dimensions:
        df[f'{dim}_smoothed'] = savgol_filter(df[dim], SMOOTHING_WINDOW, SMOOTHING_POLYORDER)
    
    # 1. Create individual plots for each emotion dimension
    for dim in dimensions:
        plt.figure(figsize=(14, 6))
        plt.plot(df['time'], df[dim], 'o-', alpha=0.4, color='gray', label='Original')
        plt.plot(df['time'], df[f'{dim}_smoothed'], '-', linewidth=3, 
                label=f'Smoothed ({SMOOTHING_WINDOW}-point window)')
        
        plt.title(f"{dim.capitalize()} Over Time", fontsize=16)
        plt.xlabel("Time (HH:MM:SS)", fontsize=14)
        plt.ylabel(f"{dim.capitalize()} Score", fontsize=14)
        plt.ylim(0, 1.05)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Format x-axis with time labels
        plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{output_prefix}_{dim}.png', dpi=PLOT_DPI)
        print(f"Saved {dim} plot to {output_prefix}_{dim}.png")
    
    # 2. Create a combined plot with all smoothed emotion dimensions
    plt.figure(figsize=(14, 8))
    colors = {'arousal': 'red', 'dominance': 'orange', 'valence': 'green'}
    
    for dim in dimensions:
        plt.plot(df['time'], df[f'{dim}_smoothed'], '-', 
                linewidth=2.5, color=colors[dim], label=f'{dim.capitalize()}')
    
    plt.title("Smoothed Emotion Dimensions Over Time", fontsize=16)
    plt.xlabel("Time (HH:MM:SS)", fontsize=14)
    plt.ylabel("Normalized Score (0–1)", fontsize=14)
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    
    # Format x-axis with time labels
    plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_combined.png', dpi=PLOT_DPI)
    print(f"Saved combined plot to {output_prefix}_combined.png")
    
    # 3. Create a comparative plot showing original vs smoothed for each dimension
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    
    for i, dim in enumerate(dimensions):
        axes[i].plot(df['time'], df[dim], 'o-', alpha=0.4, color='gray', label='Original')
        axes[i].plot(df['time'], df[f'{dim}_smoothed'], '-', linewidth=3, 
                    color=colors[dim], label='Smoothed')
        
        axes[i].set_title(f"{dim.capitalize()}", fontsize=14)
        axes[i].set_ylabel("Score", fontsize=12)
        axes[i].set_ylim(0, 1.05)
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc='upper right')
    
    # Format x-axis with time labels
    for ax in axes:
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
    plt.xticks(rotation=45)
    
    axes[2].set_xlabel("Time (HH:MM:SS)", fontsize=14)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_comparison.png', dpi=PLOT_DPI)
    print(f"Saved comparison plot to {output_prefix}_comparison.png")
    
    # Create a DataFrame with the smoothed data and save to CSV
    smoothed_df = df.copy()
    smoothed_df.to_csv(f'{output_prefix}_data.csv', index=False)
    print(f"Saved smoothed data to {output_prefix}_data.csv")
    
    return smoothed_df

# Example usage
if __name__ == "__main__":
    try:
        # Change this to your CSV file path
        csv_file = 'emotion_data.csv'
        smoothed_df = smooth_emotion_data(csv_file)
        print("Smoothing completed successfully!")
    except Exception as e:
        print(f"An error occurred: {str(e)}")