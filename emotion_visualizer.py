import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path
import matplotlib.patches as patches
import matplotlib.ticker as ticker
from sklearn.cluster import KMeans
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter  # Added missing import
import os
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1 import make_axes_locatable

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

class EmotionAVVisualizer:
    """Class to visualize emotion movement on the Arousal-Valence plane with correct quadrant labels"""
    
    def __init__(self, csv_file, output_dir='emotion_av_visualizations'):
        """Initialize the visualizer with the path to the CSV file"""
        self.df = pd.read_csv(csv_file)
        
        # Check if smoothed versions are available
        self.has_smoothed = 'arousal_smoothed' in self.df.columns and 'valence_smoothed' in self.df.columns
        
        # Create output directory if it doesn't exist
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Set up AV plane quadrant labels with CORRECT positions
        # Correctly positioned for the standard circumplex model
        self.quadrant_labels = {
            (0.75, 0.75): "High Arousal\nPositive Valence\n(Excited, Happy)",
            (0.25, 0.75): "High Arousal\nNegative Valence\n(Angry, Stressed)",
            (0.75, 0.25): "Low Arousal\nPositive Valence\n(Content, Relaxed)",
            (0.25, 0.25): "Low Arousal\nNegative Valence\n(Sad, Depressed)"
        }
    
    def create_static_plot(self, use_smoothed=True, show_clusters=True, n_clusters=4):
        """Create a static plot of all points on the AV plane with correct quadrant labels"""
        plt.figure(figsize=(12, 10))
        
        # Choose the data columns to use
        a_col = 'arousal_smoothed' if use_smoothed and self.has_smoothed else 'arousal'
        v_col = 'valence_smoothed' if use_smoothed and self.has_smoothed else 'valence'
        
        # Extract data
        arousal = self.df[a_col].values
        valence = self.df[v_col].values
        times = self.df['time'].values
        
        # Create a colormap based on time progression
        norm_times = (times - times.min()) / (times.max() - times.min())
        
        # Add scatter plot with time-based coloring
        scatter = plt.scatter(valence, arousal, c=norm_times, cmap='viridis', 
                              alpha=0.7, s=80, zorder=5)
        
        # Add a colorbar
        cbar = plt.colorbar(scatter)
        
        # Create custom tick labels
        tick_positions = np.linspace(0, 1, 5)
        tick_times = np.linspace(times.min(), times.max(), 5)
        tick_labels = [format_time(t) for t in tick_times]
        cbar.set_ticks(tick_positions)
        cbar.set_ticklabels(tick_labels)
        cbar.set_label('Time Progression', fontsize=12)
        
        # Add lines connecting points in sequence
        plt.plot(valence, arousal, 'gray', alpha=0.3, linestyle='-', linewidth=1, zorder=1)
        
        # Mark start and end points
        plt.plot(valence[0], arousal[0], 'o', color='green', markersize=10, label='Start')
        plt.plot(valence[-1], arousal[-1], 'o', color='red', markersize=10, label='End')
        
        # Add cluster analysis if requested
        if show_clusters and len(arousal) > n_clusters:
            # Perform K-means clustering
            data = np.column_stack((valence, arousal))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(data)
            
            # Get cluster centers and labels
            centers = kmeans.cluster_centers_
            labels = kmeans.labels_
            
            # Plot cluster centers
            plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, marker='X', 
                       label='Cluster Centers', zorder=10)
            
            # Draw convex hull around each cluster
            for i in range(n_clusters):
                hull_points = data[labels == i]
                if len(hull_points) >= 3:  # Need at least 3 points for a convex hull
                    try:
                        hull = ConvexHull(hull_points)
                        hull_vertices = hull_points[hull.vertices]
                        plt.fill(hull_vertices[:, 0], hull_vertices[:, 1], alpha=0.1)
                    except:
                        pass  # Skip if convex hull fails
        
        # Add quadrant lines
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        plt.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add quadrant labels - correctly positioned
        for (x, y), label in self.quadrant_labels.items():
            plt.text(x, y, label, ha='center', va='center', fontsize=10, 
                    bbox=dict(facecolor='white', alpha=0.7))
        
        # Set plot limits, title, and labels
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.title('Emotion Movement on Arousal-Valence Plane', fontsize=16)
        plt.xlabel('Valence (Negative to Positive)', fontsize=14)
        plt.ylabel('Arousal (Low to High)', fontsize=14)
        
        # Add grid
        plt.grid(True, alpha=0.3)
        
        # Add legend
        plt.legend(loc='upper right')
        
        plt.tight_layout()
        
        # Save the plot
        smoothed_text = "_smoothed" if use_smoothed and self.has_smoothed else ""
        clusters_text = f"_with_{n_clusters}_clusters" if show_clusters else ""
        plt.savefig(f"{self.output_dir}/av_plane_static{smoothed_text}{clusters_text}_fixed.png", dpi=300)
        
        print(f"Saved static AV plane plot to {self.output_dir}/av_plane_static{smoothed_text}{clusters_text}_fixed.png")
        plt.close()
        
    def create_heatmap_visualization(self, resolution=50, use_smoothed=True):
        """Create a heatmap visualization with correct quadrant labels"""
        plt.figure(figsize=(12, 10))
        
        # Choose the data columns to use
        a_col = 'arousal_smoothed' if use_smoothed and self.has_smoothed else 'arousal'
        v_col = 'valence_smoothed' if use_smoothed and self.has_smoothed else 'valence'
        
        # Extract data
        arousal = self.df[a_col].values
        valence = self.df[v_col].values
        
        # Create 2D histogram
        heatmap, xedges, yedges = np.histogram2d(valence, arousal, bins=resolution, range=[[0, 1], [0, 1]])
        
        # Apply Gaussian smoothing
        heatmap = gaussian_filter(heatmap, sigma=1)
        
        # Plot the heatmap
        plt.imshow(heatmap.T, origin='lower', extent=[0, 1, 0, 1], 
                  cmap='hot', interpolation='nearest', aspect='auto')
        
        # Add colorbar
        cbar = plt.colorbar()
        cbar.set_label('Density (Time Spent)', fontsize=12)
        
        # Add trajectory line
        plt.plot(valence, arousal, 'cyan', alpha=0.5, linestyle='-', linewidth=1, zorder=5)
        
        # Mark start and end points
        plt.plot(valence[0], arousal[0], 'o', color='green', markersize=10, label='Start')
        plt.plot(valence[-1], arousal[-1], 'o', color='red', markersize=10, label='End')
        
        # Add quadrant lines
        plt.axhline(y=0.5, color='white', linestyle='--', alpha=0.7)
        plt.axvline(x=0.5, color='white', linestyle='--', alpha=0.7)
        
        # Add quadrant labels - correctly positioned
        for (x, y), label in self.quadrant_labels.items():
            plt.text(x, y, label, ha='center', va='center', fontsize=10, color='white',
                    bbox=dict(facecolor='black', alpha=0.7))
        
        # Set plot limits, title, and labels
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.title('Emotion Density Map on Arousal-Valence Plane', fontsize=16)
        plt.xlabel('Valence (Negative to Positive)', fontsize=14)
        plt.ylabel('Arousal (Low to High)', fontsize=14)
        
        # Add legend
        plt.legend(loc='upper right')
        
        plt.tight_layout()
        
        # Save the plot
        smoothed_text = "_smoothed" if use_smoothed and self.has_smoothed else ""
        plt.savefig(f"{self.output_dir}/av_plane_heatmap{smoothed_text}_fixed.png", dpi=300)
        
        print(f"Saved heatmap visualization to {self.output_dir}/av_plane_heatmap{smoothed_text}_fixed.png")
        plt.close()
    
    def create_animated_plot(self, use_smoothed=True, interval=100, tail_length=20):
        """Create an animated visualization of emotion movement on the AV plane with correct quadrant labels"""
        # Choose the data columns to use
        a_col = 'arousal_smoothed' if use_smoothed and self.has_smoothed else 'arousal'
        v_col = 'valence_smoothed' if use_smoothed and self.has_smoothed else 'valence'
        
        # Extract data
        arousal = self.df[a_col].values
        valence = self.df[v_col].values
        times = self.df['time'].values
        
        # Create the figure
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Add background points (entire trajectory as faded points)
        ax.scatter(valence, arousal, c='gray', alpha=0.2, s=20)
        
        # Initialize plot elements with empty data
        point, = ax.plot([0], [0], 'ro', markersize=10)  # The moving point
        tail, = ax.plot([], [], 'r-', alpha=0.5)  # The tail
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=12)
        
        # Add quadrant lines
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add quadrant labels with CORRECT positions
        # The key difference is here - making sure labels are in the right quadrants
        for (x, y), label in self.quadrant_labels.items():
            ax.text(x, y, label, ha='center', va='center', fontsize=10, 
                    bbox=dict(facecolor='white', alpha=0.7))
        
        # Set plot limits, title, and labels
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('Emotion Movement on Arousal-Valence Plane', fontsize=16)
        ax.set_xlabel('Valence (Negative to Positive)', fontsize=14)
        ax.set_ylabel('Arousal (Low to High)', fontsize=14)
        ax.grid(True, alpha=0.3)
        
        # Animation initialization function
        def init():
            point.set_data([], [])
            tail.set_data([], [])
            time_text.set_text('')
            return point, tail, time_text
        
        # Animation update function
        def update(frame_idx):
            # Make sure frame_idx is an integer
            idx = int(frame_idx)
            
            # Update point position - use lists to ensure they're sequences
            point.set_data([valence[idx]], [arousal[idx]])
            
            # Update tail - show last n points
            start = max(0, idx - tail_length)
            tail.set_data(valence[start:idx+1], arousal[start:idx+1])
            
            # Update time text
            time_text.set_text(f'Time: {format_time(times[idx])}')
            
            return point, tail, time_text
        
        # Create animation - use range(len(valence)) instead of len(valence) directly
        ani = animation.FuncAnimation(fig, update, frames=range(len(valence)),
                                    init_func=init, blit=True, interval=interval)
        
        # Save animation
        smoothed_text = "_smoothed" if use_smoothed and self.has_smoothed else ""
        try:
            # Try saving as MP4 first
            print("Attempting to save animation as MP4...")
            animation_file = f"{self.output_dir}/av_plane_animation{smoothed_text}_fixed.mp4"
            writer = animation.FFMpegWriter(fps=10, codec='h264', bitrate=1800)
            ani.save(animation_file, writer=writer, dpi=200)
            print(f"Successfully saved MP4 animation to {animation_file}")
        except Exception as e:
            print(f"Error saving MP4: {str(e)}")
            try:
                # Fall back to GIF if MP4 fails
                print("Falling back to GIF format...")
                animation_file = f"{self.output_dir}/av_plane_animation{smoothed_text}_fixed.gif"
                ani.save(animation_file, writer='pillow', fps=10, dpi=100)
                print(f"Successfully saved GIF animation to {animation_file}")
            except Exception as e2:
                print(f"Error saving GIF: {str(e2)}")
                print("Creating frame sequence as fallback...")
                # Create a fallback frame sequence
                self.create_frame_sequence(valence, arousal, times, use_smoothed)
        
        plt.close()
        return

    def create_frame_sequence(self, valence, arousal, times, use_smoothed=True, frames=10):
        """Create a sequence of frames showing the emotion movement at intervals with correct quadrant labels"""
        # Create a figure with multiple subplots arranged in a grid
        n_rows = int(np.ceil(np.sqrt(frames)))
        n_cols = int(np.ceil(frames / n_rows))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*4, n_rows*4))
        axes = axes.flatten()
        
        # Calculate frame indices to evenly sample the timeline
        indices = np.linspace(0, len(times)-1, frames, dtype=int)
        
        for i, idx in enumerate(indices):
            if i < len(axes):
                ax = axes[i]
                
                # Plot the complete trajectory as background
                ax.scatter(valence, arousal, c='gray', alpha=0.1, s=10)
                
                # Plot the current position
                ax.scatter(valence[idx], arousal[idx], c='red', s=100)
                
                # Plot a tail (recent movement)
                start_idx = max(0, idx-20)
                ax.plot(valence[start_idx:idx+1], arousal[start_idx:idx+1], 'r-', alpha=0.5)
                
                # Add quadrant lines
                ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
                ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
                
                # Add simplified quadrant indicators (just for frames because of limited space)
                # Only add to the first subplot to avoid clutter
                if i == 0:
                    # Top-right: High Arousal, Positive Valence
                    ax.text(0.75, 0.75, "Happy", ha='center', va='center', fontsize=8, 
                        bbox=dict(facecolor='white', alpha=0.5))
                    
                    # Top-left: High Arousal, Negative Valence
                    ax.text(0.25, 0.75, "Angry", ha='center', va='center', fontsize=8, 
                        bbox=dict(facecolor='white', alpha=0.5))
                    
                    # Bottom-right: Low Arousal, Positive Valence
                    ax.text(0.75, 0.25, "Relaxed", ha='center', va='center', fontsize=8, 
                        bbox=dict(facecolor='white', alpha=0.5))
                    
                    # Bottom-left: Low Arousal, Negative Valence
                    ax.text(0.25, 0.25, "Sad", ha='center', va='center', fontsize=8, 
                        bbox=dict(facecolor='white', alpha=0.5))
                
                # Set plot limits and title
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_title(f'Time: {format_time(times[idx])}', fontsize=10)
                
                # Only add axis labels to edge subplots
                if i >= len(axes) - n_cols:  # Bottom row
                    ax.set_xlabel('Valence', fontsize=8)
                if i % n_cols == 0:  # Left column
                    ax.set_ylabel('Arousal', fontsize=8)
        
        # Hide any unused subplots
        for i in range(frames, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        # Save the figure
        smoothed_text = "_smoothed" if use_smoothed and self.has_smoothed else ""
        frame_seq_file = f"{self.output_dir}/av_plane_frames{smoothed_text}_fixed.png"
        plt.savefig(frame_seq_file, dpi=300)
        
        print(f"Saved frame sequence to {frame_seq_file}")
        plt.close()
    
    def create_timeline_with_av_positions(self, use_smoothed=True, milestone_interval=60):
        """Create a timeline with AV plane positions at regular intervals with correct quadrant labels"""
        # Choose the data columns to use
        a_col = 'arousal_smoothed' if use_smoothed and self.has_smoothed else 'arousal'
        v_col = 'valence_smoothed' if use_smoothed and self.has_smoothed else 'valence'
        
        # Extract data
        arousal = self.df[a_col].values
        valence = self.df[v_col].values
        times = self.df['time'].values
        
        # Select milestone points at regular intervals
        total_duration = times[-1]
        milestones = []
        for t in range(0, int(total_duration) + milestone_interval, milestone_interval):
            # Find the closest time point
            idx = np.abs(times - t).argmin()
            milestones.append(idx)
        
        # Create a figure with multiple subplots
        n_milestones = len(milestones)
        fig = plt.figure(figsize=(15, 3 + n_milestones * 2.5))
        
        # Create a timeline in the top subplot
        timeline_ax = plt.subplot2grid((n_milestones+1, 1), (0, 0))
        timeline_ax.plot(times, arousal, 'r-', label='Arousal', linewidth=1.5)
        timeline_ax.plot(times, valence, 'g-', label='Valence', linewidth=1.5)
        
        # Add vertical lines for milestones
        for idx in milestones:
            timeline_ax.axvline(x=times[idx], color='gray', linestyle='--', alpha=0.7)
        
        # Customize timeline subplot
        timeline_ax.set_xlim(times[0], times[-1])
        timeline_ax.set_ylim(0, 1)
        timeline_ax.set_title('Emotional Timeline', fontsize=14)
        timeline_ax.set_ylabel('Emotion Value', fontsize=12)
        timeline_ax.xaxis.set_major_formatter(ticker.FuncFormatter(seconds_formatter))
        timeline_ax.grid(True, alpha=0.3)
        timeline_ax.legend(loc='upper right')
        
        # Create AV plane snapshots for each milestone
        for i, idx in enumerate(milestones):
            # Create a subplot for this milestone
            av_ax = plt.subplot2grid((n_milestones+1, 1), (i+1, 0))
            
            # Create a mini AV plane
            av_ax.scatter(valence, arousal, c='gray', alpha=0.1, s=10)  # Background points
            av_ax.scatter(valence[idx], arousal[idx], c='red', s=100)  # Current point
            
            # Add markers for the path
            start_idx = max(0, idx-10)
            end_idx = min(len(times), idx+10)
            av_ax.plot(valence[start_idx:end_idx], arousal[start_idx:end_idx], 'b-', alpha=0.5)
            
            # Add quadrant lines
            av_ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
            av_ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
            
            # Add simplified quadrant labels (correct positions)
            # Top-right: High Arousal, Positive Valence
            av_ax.text(0.75, 0.75, "Happy", ha='center', va='center', fontsize=8, 
                      bbox=dict(facecolor='white', alpha=0.5))
            
            # Top-left: High Arousal, Negative Valence
            av_ax.text(0.25, 0.75, "Angry", ha='center', va='center', fontsize=8, 
                      bbox=dict(facecolor='white', alpha=0.5))
            
            # Bottom-right: Low Arousal, Positive Valence
            av_ax.text(0.75, 0.25, "Relaxed", ha='center', va='center', fontsize=8, 
                      bbox=dict(facecolor='white', alpha=0.5))
            
            # Bottom-left: Low Arousal, Negative Valence
            av_ax.text(0.25, 0.25, "Sad", ha='center', va='center', fontsize=8, 
                      bbox=dict(facecolor='white', alpha=0.5))
            
            # Customize AV plane subplot
            av_ax.set_xlim(0, 1)
            av_ax.set_ylim(0, 1)
            av_ax.set_title(f'Time: {format_time(times[idx])}', fontsize=12)
            
            if i == len(milestones) - 1:  # Only add labels to bottom subplot
                av_ax.set_xlabel('Valence', fontsize=10)
            av_ax.set_ylabel('Arousal', fontsize=10)
            av_ax.grid(True, alpha=0.3)
        
        # Adjust layout
        plt.tight_layout()
        
        # Save the figure
        smoothed_text = "_smoothed" if use_smoothed and self.has_smoothed else ""
        timeline_file = f"{self.output_dir}/av_plane_timeline{smoothed_text}_fixed.png"
        plt.savefig(timeline_file, dpi=300)
        
        print(f"Saved timeline visualization to {timeline_file}")
        plt.close()
        
    def create_directional_flow_visualization(self, use_smoothed=True):
        """Create a visualization showing the direction of emotional movement"""
        plt.figure(figsize=(12, 10))
        
        # Choose the data columns to use
        a_col = 'arousal_smoothed' if use_smoothed and self.has_smoothed else 'arousal'
        v_col = 'valence_smoothed' if use_smoothed and self.has_smoothed else 'valence'
        
        # Extract data
        arousal = self.df[a_col].values
        valence = self.df[v_col].values
        times = self.df['time'].values
        
        # Create a colormap based on time progression
        norm_times = (times - times.min()) / (times.max() - times.min())
        
        # Calculate direction vectors
        dx = np.diff(np.append(valence, valence[-1]))
        dy = np.diff(np.append(arousal, arousal[-1]))
        
        # Normalize for arrow size
        arrow_scale = 0.01
        
        # Plot points
        plt.scatter(valence, arousal, c=norm_times, cmap='viridis', alpha=0.5, s=50)
        
        # Plot directional arrows (skip some for clarity)
        step = max(1, len(valence) // 50)  # Show ~50 arrows at most
        for i in range(0, len(valence)-1, step):
            plt.arrow(valence[i], arousal[i], dx[i]*arrow_scale, dy[i]*arrow_scale, 
                    head_width=0.02, head_length=0.03, fc='black', ec='black', zorder=10)
        
        # Add quadrant lines
        plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        plt.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add quadrant labels - correctly positioned
        for (x, y), label in self.quadrant_labels.items():
            plt.text(x, y, label, ha='center', va='center', fontsize=10, 
                    bbox=dict(facecolor='white', alpha=0.7))
        
        # Set plot limits, title, and labels
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.title('Emotional Flow Direction on AV Plane', fontsize=16)
        plt.xlabel('Valence (Negative to Positive)', fontsize=14)
        plt.ylabel('Arousal (Low to High)', fontsize=14)
        
        # Add grid
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the plot
        smoothed_text = "_smoothed" if use_smoothed and self.has_smoothed else ""
        plt.savefig(f"{self.output_dir}/av_plane_flow{smoothed_text}_fixed.png", dpi=300)
        
        print(f"Saved directional flow visualization to {self.output_dir}/av_plane_flow{smoothed_text}_fixed.png")
        plt.close()

# Example usage
if __name__ == "__main__":
    # Create the visualizer
    vis = EmotionAVVisualizer('emotion_data.csv')
    
    # Create static plot with correct quadrant labels
    vis.create_static_plot(use_smoothed=True, show_clusters=True, n_clusters=4)
    
    # Create heatmap visualization with correct quadrant labels
    vis.create_heatmap_visualization(resolution=50, use_smoothed=True)
    
    # Create directional flow visualization
    vis.create_directional_flow_visualization(use_smoothed=True)
    
    # Create animated visualization
    vis.create_animated_plot(use_smoothed=True, interval=100, tail_length=20)
    
    # Create timeline visualization
    vis.create_timeline_with_av_positions(use_smoothed=True, milestone_interval=60)
    
    print("All visualizations created successfully with correct quadrant labels!")