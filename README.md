<<<<<<< HEAD
# Radio Producer Emotion Analysis

A comprehensive system for analyzing the emotional patterns of radio hosts through voice analysis, developed by the SIPPRE Research Group at the ECE Department, University of Peloponnese.

## Overview

This repository contains tools for extracting and visualizing emotional dimensions from radio show audio content. The system uses state-of-the-art machine learning models to analyze host emotions in real-time, providing insights into the emotional journey of radio broadcasters throughout their shows.

Originally developed for analyzing the ["Bokeh"](https://pulsar-radio.ece.uop.gr/bokeh-the-radio-show/) photography show on [PULSAR Radio](https://pulsar-radio.ece.uop.gr/bokeh-the-radio-show/), this system maps emotions onto the Arousal-Valence plane following the established circumplex model of emotions.

## Research Context

This project is part of ongoing research by the [SIPPRE Research Group](https://www.sippre-group.com/) (Signal, Image Processing & Pattern Recognition Group) at the University of Peloponnese, focusing on:

- Radio show analytics and emotion recognition
- Music information retrieval
- Audio signal processing for media analysis
- Human-computer interaction in broadcasting

## Core Features

### Emotion Extraction

- **Three-dimensional emotion analysis**: Arousal (energy level), Valence (positive/negative), and Dominance (control/confidence)
- **Real-time processing**: Analyzes audio in 5-second overlapping windows
- **Speech detection**: Focuses analysis on segments containing actual speech
- **Noise reduction**: Preprocessing to improve accuracy in broadcast environments

### Visualization Suite

- **Static trajectory plots**: Complete emotional journey with time-based coloring
- **Density heatmaps**: Shows where hosts spend most time emotionally
- **Cluster analysis**: Identifies distinct emotional territories using K-means
- **Animated visualizations**: Dynamic representation of emotional movement
- **Flow direction maps**: Reveals patterns of emotional transitions
- **Timeline snapshots**: Regular interval analysis for long-form content

### Data Processing

- **Savitzky-Golay smoothing**: Reduces noise while preserving emotional trends
- **Temporal analysis**: Tracks emotional changes over time
- **Export capabilities**: CSV output for further analysis
- **Batch processing**: Analyze multiple episodes efficiently

## Installation

### System Requirements

- Python 3.8 or higher
- CUDA-compatible GPU (recommended)
- Minimum 4GB RAM
- Audio files in WAV format

### Dependencies

Install required packages:

```bash
pip install torch torchaudio transformers librosa matplotlib numpy pandas scikit-learn scipy noisereduce ipython
```

For CUDA support (recommended for faster processing):

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Usage

### Basic Workflow

1. **Extract emotions from audio**:

   ```bash
   python estimate_emotion.py
   ```

   - Processes your audio file (default: `bokeh.wav`)
   - Generates `emotion_data.csv` with timestamped emotion scores
   - Creates initial visualization plots

2. **Apply smoothing** (optional but recommended):

   ```bash
   python smooth_results.py
   ```

   - Creates `smoothed_data.csv` with noise-reduced data
   - Generates comparison visualizations

3. **Generate comprehensive visualizations**:

   ```bash
   python emotion_visualizer.py
   ```

   - Creates multiple visualization types in `emotion_av_visualizations/` directory

### Configuration

Key parameters in `estimate_emotion.py`:

- `WINDOW_SIZE_SECONDS` (default: 5): Analysis window size
- `HOP_LENGTH_SECONDS` (default: 1): Window overlap
- `SPEECH_THRESHOLD` (default: 0.001): Speech detection sensitivity
- `MODEL_NAME`: Emotion recognition model (default: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)

## File Structure

```
radio-producer-emotion/
├── estimate_emotion.py          # Main emotion extraction engine
├── smooth_results.py            # Data preprocessing and smoothing
├── emotion_visualizer.py        # Comprehensive visualization suite
├── create_trajectory.py         # Simplified trajectory visualization
├── av_trajectory_visualizer.py  # Standalone visualization functions
├── README.md                    # This file
└── emotion_av_visualizations/   # Output directory for plots
```

## Output Files

### Data Files

- `emotion_data.csv`: Raw emotion analysis with timestamps
- `smoothed_data.csv`: Noise-reduced emotion data
- Acoustic features: volume, pitch, spectral characteristics

### Visualizations

- Static AV plane plots with time progression
- Emotional density heatmaps
- Cluster analysis with convex hulls
- Animated trajectory sequences
- Timeline milestone visualizations
- Directional flow analysis

## Understanding the Results

### Emotion Dimensions

- **Arousal**: Energy level (0 = calm, 1 = excited)
- **Valence**: Emotional tone (0 = negative, 1 = positive)
- **Dominance**: Control/confidence (0 = submissive, 1 = dominant)

### Arousal-Valence Quadrants

- **Top-right**: High arousal + positive valence (excited, enthusiastic)
- **Top-left**: High arousal + negative valence (stressed, agitated)
- **Bottom-right**: Low arousal + positive valence (content, relaxed)
- **Bottom-left**: Low arousal + negative valence (sad, tired)

## Research Applications

This system has been used to analyze:

- Host emotional patterns across multiple episodes
- Temporal dynamics within individual shows
- Correlations between emotional states and content types
- Long-term evolution of hosting styles

Future applications include:

- Real-time host feedback systems
- Longitudinal analysis across show seasons
- Cross-cultural radio hosting pattern studies
- Integration with music information retrieval

## Publication and Citation

This research was developed as part of radio analytics studies at the University of Peloponnese. If you use this system in research, please cite:

```
@misc{radio-emotion-analysis,
  title={Radio Producer Emotion Analysis},
  author={SIPPRE Research Group, University of Peloponnese},
  year={2024},
  howpublished={GitHub Repository},
  url={https://github.com/SIPPRE/radio-producer-emotion}
}
```

For the underlying emotion recognition model:

```
@misc{wav2vec2-emotion,
  title={wav2vec2-large-robust-12-ft-emotion-msp-dim},
  author={audeering},
  howpublished={Hugging Face Model Hub},
  url={https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim}
}
```

## Troubleshooting

### Common Issues

- **CUDA memory errors**: Reduce `WINDOW_SIZE_SECONDS` or use CPU processing
- **No speech detected**: Lower `SPEECH_THRESHOLD` or check audio quality
- **Model download fails**: Ensure stable internet connection and disk space
- **Audio format issues**: Convert to WAV format using audio editing software

### Performance Tips

- Use GPU acceleration for faster processing
- For long audio files (>1 hour), consider processing in segments
- Ensure good audio quality for optimal emotion detection
- Adjust speech threshold based on recording conditions

## Contributing

We welcome contributions from researchers and developers interested in radio analytics and emotion recognition. Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes with appropriate tests
4. Submit a pull request with clear documentation

## License

This project is released under the MIT License. See LICENSE file for details.

Individual model licenses may apply for commercial use - please check the underlying model documentation.

## Contact

**SIPPRE Research Group**
 Department of Electrical and Computer Engineering
 University of Peloponnese, Greece

For questions about this research:

- Email: koutras@uop.gr
- Website: https://www.sippre-group.com/
- PULSAR Radio: https://pulsar-radio.ece.uop.gr/

## Acknowledgments

- University of Peloponnese for supporting this research
- PULSAR Radio for providing the platform and content for analysis
- The "Bokeh" photography show hosts for participating in this research
- The audeering team for the pre-trained emotion recognition model
=======
# radio-producer-emotion
Visualize and analyze the emotion of the radio producers during their hosted shows.
>>>>>>> 7ea00ea3f081daf74aaa11215aee3a1863183954
