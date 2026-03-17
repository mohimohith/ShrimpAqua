# Shrimp Post-Larvae Counting System

A production-ready AI system for counting shrimp post-larvae (PL) from short videos using YOLOv8 detection and ByteTrack tracking.

## System Overview

The system receives a 2-second shrimp counting video and returns an estimated shrimp count using advanced computer vision techniques including object detection, tracking, and temporal averaging.

## Architecture

This project follows clean architecture principles with modular, scalable design patterns.

## Features

- **YOLOv8 Shrimp Detection**: High-accuracy object detection for shrimp post-larvae
- **ByteTrack Object Tracking**: Robust tracking across video frames
- **Video Processing**: Efficient frame extraction and preprocessing
- **Temporal Averaging**: Improved counting accuracy through time-based analysis
- **REST APIs**: FastAPI-based web services for shrimp counting
- **Async Processing**: Background job processing with Celery
- **Dataset Management**: Tools for dataset loading, augmentation, and validation
- **Model Training**: Complete training pipeline with evaluation
- **Production Ready**: Docker deployment with proper configuration

## Technology Stack

- **Python 3.11**
- **FastAPI** - Web framework
- **YOLOv8** - Object detection
- **ByteTrack** - Object tracking
- **Celery** - Async task processing
- **SQLAlchemy** - Database ORM
- **Docker** - Containerization

## Project Structure

```
shrimp-counting-system/
├── core/                    # Core application logic
│   ├── config.py           # Configuration management
│   ├── logging.py          # Logging configuration
│   └── constants.py        # Application constants
├── dataset/                # Dataset management
│   ├── dataset_loader.py   # Data loading utilities
│   ├── augmentation.py     # Data augmentation
│   └── dataset_validator.py # Dataset validation
├── model/                  # ML model components
│   ├── training.py         # Model training pipeline
│   ├── inference.py        # Model inference
│   ├── evaluation.py       # Model evaluation
│   └── model_loader.py     # Model loading utilities
├── preprocessing/          # Data preprocessing
│   ├── video_reader.py     # Video reading utilities
│   ├── frame_extractor.py  # Frame extraction
│   └── image_preprocessor.py # Image preprocessing
├── tracking/               # Object tracking
│   ├── bytetrack_wrapper.py # ByteTrack integration
│   └── track_manager.py    # Track management
├── counting/               # Counting logic
│   ├── counting_pipeline.py # Main counting pipeline
│   ├── duplicate_removal.py # Remove duplicate detections
│   └── temporal_averaging.py # Temporal averaging
├── api/                    # FastAPI endpoints
│   ├── routes/             # API route definitions
│   ├── schemas/            # Pydantic schemas
│   └── dependency_injection.py # DI configuration
├── services/               # Business logic services
│   ├── counting_service.py # Counting service
│   └── job_manager.py      # Job management
├── workers/                # Background workers
│   ├── celery_worker.py    # Celery worker setup
│   └── async_tasks.py      # Async task definitions
├── database/               # Database layer
│   ├── models.py           # SQLAlchemy models
│   └── db_session.py       # Database session management
├── storage/                # Storage management
│   ├── video_storage.py    # Video storage utilities
│   └── results_storage.py  # Results storage
├── tools/                  # Utility tools
│   ├── auto_label.py       # Auto-labeling tool
│   └── synthetic_dataset_generator.py # Synthetic data generation
├── scripts/                # Command-line scripts
│   ├── train_model.py      # Model training script
│   ├── evaluate_model.py   # Model evaluation script
│   └── run_inference.py    # Inference script
├── deployment/             # Deployment configuration
│   ├── docker/             # Docker configuration
│   └── docker-compose.yml  # Docker Compose setup
├── tests/                  # Test suite
├── requirements.txt        # Python dependencies
├── pyproject.toml          # Project configuration
└── README.md              # This file
```

## Quick Start

### Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables (see `.env.example`)
4. Run database migrations
5. Start the application

### Usage

```bash
# Start the API server
uvicorn api.main:app --reload

# Start Celery worker
celery -A workers.celery_worker.celery_app worker --loglevel=info

# Submit a counting job
curl -X POST "http://localhost:8000/api/v1/count" \
  -H "Content-Type: multipart/form-data" \
  -F "video=@sample_video.mp4"
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

This project follows PEP 8 standards and uses Black for code formatting.

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for your changes
5. Submit a pull request

## License

[Add your license information here]

## Contact

[Add contact information]