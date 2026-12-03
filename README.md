<div align="center">

# 🧠 SSL Representation Lab
### Self-Supervised Representation Learning from Unlabeled Data

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU_Optimized-orange.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18+-blue.svg)](https://reactjs.org)
[![TailwindCSS](https://img.shields.io/badge/Tailwind-3.0+-cyan.svg)](https://tailwindcss.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

*An interactive, full-stack laboratory to train and visualize image representations without labels — using Contrastive Learning, Masked Prediction, and Gemini AI.*

</div>

---

## 📖 Table of Contents

1. [Project Overview](#-project-overview)
2. [Core ML Concepts Implemented](#-core-ml-concepts-implemented)
3. [Key Features](#-key-features)
4. [System Architecture](#-system-architecture)
5. [Tech Stack](#-tech-stack)
6. [Database Schema](#-database-schema)
7. [API Endpoints](#-api-endpoints)
8. [Complete Folder Structure](#-complete-folder-structure)
9. [Step-by-Step Setup Guide](#-step-by-step-setup-guide)
10. [How to Use the Lab](#-how-to-use-the-lab)
11. [Future Scope](#-future-scope)
12. [Author & License](#-author--license)

---

## 🎯 Project Overview

**SSL Representation Lab** is a practice project designed to demonstrate the power of **Self-Supervised Learning (SSL)**. In traditional supervised learning, models require thousands of human-annotated labels. This project proves that a model can learn highly useful, meaningful visual features from **raw, unlabeled data**.

The lab provides an end-to-end pipeline:
1. **Data Ingestion:** Loads unlabeled image datasets (e.g., CIFAR-10 with labels ignored).
2. **Augmentation:** Applies complex image transformations.
3. **Training:** Trains a ResNet-18 encoder using SimCLR (Contrastive) or MAE (Masked) techniques.
4. **Evaluation:** Tests the learned features using kNN and Linear Probing.
5. **Visualization:** Maps high-dimensional embeddings into 2D space using t-SNE.
6. **Insights:** Uses Google's Gemini API to explain the training metrics and suggest improvements.

**Why this project?** It bridges the gap between heavy, theoretical ML research and practical, interactive full-stack engineering.

---

## 🧠 Core ML Concepts Implemented

### 1. Contrastive Learning (SimCLR Style)
Instead of classifying images, the model is trained to compare them.
- An image is passed through two separate random augmentations, creating a "positive pair."
- The model (Encoder + Projection Head) maps these images to a lower-dimensional space.
- **Loss Function:** **NT-Xent (Normalized Temperature-scaled Cross Entropy)**. It pulls the positive pair closer together and pushes all other images (negatives) in the batch apart.

### 2. Masked Image Modeling (MAE Style)
Inspired by BERT (NLP) and MAE (Vision).
- The image is divided into grid patches (e.g., 16x16 pixels).
- A random subset of patches (e.g., 75%) is masked out (hidden).
- The model must reconstruct the missing pixels based on the visible context.
- **Loss Function:** Mean Squared Error (MSE) between the original and reconstructed patches.

### 3. Data Augmentations
The quality of contrastive learning heavily depends on the augmentation pipeline.
- Random Resized Crop
- Random Horizontal Flip
- Color Jitter (Brightness, Contrast, Saturation, Hue)
- Random Grayscale
- Gaussian Blur

---

## ✨ Key Features

- **🎨 Interactive UI:** Beautiful dark-mode dashboard with glassmorphism effects, built with React & Tailwind.
- **⚡ Real-time Augmentation Playground:** Drag sliders to adjust augmentation parameters (e.g., color jitter strength) and see the image update instantly on the frontend.
- **📉 Live Training Metrics:** Watch the NT-Xent loss and accuracy update in real-time via WebSockets or polling.
- **🗺️ Interactive t-SNE Explorer:** Visualize the learned embeddings in 2D. Hover over a point to see the image it represents. Points of the same class should cluster together automatically.
- **🤖 Gemini AI Assistant:** Integrated LLM to analyze your experiment. It reads your loss curve and evaluation metrics and tells you if the model is overfitting, underfitting, or if you need to tweak the temperature parameter.
- **💾 Experiment Tracking:** All hyperparameters (learning rate, batch size, temperature), artifacts (model weights), and metrics are saved in a local SQLite database.

---

## 🏗️ System Architecture

```text
[ React Frontend ] 
       │ 
       │ (REST API / Polling)
       ▼
[ FastAPI Backend ] ──(AI Insights)──> [ Google Gemini API ]
       │
       ├── [ Background Task Manager ] ──> [ PyTorch (CPU) Training Loop ]
       │
       ├── [ SQLAlchemy ORM ] ──> [ SQLite Database (experiments, metrics) ]
       │
       └── [ Local Storage ] ──> [ Checkpoints (.pth) / Embeddings (.npy) ]

       ssl-representation-lab/
├── README.md
├── .gitignore
├── docs/                       # Project reports, diagrams, screenshots
│
├── backend/                    # === PYTHON FASTAPI BACKEND ===
│   ├── requirements.txt
│   ├── run.py                  # Uvicorn entry point
│   ├── app/
│   │   ├── main.py             # FastAPI initialization
│   │   ├── core/               # Config, logging, security
│   │   ├── db/                 # SQLAlchemy setup, session
│   │   ├── models/             # Database ORM models
│   │   ├── schemas/            # Pydantic request/response models
│   │   ├── api/                # REST route handlers
│   │   ├── services/           # Business logic (Gemini, DB, Training Manager)
│   │   ├── ml/                 # === CORE ML CODE ===
│   │   │   ├── datasets/       # CIFAR-10 loader
│   │   │   ├── augmentations/  # SimCLR/MAE transforms
│   │   │   ├── models/         # ResNet-18, Projection Heads
│   │   │   ├── losses/         # NT-Xent, MSE
│   │   │   ├── trainers/       # Train loops
│   │   │   └── evaluation/     # t-SNE, kNN
│   │   └── utils/              # Helper functions
│   ├── scripts/                # CLI scripts (train.py, evaluate.py)
│   ├── storage/                # Local runtime data
│   │   ├── datasets/           # CIFAR-10 raw data
│   │   ├── checkpoints/        # Saved .pth weights
│   │   ├── embeddings/         # Saved .npy files
│   │   └── plots/              # Generated loss curves
│   └── tests/                  # Pytest API and ML tests
│
├── frontend/                   # === REACT FRONTEND ===
│   ├── package.json
│   ├── vite.config.js
│   ├── tailwind.config.js
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── assets/             # Images, icons
│       ├── config/             # Axios config
│       ├── api/                # API call functions
│       ├── store/              # Zustand state management
│       ├── hooks/              # Custom React hooks
│       ├── layouts/            # Sidebar, Topbar
│       ├── components/         # UI components (Buttons, Cards, Charts)
│       │   ├── charts/         # Recharts wrappers
│       │   ├── augmentation/   # Augmentation UI
│       │   ├── training/       # Training controls
│       │   ├── embeddings/     # t-SNE canvas
│       │   └── gemini/         # Gemini chat/insight UI
│       ├── pages/              # Dashboard, Lab, Settings pages
│       └── styles/             # Tailwind global CSS
│
├── database/                   # === SQLITE DATABASE ===
│   ├── schema.sql              # SQL DDL statements
│   ├── seed.sql                # Initial data
│   └── migrations/             # SQL migration files
│
└── scripts/                    # === ROOT SCRIPTS ===
    ├── setup_backend.sh
    ├── setup_frontend.sh
    └── start_dev.sh

    # 1. Backend folder me jayein
cd backend

# 2. Virtual environment banayein (Sirf pehli baar)
python -m venv venv

# 3. Virtual environment activate karein (Windows)
venv\Scripts\activate
# (Agar Mac/Linux hai toh: source venv/bin/activate)

# 4. Dependencies install karein (Sirf pehli baar)
pip install -r requirements.txt

# 5. Database setup karein (Sirf pehli baar)
python scripts/seed_database.py

# 6. Server start karein
python run.py


# 1. Frontend folder me jayein (root folder se)
cd frontend

# 2. Dependencies install karein (Sirf pehli baar)
npm install

# 3. React app start karein
npm run dev