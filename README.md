# Image Dehazing using FFA-Net

This project implements a robust **Image Dehazing** pipeline powered by the [FFA-Net (Feature Fusion Attention Network)](https://arxiv.org/abs/1911.07559) architecture, paired with a modern, user-friendly **FastAPI Web Interface**. It allows users to easily upload hazy images and instantly receive clear, dehazed results!

## ✨ Features

- **Deep Learning Powered**: Utilizes the state-of-the-art FFA-Net model for highly accurate single-image dehazing.
- **FastAPI Backend**: Asynchronous, blazing-fast API for processing images locally.
- **Interactive Web UI**: A beautiful, drag-and-drop frontend to process images without messing with command line scripts.
- **Real-Time Metrics Analysis**: Optionally upload a *Ground Truth (Clean)* image to calculate and compare **PSNR** & **SSIM** scores between the original hazy image and the newly AI-dehazed output directly in the UI!

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.8+
- PyTorch >= 1.0 (with CUDA support highly recommended for GPU acceleration)

### Set Up
1. **Clone the repository**
   ```bash
   git clone https://github.com/KaleemAfrozShaik/Image-Dehazing-using-FF-NET.git
   cd Image-Dehazing-using-FF-NET
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Pre-Trained Models**
   The application expects the pre-trained weights to be located in `net/trained_models/ots_train_ffa_3_19.pk`.

## 🚀 Usage 

### Starting the Web Server (Recommended)
Run the FastAPI application with Uvicorn:
```bash
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Then, open your web browser and navigate to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

### CLI Usage (Training & Testing Original Scripts)
For academic research, batch inference, or training the model from scratch on the ITS/OTS dataset, you can still use the original CLI scripts:

**Evaluate via CLI:**
```bash
python net/test.py --task='ots' --test_imgs='test_imgs'
```
**Train via CLI:**
```bash
python net/main.py --net='ffa' --crop --crop_size=240 --blocks=19 --gps=3 --bs=2 --lr=0.0001 --trainset='ots_train' --testset='ots_test' --steps=1000000
```

## 📊 Sample Results 

Here is a visual estimation of the FFA-Net restoration performance.

| Original Hazy | Dehazed (FFA-Net) |
|:---:|:---:|
| <img src="fig/1400_2.png" width="300px"> | <img src="fig/1400_2_FFA.png" width="300px"> |
| <img src="fig/0099_0.9_0.16.jpg" width="300px"> | <img src="fig/0099_0_FFA.png" width="300px"> |

## 📚 Acknowledgements 
This repository builds upon and utilizes logic from the official PyTorch implementation of the AAAI 2020 paper:  
*[FFA-Net: Feature Fusion Attention Network for Single Image Dehazing](https://arxiv.org/abs/1911.07559)*.
