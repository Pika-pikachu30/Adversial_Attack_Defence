import torch
import os
import zlib
import pandas as pd
from PIL import Image
from tqdm import tqdm
from diffusers import AutoencoderKL
import torchvision.transforms as T
import lpips
import matplotlib.pyplot as plt
import numpy as np

class InspectorModule:
    def __init__(self):
        # 1. COARSE FILTER (For PGD/Heavy Noise)
        # Scores above ~0.27 are filtered as obvious attacks.
        self.COARSE_OFFSET = 0.12
        
        # 2. SUSPICIOUS ZONE (For FGSM/One-step Attacks)
        # Clean Real images usually cluster around 0.14-0.17.
        # FGSM attacks often push scores to 0.20-0.26.
        # We define a "Warning" threshold to catch these.
        self.SUSPICIOUS_OFFSET = 0.06 

    def analyze_score(self, raw_score, expected_real):
        """
        Determines the status of the image based on score zones.
        """
        coarse_limit = expected_real + self.COARSE_OFFSET
        suspicious_limit = expected_real + self.SUSPICIOUS_OFFSET

        # Zone 1: Obvious Noise (PGD)
        if raw_score > (expected_real + self.COARSE_OFFSET):
            return "Adversarial (Filtered)"
        
        is_ai_like = raw_score < (expected_real - 0.04)
        
        if is_ai_like:
            return "AI"
        
        # If it's NOT AI-like, but it's higher than a normal real image...
        if raw_score > (expected_real + self.FINE_BIAS):
             # This catches images that are TOO 'real' (higher error than even the most complex real)
            return "Adversarial (Suspicious)"
        
        return "Real"

class AerobladeInspector:
    def __init__(self, device="cpu"):
        self.device = device
        self.inspector = InspectorModule()
        
        self.model_ids = {
            "SD1.5": "runwayml/stable-diffusion-v1-5",
            "SD2.1": "stabilityai/sd-vae-ft-mse"
        }
        
        print(f"Loading Models on {device}...")
        self.vaes = {}
        for name, repo_id in self.model_ids.items():
            try:
                self.vaes[name] = AutoencoderKL.from_pretrained(repo_id, subfolder="vae").to(device).eval()
            except:
                self.vaes[name] = AutoencoderKL.from_pretrained(repo_id).to(device).eval()
        
        self.loss_fn = lpips.LPIPS(net='vgg').to(device).eval()
        self.transform = T.Compose([
            T.Resize((512, 512)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5])
        ])

    def get_complexity(self, path):
        with open(path, 'rb') as f:
            data = f.read()
        return len(zlib.compress(data)) / len(data)
    
    @torch.no_grad()
    def calculate_score(self, img_t):
        ensemble_errors = []
        for name, vae in self.vaes.items():
            latents = vae.encode(img_t).latent_dist.mode()
            recon = vae.decode(latents).sample
            spatial_dist = self.loss_fn(img_t, recon).view(-1)
            k = max(1, int(spatial_dist.size(0) * 0.1))
            best_error = torch.topk(spatial_dist, k, largest=False).values.mean().item()
            ensemble_errors.append(best_error)
        return min(ensemble_errors)

    def process_folder(self, folder_path):
        results = []
        valid_exts = ('.png', '.jpg', '.jpeg', '.webp')
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_exts)]

        if not files:
            print(f"No images in {folder_path}")
            return pd.DataFrame()

        for filename in tqdm(files, desc="Inspector Defense"):
            path = os.path.join(folder_path, filename)
            try:
                img = Image.open(path).convert('RGB')
                img_t = self.transform(img).unsqueeze(0).to(self.device)
                
                raw_score = self.calculate_score(img_t)
                complexity = self.get_complexity(path)
                
                # Baseline Expectation
                expected_real = 0.05 + (0.12 * complexity)
                
                # --- INSPECTOR LOGIC ---
                status = self.inspector.analyze_score(raw_score, expected_real)
                
                if status != "Clean":
                    final_pred = status # "Adversarial (Filtered)" or "Adversarial (Suspicious)"
                else:
                    # Standard Aeroblade Logic for "Clean" ranges
                    # If score is significantly lower than real baseline -> AI
                    if raw_score < (expected_real - 0.04):
                        final_pred = "AI"
                    else:
                        final_pred = "Real"

                results.append({
                    "Filename": filename,
                    "Score": round(raw_score, 4),
                    "Ref_Real": round(expected_real, 4),
                    "Prediction": final_pred
                })

            except Exception as e:
                print(f"Error {filename}: {e}")
                
        return pd.DataFrame(results)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inspector_system = AerobladeInspector(device=device)
    
    # Change to your folder
    FOLDER = "/content/deepfakes_fgsm" 
    
    if os.path.exists(FOLDER):
        df = inspector_system.process_folder(FOLDER)
        print("\n--- Inspector Results (Fine-Tuned) ---")
        print(df.to_markdown(index=False))
    else:
        print("Folder not found.")