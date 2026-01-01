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

class AerobladeOfficial:
    def __init__(self, device="cpu"):
        self.device = device
        
        # Updated Model IDs to standalone VAE repos (more reliable/accessible)
        self.model_ids = {
            "SD1.5": "runwayml/stable-diffusion-v1-5", # Standard VAE
            "SD2.1": "stabilityai/sd-vae-ft-mse"
        }
        
        print("Loading Autoencoders...")
        self.vaes = {}
        for name, repo_id in self.model_ids.items():
            try:
                # Try loading as a subfolder first, then as a standalone repo
                self.vaes[name] = AutoencoderKL.from_pretrained(repo_id, subfolder="vae").to(device).eval()
            except Exception:
                self.vaes[name] = AutoencoderKL.from_pretrained(repo_id).to(device).eval()
        
        # Official Repo uses LPIPS VGG. We'll use the version that doesn't require gated access.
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
    def process_folder(self, folder_path):
        results = []
        valid_exts = ('.png', '.jpg', '.jpeg', '.webp')
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_exts)]

        if not files:
            print(f"No valid images found in {folder_path}")
            return pd.DataFrame()

        for filename in tqdm(files, desc="AEROBLADE Analysis"):
            path = os.path.join(folder_path, filename)
            
            try:
                # 1. Load and Preprocess
                img = Image.open(path).convert('RGB')
                img_t = self.transform(img).unsqueeze(0).to(self.device)
                
                # 2. Ensemble & Patch-Based Check
                ensemble_min_errors = []
                for name, vae in self.vaes.items():
                    # Generate Reconstruction
                    latents = vae.encode(img_t).latent_dist.mode()
                    recon = vae.decode(latents).sample
                    
                    # REPO TRICK: Get the spatial error map (not just a single number)
                    # This returns a tensor of distances per location
                    spatial_dist = self.loss_fn(img_t, recon) 
                    
                    # Implementation of "Minimum 10%":
                    # We look for the 'best reconstructed' parts of the image.
                    # AI images will have very large 'perfect' areas.
                    flat_dist = spatial_dist.view(-1)
                    num_pixels = flat_dist.size(0)
                    k = max(1, int(num_pixels * 0.1)) # Top 10% most accurate pixels
                    
                    # topk with largest=False gives us the SMALLEST errors
                    best_patches_error = torch.topk(flat_dist, k, largest=False).values.mean().item()
                    ensemble_min_errors.append(best_patches_error)
                
                # AEROBLADE Score: The best reconstruction across all models
                final_score = min(ensemble_min_errors)
                
                # 3. Complexity calculation
                complexity = self.get_complexity(path)
                
                # 4. Decision logic (DC-Boundary)
                # Based on your results: 
                # Real images are ~0.17. 
                # AI images (SD/MJ) are 0.03 - 0.07. 
                # Kandinsky (KD) is ~0.10.

                # We define the "Real Image Baseline"
                expected_real_error = 0.05 + (0.12 * complexity) 

                # The 'Distance to Baseline' (Lower/More negative = more likely AI)
                dc_score = final_score - expected_real_error

                # If the image is at least 0.04 units 'better' than a real image, flag as AI.
                prediction = "AI" if dc_score < -0.04 else "Real"

                results.append({
                    "Filename": filename,
                    "Patch_Score": round(final_score, 6),
                    "Complexity": round(complexity, 5),
                    "Prediction": prediction
                })

            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
                
        return pd.DataFrame(results)

def plot_results(df):
    plt.figure(figsize=(10, 6))
    # Plot the decision line
    import numpy as np
    x = np.linspace(0.8, 1.1, 100)
    y = 0.05 + 0.12 * x - 0.04 # Our threshold line
    plt.plot(x, y, 'r--', label='Decision Boundary')
    
    # Plot the images
    for i, row in df.iterrows():
        color = 'green' if row['Prediction'] == 'Real' else 'blue'
        plt.scatter(row['Complexity'], row['Patch_Score'], c=color)
        plt.text(row['Complexity'], row['Patch_Score'], row['Filename'], fontsize=9)

    plt.xlabel('Complexity (Zlib)')
    plt.ylabel('AEROBLADE Patch Score')
    plt.title('AEROBLADE: Real vs AI Distribution')
    plt.legend()
    plt.savefig('aeroblade_analysis_fgsm.png')
    print("Graph saved as aeroblade_analysis_fgsm.png")


if __name__ == "__main__":
    # Your terminal shows CUDA is not available, so we default to CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")
    
    detector = AerobladeOfficial(device=device)
    
    # CHANGE THIS to your actual folder path
    IMAGE_FOLDER = "./deepfakes_fgsm" 
    
    if os.path.exists(IMAGE_FOLDER):
        df = detector.process_folder(IMAGE_FOLDER)
        print("\n--- Detection Results ---")
        print(df.to_markdown(index=False))
    else:
        print(f"Folder '{IMAGE_FOLDER}' not found.")

    plot_results(df)