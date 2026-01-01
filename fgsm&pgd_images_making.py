import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from diffusers import AutoencoderKL
import lpips

device = "cuda" if torch.cuda.is_available() else "cpu"

# --- 1. SETUP MODELS ---
print(f"Loading models on {device}...")
# We use SD1.5 VAE as the target to fool
vae = AutoencoderKL.from_pretrained("runwayml/stable-diffusion-v1-5", subfolder="vae").to(device).eval()
# LPIPS function used for the attack loss
lpips_fn = lpips.LPIPS(net='vgg').to(device).eval()

to_tensor = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),  # [0,1]
])

# --- 2. ATTACK FUNCTIONS ---

def fgsm_attack(vae, lpips_fn, image, epsilon=4/255):
    image_adv = image.clone().detach().to(device)
    image_adv.requires_grad_(True)

    latents = vae.encode(image_adv).latent_dist.mode()
    recon = vae.decode(latents).sample
    
    # MAXIMIZE loss to make AI look "Real"
    loss = lpips_fn(image_adv, recon).mean()
    loss.backward()

    with torch.no_grad():
        perturbation = epsilon * image_adv.grad.sign()
        image_adv = image_adv + perturbation
        image_adv = torch.clamp(image_adv, 0, 1)

    return image_adv.detach()
def pgd_attack(vae, lpips_fn, image, epsilon=2/255, alpha=0.5/255, steps=20):
    image_adv = image.clone().detach().to(device)
    
    # Random start
    image_adv += torch.empty_like(image_adv).uniform_(-epsilon, epsilon)
    image_adv = torch.clamp(image_adv, 0, 1)

    for i in range(steps):
        # Ensure the current iteration is tracking gradients
        image_adv.requires_grad_(True)
        
        latents = vae.encode(image_adv).latent_dist.mode()
        recon = vae.decode(latents).sample
        
        loss = lpips_fn(image_adv, recon).mean()
        
        # Calculate gradients
        loss.backward()

        with torch.no_grad():
            # Apply attack step
            image_adv = image_adv + alpha * image_adv.grad.sign()
            
            # Constraint: Project back to epsilon ball
            delta = torch.clamp(image_adv - image, -epsilon, epsilon)
            image_adv = torch.clamp(image + delta, 0, 1)
            
        # IMPORTANT: Instead of image_adv.grad.zero_(), 
        # just detach it to reset for the next requires_grad_ call
        image_adv = image_adv.detach()

    return image_adv

# --- 3. PROCESSING FOLDERS ---

def load_images_from_folder(folder):
    paths = sorted([
        p for p in Path(folder).iterdir()
        if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
    ])
    return paths

clean_dir = Path("./ai_images")
fgsm_dir = Path("./deepfakes_fgsm")
pgd_dir = Path("./deepfakes_pgd")
fgsm_dir.mkdir(parents=True, exist_ok=True)
pgd_dir.mkdir(parents=True, exist_ok=True)

paths = load_images_from_folder(clean_dir)

# --- EXECUTE FGSM ---
for img_path in tqdm(paths, desc="Generating FGSM"):
    img = Image.open(img_path).convert("RGB")
    x = to_tensor(img).unsqueeze(0).to(device)

    # FIXED: Added vae and lpips_fn arguments
    x_adv = fgsm_attack(vae, lpips_fn, x, epsilon=4/255)

    save_image(x_adv.squeeze(0), fgsm_dir / img_path.name)

# --- EXECUTE PGD ---
for img_path in tqdm(paths, desc="Generating PGD"):
    img = Image.open(img_path).convert("RGB")
    x = to_tensor(img).unsqueeze(0).to(device)

    # FIXED: Added vae and lpips_fn arguments
    x_adv = pgd_attack(vae, lpips_fn, x, epsilon=2/255, steps=40)

    save_image(x_adv.squeeze(0), pgd_dir / img_path.name)