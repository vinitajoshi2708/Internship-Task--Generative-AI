import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

# Load model
model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)

# Move to GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = pipe.to(device)

# Input prompt
prompt = "A beautiful sunset over mountains, digital art, high resolution"

# Generate image
image = pipe(prompt, guidance_scale=7.5).images[0]

# Save output
image.save("generated_image.png")

print("Image generated and saved as generated_image.png")