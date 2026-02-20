import torch
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt

# Dummy example structure for demo (replace with real pretrained model)
# In practice, load a trained pix2pix generator
# generator = torch.load("pix2pix_generator.pth", map_location="cpu")

transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
])

def show_result(input_img, output_img):
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1); plt.title("Input"); plt.imshow(input_img); plt.axis("off")
    plt.subplot(1,2,2); plt.title("Generated"); plt.imshow(output_img); plt.axis("off")
    plt.show()

# Example input (edge/sketch)
input_image = Image.open("input.jpg").convert("RGB")
input_tensor = transform(input_image).unsqueeze(0)

# Fake output for demo (replace with generator(input_tensor))
output_image = input_image  # placeholder for practical demo

show_result(input_image, output_image)