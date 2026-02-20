import torch
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Image loader
def load_image(img_path, max_size=400):
    image = Image.open(img_path).convert("RGB")
    size = max(image.size)
    scale = max_size / size
    size = tuple([int(x * scale) for x in image.size])

    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
    ])

    image = transform(image).unsqueeze(0)
    return image.to(device)

# Gram matrix for style loss
def gram_matrix(tensor):
    b, c, h, w = tensor.size()
    features = tensor.view(c, h * w)
    gram = torch.mm(features, features.t())
    return gram

# Load images
content = load_image("content.jpg")
style = load_image("style.jpg")

# Load pre-trained VGG19
vgg = models.vgg19(pretrained=True).features.to(device).eval()

# Target image (initially content image)
target = content.clone().requires_grad_(True).to(device)

# Optimizer
optimizer = optim.Adam([target], lr=0.003)

# Training loop
steps = 200  # You can increase to 500–1000 for better results
style_weight = 1e6
content_weight = 1

for step in range(steps):
    optimizer.zero_grad()

    target_features = vgg(target)
    content_features = vgg(content)
    style_features = vgg(style)

    content_loss = torch.mean((target_features - content_features) ** 2)
    style_loss = torch.mean((gram_matrix(target_features) - gram_matrix(style_features)) ** 2)

    total_loss = content_weight * content_loss + style_weight * style_loss
    total_loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"Step [{step}/{steps}] - Total Loss: {total_loss.item():.4f}")

# Display result
def show_image(tensor, title="Output"):
    image = tensor.clone().detach().cpu().squeeze(0)
    image = image.permute(1, 2, 0)
    plt.imshow(image)
    plt.title(title)
    plt.axis("off")
    plt.show()

show_image(target, "Stylized Image")