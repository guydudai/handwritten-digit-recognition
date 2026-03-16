from torchvision import datasets, transforms
# ToTensor() turns a PIL image into a PyTorch tensor and scales pixels to [0,1]
mnist_train = datasets.MNIST(
    root="./data", train=True, download=True, transform=transforms.ToTensor()
)
mnist_test = datasets.MNIST(
    root="./data", train=False, download=True, transform=transforms.ToTensor()
)