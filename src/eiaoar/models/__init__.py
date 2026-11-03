"""Small CIFAR-10 CNN shared by the planned training methods."""

from torch import nn


class SmallCNN(nn.Module):
    architecture_id = "small_cnn_v1"

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(2048, 128), nn.ReLU(), nn.Linear(128, 10))
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.classifier[-1].weight)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError("Expected [B,3,32,32] image tensors")
        return self.classifier(self.features(x))


def build_model(config):
    return SmallCNN()


def describe_model(model):
    return {"architecture": model.architecture_id, "layers": str(model),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "initialization": "Kaiming normal conv/hidden weights; Xavier uniform output; zero biases"}
