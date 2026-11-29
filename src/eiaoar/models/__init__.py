"""Small CIFAR-10 CNN shared by the planned training methods."""

from torch import nn


class SmallCNN(nn.Module):
    architecture_id = "small_cnn_v1"

    def __init__(self, architecture_id="small_cnn_v1"):
        super().__init__()
        self.architecture_id = architecture_id
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        classifier = [nn.Flatten(), nn.Linear(2048, 128)]
        if architecture_id == "small_cnn_v3":
            # Normalize each image's hidden activations independently before the ReLU.
            classifier.append(nn.LayerNorm(128, elementwise_affine=False))
        self.classifier = nn.Sequential(*classifier, nn.ReLU(), nn.Linear(128, 10))
        # Gain 1 reduces initial activation and gradient scales while preserving the same layers.
        nonlinearity = "relu" if architecture_id == "small_cnn_v1" else "linear"
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(layer.weight, nonlinearity=nonlinearity)
                nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.classifier[-1].weight)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 32, 32):
            raise ValueError("Expected [B,3,32,32] image tensors")
        return self.classifier(self.features(x))


def build_model(config):
    return SmallCNN(config.model["name"])


def describe_model(model):
    hidden_init = "Kaiming normal conv/hidden weights"
    if model.architecture_id in ("small_cnn_v2", "small_cnn_v3"):
        hidden_init += " (gain 1)"
    return {"architecture": model.architecture_id, "layers": str(model),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "initialization": f"{hidden_init}; Xavier uniform output; zero biases"}
