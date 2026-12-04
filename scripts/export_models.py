import sys
from pathlib import Path

import torch
import torch.nn as nn
import onnx

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.vae import ConvVAE
from src.mdn_rnn import MDNRNN

class EncoderWrapper(nn.Module):

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x):
        return self.vae.encode(x)


class DecoderWrapper(nn.Module):

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, z):
        return self.vae.decode(z)


def export_vae(output_dir):

    checkpoint = torch.load(
        "models/vae/best.pt",
        map_location="cpu",
        weights_only=False
    )

    vae = ConvVAE(latent_dim=32)
    vae.load_state_dict(checkpoint["model_state_dict"])
    vae.eval()
    vae.requires_grad_(False)

    encoder = EncoderWrapper(vae).eval()
    decoder = DecoderWrapper(vae).eval()

    dummy_image = torch.rand(1, 3, 64, 64)
    dummy_latent = torch.randn(1, 32)

    encoder_path = output_dir / "encoder.onnx"
    decoder_path = output_dir / "decoder.onnx"

    torch.onnx.export(
        encoder,
        (dummy_image,),
        str(encoder_path),
        input_names=["image"],
        output_names=["mu", "logvar"],
        opset_version=17,
        dynamo=False
    )

    torch.onnx.export(
        decoder,
        (dummy_latent,),
        str(decoder_path),
        input_names=["z"],
        output_names=["reconstruction"],
        opset_version=17,
        dynamo=False
    )

    for path in [encoder_path, decoder_path]:

        onnx.checker.check_model(str(path))

        size_mb = path.stat().st_size / 1e6

        print(f"{path.name}: {size_mb:.2f} MB")
        print("ONNX validation passed.")

class MDNRNNWrapper(nn.Module):

    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, z, action, h, c):

        logits, means, log_stds, hidden = self.rnn(
            z, action, (h, c)
        )

        h_next, c_next = hidden

        return logits, means, log_stds, h_next, c_next


def export_mdn_rnn(output_dir):

    checkpoint = torch.load(
        "models/mdn_rnn_expanded/best.pt",
        map_location="cpu",
        weights_only=False
    )

    rnn = MDNRNN()
    rnn.load_state_dict(checkpoint["model_state_dict"])
    rnn.eval()
    rnn.requires_grad_(False)

    wrapper = MDNRNNWrapper(rnn).eval()

    z = torch.randn(1, 1, 32)
    action = torch.zeros(1, 1, 3)
    h = torch.zeros(1, 1, 256)
    c = torch.zeros(1, 1, 256)

    path = output_dir / "mdn_rnn.onnx"

    torch.onnx.export(
        wrapper,
        (z, action, h, c),
        str(path),
        input_names=[
            "z",
            "action",
            "h",
            "c"
        ],
        output_names=[
            "logits",
            "means",
            "log_stds",
            "h_next",
            "c_next"
        ],
        opset_version=17,
        dynamo=False
    )

    onnx.checker.check_model(str(path))

    print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")
    print("ONNX validation passed.")

def main():

    output_dir = Path("models/onnx")
    output_dir.mkdir(parents=True, exist_ok=True)

    export_vae(output_dir)
    export_mdn_rnn(output_dir)


if __name__ == "__main__":
    main()