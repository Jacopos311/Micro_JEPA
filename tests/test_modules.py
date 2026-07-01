import torch
import torch.nn as nn

from micro_jepa.perception import Encoder
from micro_jepa.world_model import WorldModel


def test_encoder_uses_mlp_layers():
    encoder = Encoder(input_dim=5, latent_dim=4, hidden_dim=8)
    assert hasattr(encoder, "net")
    assert isinstance(encoder.net[0], nn.Linear)

    x = torch.randn(3, 5)
    z = encoder(x)

    assert z.shape == (3, 4)


def test_world_model_is_residual_and_shapes_match():
    world_model = WorldModel(latent_dim=4, action_dim=2, hidden_dim=8)
    z_t = torch.randn(3, 4)
    a_t = torch.randn(3, 2)

    z_next = world_model(z_t, a_t)

    assert z_next.shape == (3, 4)
    assert torch.allclose(z_next, z_t + world_model.net(torch.cat([z_t, a_t], dim=-1)))
