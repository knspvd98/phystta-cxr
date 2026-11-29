import torch

from phystta.intervention.eraser import LinearSubspaceEraser, SteeringEraser
from phystta.intervention.online import MixtureEraserAdaptor, FastSteeringAdaptor, EntropySteeringAdaptor


def test_mixture_adaptor_shape():
    D, k = 6, 2
    e1 = LinearSubspaceEraser(torch.randn(D, k))
    e2 = LinearSubspaceEraser(torch.randn(D, k))
    weight_net = torch.nn.Sequential(torch.nn.Linear(1, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    adaptor = MixtureEraserAdaptor([e1, e2], weight_net)
    z = torch.randn(5, D)
    scores = torch.randn(5, 1)
    out = adaptor(z, scores)
    assert out.shape == z.shape


def test_fast_steering_adaptor_shape():
    D, k = 6, 3
    V = torch.randn(D, k)
    mlp = torch.nn.Sequential(torch.nn.Linear(D, 4), torch.nn.ReLU(), torch.nn.Linear(4, k), torch.nn.Tanh())
    eraser = SteeringEraser(V, mlp)
    probe_w = torch.randn(D)
    adaptor = FastSteeringAdaptor(eraser, probe_w, head_w=None)
    z = torch.randn(7, D)
    out = adaptor(z)
    assert out.shape == z.shape


def test_entropy_steering_adaptor_shape():
    D, k = 6, 2
    V = torch.randn(D, k)
    mlp = torch.nn.Sequential(torch.nn.Linear(D, 4), torch.nn.ReLU(), torch.nn.Linear(4, k), torch.nn.Tanh())
    eraser = SteeringEraser(V, mlp)
    head = torch.nn.Linear(D, 3)
    adaptor = EntropySteeringAdaptor(eraser, head, steps=2, lr=1e-2)
    z = torch.randn(4, D)
    out = adaptor(z)
    assert out.shape == z.shape


def test_entropy_adaptation_preserves_head_state_and_is_sample_local():
    eraser = SteeringEraser(torch.eye(2, 1), torch.nn.Linear(2, 1))
    head = torch.nn.Sequential(torch.nn.BatchNorm1d(2), torch.nn.Dropout(.5), torch.nn.Linear(2, 1))
    head[1].eval()
    before = {k: v.clone() for k, v in head.state_dict().items()}
    adaptor = EntropySteeringAdaptor(eraser, head, steps=2)
    x = torch.tensor([[1., -1.], [0., 3.]])

    batched = adaptor(x)
    torch.testing.assert_close(batched[:1], adaptor(x[:1]))
    assert head.training and not head[1].training
    assert all(parameter.grad is None for parameter in head.parameters())
    for key, value in head.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_mc_dropout_restores_individual_module_modes():
    from phystta.models.base import BaseModel

    class DropoutModel(BaseModel):
        def __init__(self):
            super().__init__(1)
            self.norm = torch.nn.BatchNorm1d(2)
            self.dropout = torch.nn.Dropout(.5)

        def forward(self, x):
            return self.dropout(self.norm(x))

    model = DropoutModel()
    model.dropout.eval()
    x = torch.ones(8, 2)
    mean, entropy = model.mc_dropout_predict(x)
    assert (entropy >= 0).all()
    assert not mean.requires_grad
    assert model.training and model.norm.training and not model.dropout.training
    torch.testing.assert_close(model.norm.running_mean, torch.zeros(2))
