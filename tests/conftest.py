import pytest


def pytest_addoption(parser):
    parser.addoption("--experiment-config", default=None, help="Preset used by real-data/CUDA integration checks")


@pytest.fixture
def config(pytestconfig):
    from eiaoar.config import load_config
    path = pytestconfig.getoption("--experiment-config")
    return load_config(path) if path else load_config()


@pytest.fixture(autouse=True)
def controlled_cpu_threads():
    import torch
    torch.set_num_threads(2)
