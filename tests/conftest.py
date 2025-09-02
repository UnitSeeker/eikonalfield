"""
Shared pytest fixtures for the NeRF project tests.
"""
import os
import tempfile
import pytest
import torch
import numpy as np
from pathlib import Path
from unittest.mock import Mock, MagicMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def sample_config():
    """Provide a sample configuration for testing."""
    return {
        'expname': 'test_experiment',
        'basedir': './logs',
        'datadir': './data/nerf_synthetic/lego',
        'dataset_type': 'blender',
        'N_samples': 64,
        'N_importance': 128,
        'N_rand': 1024,
        'lrate': 5e-4,
        'lrate_decay': 250,
        'chunk': 1024*4,
        'netchunk': 1024*16,
        'no_batching': True,
        'no_reload': False,
        'ft_path': None,
        'N_iters': 200000,
        'img_i': -1,
        'img_o': -1,
        'N_vis': 5,
        'vis_every': 25000,
        'i_print': 100,
        'i_img': 500,
        'i_weights': 10000,
        'i_testset': 50000,
        'i_video': 50000,
        'render_only': False,
        'render_test': False,
        'render_factor': 0,
        'precrop_iters': 0,
        'precrop_frac': .5,
        'raw_noise_std': 0.,
        'lindisp': False,
        'perturb': 1.,
        'use_viewdirs': True,
        'i_embed': 0,
        'multires': 10,
        'multires_views': 4,
        'netdepth': 8,
        'netwidth': 256,
        'netdepth_fine': 8,
        'netwidth_fine': 256,
        'white_bkgd': True,
        'half_res': False,
        'testskip': 8
    }


@pytest.fixture
def mock_torch_device(mocker):
    """Mock torch device selection."""
    device = torch.device('cpu')
    mocker.patch('torch.cuda.is_available', return_value=False)
    yield device


@pytest.fixture
def sample_rays():
    """Generate sample rays for testing."""
    batch_size = 32
    H, W = 100, 100
    focal = 50.0
    
    # Generate ray origins and directions
    rays_o = torch.randn(batch_size, 3)
    rays_d = torch.randn(batch_size, 3)
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)  # Normalize
    
    return rays_o, rays_d


@pytest.fixture
def sample_image_data():
    """Generate sample image data for testing."""
    H, W = 100, 100
    images = torch.randn(20, H, W, 3)  # 20 images
    poses = torch.randn(20, 4, 4)     # 20 camera poses
    focal = torch.tensor(50.0)
    
    return images, poses, focal


@pytest.fixture
def mock_dataset():
    """Mock dataset for testing data loading."""
    dataset = Mock()
    dataset.images = torch.randn(20, 100, 100, 3)
    dataset.poses = torch.randn(20, 4, 4)
    dataset.render_poses = torch.randn(40, 4, 4)
    dataset.hwf = [100, 100, 50.0]
    dataset.i_split = [list(range(0, 16)), list(range(16, 18)), list(range(18, 20))]
    return dataset


@pytest.fixture
def mock_nerf_model():
    """Mock NeRF model for testing."""
    model = MagicMock()
    model.return_value = torch.randn(64, 4)  # [N_samples, 4] (rgb + sigma)
    return model


@pytest.fixture
def sample_network_weights():
    """Generate sample network weights for testing."""
    return torch.randn(1000)  # Flattened weights


@pytest.fixture
def mock_config_args():
    """Mock configuration arguments."""
    args = Mock()
    args.config = None
    args.expname = 'test'
    args.basedir = './logs'
    args.datadir = './data'
    args.dataset_type = 'blender'
    args.N_samples = 64
    args.N_importance = 128
    args.chunk = 1024
    args.netchunk = 1024*8
    args.render_only = False
    args.white_bkgd = True
    args.half_res = False
    return args


@pytest.fixture
def temp_log_dir(temp_dir):
    """Create a temporary log directory."""
    log_dir = temp_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    return log_dir


@pytest.fixture
def temp_data_dir(temp_dir):
    """Create a temporary data directory."""
    data_dir = temp_dir / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


@pytest.fixture(autouse=True)
def suppress_cuda_warnings():
    """Suppress CUDA-related warnings during testing."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture
def sample_transforms():
    """Generate sample transformation matrices."""
    batch_size = 10
    transforms = torch.eye(4).unsqueeze(0).repeat(batch_size, 1, 1)
    # Add some random rotation and translation
    transforms[:, :3, :3] = torch.randn(batch_size, 3, 3)
    transforms[:, :3, 3] = torch.randn(batch_size, 3)
    return transforms


@pytest.fixture
def mock_imageio(mocker):
    """Mock imageio for testing image I/O operations."""
    mock_imread = mocker.patch('imageio.imread')
    mock_imread.return_value = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    yield mock_imread