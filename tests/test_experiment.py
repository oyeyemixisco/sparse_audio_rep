import numpy as np
import torch
from experiment import logmel, Autoencoder, pooled, fit, run


def test_logmel():
    x = logmel(np.zeros(8000), 8000)
    assert x.shape[1] == 40
    assert np.isfinite(x).all()


def test_autoencoder():
    x = torch.randn(4, 40)
    recon, z = Autoencoder()(x)
    assert recon.shape == x.shape
    assert z.shape == (4,64)
    assert (z >= 0).all()


def test_pooling():
    x = np.ones((5, 40))
    p = pooled([x, x])
    assert p.shape == (2,80)
    assert np.all(p[:,40:] == 0)


def test_training():
    torch.set_num_threads(2)
    x = np.random.default_rng(42).normal(size=(512,40)).astype('float32')
    model, losses = fit(x,.15,2,42)
    assert len(losses) == 2
    assert np.isfinite(losses).all()


def test_end_to_end(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    records = [(rng.normal(loc=i%2,size=(10,40)).astype('float32'),str(i%2),fold,str(i)) for fold in (1,5) for i in range(8)]
    report = run(records,tmp_path,epochs=1)
    assert report['train_recordings'] == report['test_recordings'] == 8
    assert (tmp_path/'comparison.png').exists()
    assert 0 <= report['metrics']['sparse']['accuracy'] <= 1
