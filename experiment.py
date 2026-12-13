import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy.signal import stft, resample_poly, chirp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from math import gcd

SR = 16000
N_MELS = 40


def logmel(audio, sr):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g)
    audio = np.pad(audio, (0, max(0, 512 - len(audio))))
    f, _, z = stft(audio, SR, nperseg=512, noverlap=256, boundary=None)
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(mel(0), mel(SR / 2), N_MELS + 2) / 2595) - 1)
    bank = np.maximum(0, np.minimum((f[None] - edges[:-2,None]) / np.diff(edges)[:-1,None],
                                    (edges[2:,None] - f[None]) / np.diff(edges)[1:,None]))
    return np.log(np.maximum(bank @ (np.abs(z) ** 2), 1e-10)).T.astype(np.float32)


def synthetic(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(SR * 2) / SR
    records = []
    for fold in range(1, 6):
        for label in range(4):
            for i in range(20):
                freq = rng.uniform(180, 400)
                if label == 0:
                    x = np.sin(2*np.pi*freq*t) * (0.6 + 0.4*np.sin(2*np.pi*3*t))
                elif label == 1:
                    x = chirp(t, freq, t[-1], freq*5)
                elif label == 2:
                    x = rng.normal(size=t.size) * (0.5 + 0.5*np.sin(2*np.pi*5*t))**4
                else:
                    x = np.sin(2*np.pi*freq*t) + 0.5*np.sin(2*np.pi*freq*2.7*t)
                x = x + rng.normal(0, rng.uniform(.03,.25), t.size)
                records.append((logmel(x, SR), ['modulated tone','chirp','noise pulses','two tones'][label], fold, f'{fold}-{label}-{i}'))
    return records


def esc50(root):
    root = Path(root)
    records = []
    with (root/'meta/esc50.csv').open() as f:
        for row in csv.DictReader(f):
            x, sr = sf.read(root/'audio'/row['filename'])
            records.append((logmel(x, sr), row['category'], int(row['fold']), row['filename']))
    return records


class Autoencoder(nn.Module):
    def __init__(self, latent=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(N_MELS, latent), nn.ReLU())
        self.decoder = nn.Linear(latent, N_MELS)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def fit(x, penalty, epochs, seed):
    torch.manual_seed(seed)
    model = Autoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=512, shuffle=True, generator=torch.Generator().manual_seed(seed))
    history = []
    for epoch in range(epochs):
        total = 0
        for (batch,) in loader:
            recon, z = model(batch)
            loss = (recon-batch).square().mean() + penalty*z.abs().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(batch)
        history.append(total/len(x))
    return model, history


def pooled(sequences):
    return np.stack([np.concatenate([x.mean(0), x.std(0)]) for x in sequences])


def run(records, out, epochs=12, seed=42, penalty=.15, test_fold=5, dataset='synthetic'):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    train = [r for r in records if r[2] != test_fold]
    test = [r for r in records if r[2] == test_fold]
    if not train or not test:
        raise ValueError('Both train and test folds must contain recordings')
    scaler = StandardScaler().fit(np.concatenate([r[0] for r in train]))
    a = [scaler.transform(r[0]).astype(np.float32) for r in train]
    b = [scaler.transform(r[0]).astype(np.float32) for r in test]
    ya, yb = [r[1] for r in train], [r[1] for r in test]
    x, xt = np.concatenate(a), np.concatenate(b)
    metrics = {}
    def classify(u,v):
        clf = LogisticRegression(max_iter=1000).fit(pooled(u), ya)
        pred = clf.predict(pooled(v))
        return {'accuracy': float(accuracy_score(yb,pred)), 'macro_f1': float(f1_score(yb,pred,average='macro',zero_division=0))}
    metrics['logmel'] = classify(a,b)
    fig, axes = plt.subplots(2, 2, figsize=(10,6))
    for j,(name,p) in enumerate([('standard',0.),('sparse',penalty)]):
        model, history = fit(x,p,epochs,seed)
        with torch.no_grad():
            recon,z = model(torch.from_numpy(xt))
            z = z.numpy(); recon = recon.numpy()
            za = [model.encoder(torch.from_numpy(v)).numpy() for v in a]
            zb = [model.encoder(torch.from_numpy(v)).numpy() for v in b]
        metrics[name] = {**classify(za,zb), 'reconstruction_mse':float(np.mean((recon-xt)**2)),
                         'zero_activation_fraction':float(np.mean(z <= 1e-6)), 'mean_absolute_activation':float(np.abs(z).mean()), 'training_loss':history}
        torch.save(model.state_dict(), out/f'{name}.pt')
        axes[0,j].imshow(zb[0].T, aspect='auto', origin='lower'); axes[0,j].set_title(name+' latent activations')
        axes[0,j].set_xlabel('Frame'); axes[0,j].set_ylabel('Unit')
        axes[1,j].imshow(recon[:len(b[0])].T, aspect='auto', origin='lower'); axes[1,j].set_title(name+' reconstruction')
        axes[1,j].set_xlabel('Frame'); axes[1,j].set_ylabel('Mel bin')
    fig.tight_layout(); fig.savefig(out/'activations.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(11,3.8))
    for ax,key,title in zip(axes,['accuracy','reconstruction_mse','zero_activation_fraction'],['Downstream accuracy','Reconstruction MSE','Inactive feature fraction']):
        names = [n for n in metrics if key in metrics[n]]
        ax.bar(names,[metrics[n][key] for n in names]); ax.set_title(title); ax.tick_params(axis='x',rotation=20)
    fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=140); plt.close(fig)
    report = {'dataset':dataset,'seed':seed,'epochs':epochs,'test_fold':test_fold,'train_recordings':len(train),'test_recordings':len(test),'classes':sorted(set(ya+yb)),'sparse_penalty':penalty,'metrics':metrics}
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--esc50', type=Path)
    parser.add_argument('--out', default='results/demo')
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--penalty',type=float,default=.15)
    parser.add_argument('--test-fold',type=int,choices=range(1,6),default=5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(esc50(args.esc50) if args.esc50 else synthetic(args.seed),args.out,args.epochs,args.seed,args.penalty,args.test_fold,'ESC-50' if args.esc50 else 'synthetic')
