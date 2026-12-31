#!/usr/bin/env python
"""Train a diffusion model on a DNS velocity record (GPU).

    python 1_dns.py simulate --output train_record --duration 10000 --spinup 100
    python 2_train.py --model Conv --record train_record --output trained

Settings of the paper: 10,000 t.u. training record, pairs of consecutive frames (0.1 t.u.), Adam with learning rate
1e-4, batch size 300 (Conv) or 150 (ConvAtt, ResAtt). The released weights are the epochs with the lowest training loss
(980 for Conv, 726 for ConvAtt, 864 for ResAtt); training was resumed from checkpoints several times. This script is a
condensed version of the training code; it reproduces the procedure, not the released weights.
"""
import argparse
import os

import numpy as np
import torch

from diffusion import MEAN, STD, DiffusionModel

MODELS = ('Conv', 'ConvAtt', 'ResAtt')


class FramePairs(torch.utils.data.Dataset):
    """Consecutive frame pairs (0, 1), (2, 3), ..., each shifted at random by -1, 0 or 1 frame."""

    def __init__(self, record):
        self.velocity = np.load(os.path.join(record, 'velocity.npy'), mmap_mode='r')
        self.mean, self.std = (np.array(v, np.float32)[:, None, None] for v in (MEAN, STD))

    def __len__(self):
        return len(self.velocity) // 2

    def __getitem__(self, index):
        start = 2 * index + int(torch.randint(-1, 2, (1,)))
        start = min(max(start, 0), len(self.velocity) - 2)
        return (np.asarray(self.velocity[start:start + 2], np.float32) - self.mean) / self.std


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=MODELS)
    p.add_argument('--record', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--epochs', type=int, default=1000)
    p.add_argument('--batch', type=int, help='default: 300 for Conv, 150 otherwise')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    os.makedirs(args.output, exist_ok=True)
    batch = args.batch or (300 if args.model == 'Conv' else 150)
    loader = torch.utils.data.DataLoader(FramePairs(args.record), batch_size=batch, shuffle=True, drop_last=True,
                                         num_workers=args.workers)
    model = DiffusionModel(args.model).to(args.device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    best = np.inf
    for epoch in range(args.epochs):
        losses = []
        for pair in loader:
            pair = pair.to(args.device)
            loss = model.training_loss(pair[:, 0], pair[:, 1])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f'epoch {epoch}: loss {np.mean(losses):.6f}', flush=True)
        if np.mean(losses) < best:
            best = np.mean(losses)
            torch.save(model.state_dict(), os.path.join(args.output, f'{args.model}.pt'))


if __name__ == '__main__':
    main()
