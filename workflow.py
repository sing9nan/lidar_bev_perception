import torch
import random
from helper import write_json
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from data import BEVDataset
import time
def device_name(name):
    """Select CUDA when available, while retaining CPU smoke-test support."""
    return (
        "cuda"
        if name == "auto" and torch.cuda.is_available()
        else ("cpu" if name == "auto" else name)
    )

def train(args):
    from detector import Detector
    from loss_function import total_loss 
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = device_name(args.device)
    use_amp = device == "cuda"
    
    train_data = BEVDataset("data/train.npz")
    val_data = BEVDataset("data/val.npz")
    loader = DataLoader(
        train_data,
        batch_size= 2 if args.overfit else args.batch_size,
        num_workers=args.workers,
        shuffle=True,
        pin_memory=use_amp,
    )
    validation = DataLoader(
        val_data,
        batch_size= 2 if args.overfit else args.batch_size,
        num_workers=args.workers,
        pin_memory=use_amp,
    )

    model = Detector().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params:,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    epochs = 1 if args.smoke else max(args.epochs, 1)

    history = []
    best = -1.0
    best_checkpoint = None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        all_losses = []
        epoch_start = time.perf_counter()
        bar = tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False, dynamic_ncols=True)
        for batch_index, batch in enumerate(bar, 1):
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_amp):
                optimizer.zero_grad(set_to_none=True)
                bev, target, boxes, mask  = batch
                bev = bev.to(device)
                target = {k: v.to(device) for k, v in target.items()}
                predict = model(bev)
                loss, terms = total_loss(predict, target)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                all_losses = {k: float(t.detach()) for k, t in terms.items()}
                
            bar.set_postfix(loss=f"{np.mean(losses):.4f}") 

        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            terms=all_losses,
            seconds=time.perf_counter() - epoch_start,
        )
        history.append(row)
        if(args.smoke):
            write_json(args.output / "smoke_training_curve.json", history)
        else:
            write_json(args.output / "training_curve.json", history)
