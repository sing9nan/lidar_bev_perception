import torch
import random
from helper import write_json
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from data import BEVDataset
import time
from torch.utils.data import DataLoader, Subset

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
    from bev_rast import decode_prediction
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = device_name(args.device)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_data = BEVDataset("data/train.npz", args.overfit)
    val_data = BEVDataset("data/val.npz", False) 
    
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
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                optimizer.zero_grad(set_to_none=True)
                bev, target, boxes, mask  = batch
                bev = bev.to(device)
                target = {k: v.to(device) for k, v in target.items()}
                predict = model(bev)
                loss, terms = total_loss(predict, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
                all_losses.append({k: float(t.detach()) for k, t in terms.items()})
                
            bar.set_postfix(loss=f"{np.mean(losses):.4f}") 

        terms_mean = {k: float(np.mean([d[k] for d in all_losses])) for k in all_losses[0]}
        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            terms=terms_mean,
            seconds=time.perf_counter() - epoch_start,
        )
        history.append(row)
        if(args.smoke):
            write_json(args.output / "smoke_training_curve.json", history)
        else:
            write_json(args.output / "training_curve.json", history)
    if(args.overfit):
        bar = tqdm(loader, desc=f"epoch {epoch}/{epochs}", leave=False, dynamic_ncols=True)
        records = []
        frame_id = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(bar, 1):
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                    model.eval()
                    bev, target, boxes, mask  = batch
                    bev = bev.to(device)
                    target = {k: v.to(device) for k, v in target.items()}
                    predict = model(bev)
        
                    to_list = lambda a: np.asarray(a).tolist()      # or a.detach().cpu().tolist() for tensors
                    pred_boxes = decode_prediction(predict)
                    
                    for b, pred in enumerate(pred_boxes):
                        gt = boxes[b][mask[b].to(torch.bool)]      # drop the padded rows
                        records.append({
                            "frame": frame_id,
                            "pred_boxes":  to_list(pred["boxes"]),   # (n_pred, 7)
                            "pred_scores": to_list(pred["scores"]),
                            "gt_boxes":    to_list(gt),              # (n_gt, 7)
                        })
                        frame_id += 1
        write_json(args.output / "box.json", records)
