import torch
import random
from helper import write_json
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from data import BEVDataset
import time
from torch.utils.data import DataLoader, Subset
import copy
from pathlib import Path
import math

def device_name(name):
    """Select CUDA when available, while retaining CPU smoke-test support."""
    return (
        "cuda"
        if name == "auto" and torch.cuda.is_available()
        else ("cpu" if name == "auto" else name)
    )

def atomic_save(value, path):
    """Replace a complete checkpoint only after torch.save succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)

def train(args):
    from detector import Detector
    from loss_function import total_loss 
    from utils import decode_prediction, evaluate_frames
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = device_name(args.device)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_data = BEVDataset("data/train.npz", args.overfit, do_augment=args.augment and not args.overfit)
    val_data = BEVDataset("data/val.npz", args.overfit, False) 
    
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
    epochs = 2 if args.smoke else max(args.epochs, 1)

    total, warm = epochs * len(loader), len(loader)
    def lr_scale(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    start_epoch, best, history = 1, float(-1.0), []
    best_checkpoint = None
    if args.resume:
        ck = torch.load(args.output / "checkpoint_last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        best_checkpoint = ck["best_checkpoint"]
        
    for epoch in range(start_epoch, epochs + 1):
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
                scheduler.step()
                losses.append(float(loss.detach()))
                all_losses.append({k: float(t.detach()) for k, t in terms.items()})
            bar.set_postfix(loss=f"{np.mean(losses):.4f}") 

        model.eval()
        total_val_loss = []
        total_val_terms = []
        predictions, gt_boxes = [], []

        with torch.inference_mode():
            for batch in validation:
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                    bev, target, boxes, mask  = batch
                    bev = bev.to(device)
                    target = {k: v.to(device) for k, v in target.items()}
                    predict = model(bev)
                    val_loss, val_terms = total_loss(predict, target) 
                    total_val_loss.append(float(val_loss.detach()))
                    total_val_terms.append({k: float(t.detach()) for k, t in val_terms.items()})
                    predict = {k: v.float() for k, v in predict.items()}
                    predictions.extend(decode_prediction(predict, score_threshold=0.05, k=64))
                    for b in range(len(boxes)):
                        gt_boxes.append(boxes[b][mask[b].bool()].numpy())
            metrics = evaluate_frames(predictions, gt_boxes)
            metrics70 = evaluate_frames(predictions, gt_boxes, 0.7)
        # Loss curve    
        val_mean = float(np.mean(total_val_loss)) 
        terms_mean = {k: float(np.mean([d[k] for d in all_losses])) for k in all_losses[0]}
        val_terms_mean = {k: float(np.mean([d[k] for d in total_val_terms])) for k in total_val_terms[0]}
        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            terms=terms_mean,
            val_loss = val_mean,
            val_terms = val_terms_mean, 
            ap50=metrics["ap"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            ap70=metrics70["ap"],
            ground_truth_boxes=metrics["ground_truth_boxes"],
            predicted_boxes=metrics["predicted_boxes"],
            seconds=time.perf_counter() - epoch_start,
        )
        history.append(row)
        if(args.smoke):
            write_json(args.output / "smoke_training_curve.json", history)
        else:
            write_json(args.output / "training_curve.json", history)

        # Checkpoints
        ckpt = dict(
            model_state=model.state_dict(),
            epoch=epoch,
            metrics=metrics,
        )
        if metrics70["ap"] > best:
            best =  metrics70["ap"]
            best_checkpoint = copy.deepcopy(ckpt)
            best_checkpoint["model_state"] = {
                k: v.detach().cpu().clone() for k, v in ckpt["model_state"].items()
            } 
            best_path = (
                args.output / "smoke_checkpoint_best.pt"
                if args.smoke
                else  args.output / "checkpoint_best.pt"
            )
            atomic_save(best_checkpoint, best_path)

        recovery = dict(
            **ckpt,
            resume_format=1,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            ap50=metrics["ap"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            ap70=metrics70["ap"],
            ground_truth_boxes=metrics["ground_truth_boxes"],
            predicted_boxes=metrics["predicted_boxes"],
            history=history,
            best=best,
            best_checkpoint=best_checkpoint,
            args=args
        )
        if(not args.overfit):
            atomic_save(recovery, args.output / "checkpoint_last.pt")

        if not args.overfit and epoch % 5 == 0:
            atomic_save(ckpt, args.output / f"checkpoint_{epoch:03d}.pt")
        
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

def evaluate(args):
    from detector import Detector
    from utils import evaluate_frames, decode_prediction
    device = device_name(args.device)
    use_amp = device == "cuda"
    val_data = BEVDataset("data/val.npz", args.overfit, False) 
    validation = DataLoader(
        val_data,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=use_amp,
    )
    ck = torch.load(args.model, map_location=device, weights_only=False)

    model = Detector().to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    predictions, gt_boxes = [], []
    with torch.inference_mode():
        for bev, _, boxes, mask in validation:
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                output = model(bev.to(device))
            output = {k: v.float() for k, v in output.items()}
            predictions.extend(decode_prediction(output, score_threshold=0.05, k=64))
            for b in range(len(boxes)):
                gt_boxes.append(boxes[b][mask[b].bool()].numpy())

    for thr in (0.5, 0.7):
        metrics = evaluate_frames(predictions, gt_boxes, iou_threshold=thr)
        print(f"AP@{thr}: {metrics['ap']:.4f}")