import torch
import torch.nn.functional as F

def focal_loss(target: torch.Tensor, logits: torch.Tensor, focal_strength:int=2):
    prob = torch.sigmoid(logits)
    loss = torch.sum(((target == 1)* (1 - prob)**focal_strength) * F.logsigmoid(logits) + (1-target)**4 * (prob**focal_strength) * F.logsigmoid(-logits))
    N_centers = torch.sum(target==1)
    return -loss / max(N_centers,1) 

def regression_loss(target: torch.Tensor, predict: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor):
    # idx: flat index of centers; valid idx valid or not
    predict = torch.flatten(predict,-2,-1)
    idx = idx.long()[:, None, :].expand(-1, predict.shape[1], -1) 
    pred = predict.gather(2, idx).transpose(1, 2)

    return F.l1_loss(pred[valid],target[valid],reduction="sum")/ valid.sum().clamp(min=1) 

def total_loss(predict, targets):
    losses = {"heatmap": focal_loss(targets["heatmap"], predict["heatmap"])}
    for name in ("reg", "height", "dims", "rot"):
        losses[name] = regression_loss(targets[name], predict[name], targets["inds"], targets["mask"])
    return sum(losses.values()), losses 

