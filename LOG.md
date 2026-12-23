## 2026-12-18
Finished: 
-LiDAR point cloud bev feature rasterization

### Key takeaway for the day
- Use multiple of 8,16,32 to craft image size of the input of CNN.
We want features stay in their original grid, so we can downsample and upsample it back
- Use flat index to perform bincount, reuse it with bincount + weight to sum features belong to same grid,
and scatter_reduce_ for (min,max,mean,sum).

## 2026-12-19
Finished: 
-Project 3D detection boxes to BEV map 
-2D Residual block, bev map encoder, prediction heads

### Key takeaway for the day
- When decompose with sin and cos, signs come from where the rotated car's forward and left arrows point on the
 BEV map. Rotate car coordinates first and then convert to map coordinates.
- Pre BN+activation vs Post BN+activation, pre keep the skip path free of relu and norm, which gives the gradient direct connection to early layers
- Remember to do normalization and activation after hidden layer
- When do normalization, can exclude bias, because normalization recenter the data
- When predicting probability, we can initialize the bias term to -2.19. The predicition start with 
near 0.1, which prevent swamping the loss.

## 2026-12-20
Finished: 
- Focal Loss, regression loss
- Dataset class, cli, training loop
- Overfit on 10 samples with 300 epochs, final loss: 0.087

### Key takeaway for the day
- Use logsigmoid to compute log p and log(1-p) with logsigmoid from the logits. no log(0), and no clamp is needed
- Use gather to pick entries(centers) in dense matrix from sparse indexs
- bf16 have same range as fp32 but less precise
- Focal loss positive term handel center loss, negative term handel non center with (1-target)^4 to reduce penalty for cells around the center
- l1 loss have reduction "mean" or "sum", whcich can normalize by myself

## 2026-12-21
Finished: 
- Decode prediction heatmap to 3D boxes with top-K centers
- Compare the overfit prediction 3D boxes to GT, with similar positions and sizes and confidence ~0.6-0.9
### Key takeaway for the day
- Use 2D max pool to perform non-maximum suppression for centers
- GradScaler scales the loss up in fp16 so that small gradients don't underflow to 0 
 
 ## 2026-12-22
Finished: 
- Save running checkpoints
- Add y flip augmentation
- Rotated BEV IoU, AP, precision, recall
- Evaluation on the validation set, select best checkpoint using the evaluated AP
### Key takeaway for the day
- Rotated IoU with polygon clipping: cut one box by each edge of the other, one edge at a time.
  - The sign of the cross product tells which side of the edge a point is on (left = inside). (Stay with clockwise:right or counter-clockwise:left)
  - For each clipping edge, walk around the remaining polygon and look at the previous and current point:
    - both inside: keep current
    - inside to outside: add the crossing point
    - outside to inside: add the crossing point, then current
    - both outside: add nothing
  - The points left after all four edges are the corners of the overlap
- Area for polygon -> shoelace algorithm
 