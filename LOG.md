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

