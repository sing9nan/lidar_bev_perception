## 2026-12-18
Finished: 
LiDAR point cloud bev feature rasterization

### Key takeaway for the day
- Use multiple of 8,16,32 to craft image size of the input of CNN.
We want features stay in their original grid, so we can downsample and upsample it back
- Use flat index to perform bincount, reuse it with bincount + weight to sum features belong to same grid,
and scatter_reduce_ for (min,max,mean,sum).

## 2026-12-19
Finished: 
Project 3D detection boxes to BEV map 

### Key takeaway for the day
- When decompose with sin and cos, signs come from where the rotated car's forward and left arrows point on the
 BEV map. Rotate car coordinates first and then convert to map coordinates.

