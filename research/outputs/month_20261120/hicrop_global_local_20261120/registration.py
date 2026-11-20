"""Compare free and geometrically registered neighborhoods in a frozen patch descriptor."""
import cv2
import numpy as np
import torch


def keypoints(gray, sift):
    points, descriptors = sift.detectAndCompute(gray, None)
    xy = np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2)
    return xy, descriptors


def reference_index(descriptors):
    if descriptors is None or len(descriptors) < 12:
        return None
    cv2.setRNGSeed(20261120)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    matcher.add([descriptors])
    matcher.train()
    return matcher


def transform(query, reference):
    points, desc = query
    normal, index = reference
    if desc is None or len(desc) < 12 or index is None:
        return None
    pairs = [a for a, b in index.knnMatch(desc, k=2) if a.distance < .75*b.distance]
    if len(pairs) < 12:
        return None
    x = np.asarray([points[p.queryIdx] for p in pairs])
    y = np.asarray([normal[p.trainIdx] for p in pairs])
    cv2.setRNGSeed(20261120)
    matrix, keep = cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=3.)
    if matrix is None:
        return None
    keep = keep.ravel().astype(bool)
    if keep.sum() < 12 or keep.mean() < .35 or not .7 <= np.linalg.norm(matrix[0,:2]) <= 1.4:
        return None
    coverage = min(cv2.contourArea(cv2.convexHull(p[keep])) for p in (x,y)) / 448**2
    return matrix if coverage >= .12 else None


def factors(query_tokens, reference_tokens, matrix):
    device = query_tokens.device
    grid = 32
    yy, xx = torch.meshgrid(torch.arange(grid, device=device), torch.arange(grid, device=device), indexing="ij")
    centers = torch.stack(((xx.ravel()+.5)*14., (yy.ravel()+.5)*14., torch.ones(grid**2,device=device)),1)
    coords = centers @ torch.as_tensor(matrix.T,dtype=query_tokens.dtype,device=device)
    xy = torch.floor(coords / 14.).to(torch.int64)
    valid = ((xy >= 0) & (xy < grid)).all(1)
    offsets = torch.arange(-2,3,device=device)
    dy, dx = torch.meshgrid(offsets,offsets,indexing="ij")
    offset = torch.stack((dx.ravel(),dy.ravel()),dim=1)
    similarity = (query_tokens @ reference_tokens.T).clamp(-1.,1.)
    any_dist = 1.-similarity.amax(1)
    fields = []
    for shift in (0,grid//2):
        center = (xy+shift).remainder(grid)
        nb = (center[:,None]+offset[None]).clamp(0,grid-1)
        positions = nb[:,:,1]*grid+nb[:,:,0]
        near_dist = 1.-similarity.gather(1,positions).amax(1)
        weight = ((near_dist+.05)/(any_dist+.05)).sqrt().clamp(1.,2.)
        fields.append(torch.where(valid,weight,1.).view(grid,grid))
    return torch.stack(fields).cpu().numpy()
