# DINOv3 HiCrop layer comparison

The default `third-last` mode builds a window descriptor bank at the third-to-last DINOv3 block. The `equal-mean` mode extracts descriptors at the third-to-last and last blocks in the same DINOv3 forward pass, searches a bank per layer, and averages the two stitched cosine-distance maps. Both modes use the existing DINOv2 whole-image foreground mask and the mean of the top 1% of map pixels as the image score.

On TAI, pass normal reference images from one product category, the query images, and a new output directory. The command below shows the argument format.

```sh
CUDA_VISIBLE_DEVICES=2 ./predict.sh --mode third-last \
  --reference /path/to/normal.jpg \
  --query /path/to/query1.jpg /path/to/query2.jpg \
  --output /path/to/new-predictions
```

Each query has a 448×448 floating-point anomaly map and a scalar image score in `predictions.json`. The reference bank is shared across the queries in one call. Four photographed one-shot examples were checked against the archived evaluation heatmaps in both modes. See [prediction parity](predict_parity.json).

[One-shot results](summary.csv) · [one-shot class means](class_means.csv) · [four-shot results](../hicrop_v3_layer_control_k4_20261119/summary.csv) · [pre-specified comparison](protocol.md). Seeds 0, 1 and 2 select reference photographs. Means weight each of the twelve VisA categories equally within each draw, then weight draws equally.
