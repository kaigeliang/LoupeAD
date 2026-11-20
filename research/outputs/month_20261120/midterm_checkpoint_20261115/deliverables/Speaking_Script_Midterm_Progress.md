# Midterm checkpoint recording script

## Slide 1

Industrial defects are rare, while normal samples are easy to collect. Our project explores few-shot anomaly detection on VisA—finding and locating defects using just a few normal references. Today, we’ll cover our AnomalyDINO baseline, its localization bottlenecks, our local-crop fusion method, and our preliminary results and next steps.

## Slide 2

Our baseline is AnomalyDINO, which matches frozen DINOv2 patch features against normal references. Looking closely at localization, we found two issues. Qualitatively, in this chewing-gum example, the heatmap bleeds well beyond the actual defect. Quantitatively, across six clean categories, the baseline only hits 46.51 percent of small defect regions—those under 196 pixels on a 448 grid—compared to 55.07 percent with our HiFusion method. This motivated us to test local views.

## Slide 3

We hypothesize that resizing the whole image washes out small defects. So HiFusion pairs the whole-image view with four zoomed-in crops. Both run through the same frozen DINOv2 encoder and patch matching. We then stitch the local maps back into image coordinates and fuse them with the global map. Note that the heatmaps shown here are conceptual illustrations of the pipeline.

## Slide 4

Across all twelve VisA categories in the four-shot setting, comparing HiFusion against our controlled "Whole, same readout" baseline shows clear clean-image gains. Adding local crops lifts image AUROC by 2.50 points to 95.05 percent. At a similar 5.4 percent false-positive rate, recall jumps by 7.64 points and pixel AP by 6.10 points. The top two rows give context from prior work, though their protocols and backbones differ.

## Slide 5

Here are two actual Cashew examples under seed 17 on a matched color scale. In Cashew 001 on top, the whole-image baseline misses a subtle bottom defect, while HiFusion sharpens the response enough to cross its calibrated threshold. In Cashew 003 below, both methods show a faint warm spot, yet neither clears the threshold—showing that low-contrast defects remain tough.

## Slide 6

Finally, we tested whether high-resolution detail drives these gains. Our LoFusion ablation downsamples the image first before taking the same four crops, yet it still reaches 94.75 percent AUROC and 47.07 percent pixel AP. This means local crop framing itself—not just extra resolution—explains most of the improvement. Currently, some defects are still missed, and our exploratory setup uses 50 fitting plus 50 calibration normals. Next, we’ll complete matched 1-shot and 4-shot runs, align recall at fixed FPR, and further validate small-defect localization. Thank you.
