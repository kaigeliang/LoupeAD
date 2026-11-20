# Midterm checkpoint recording script

Target: 4:30–4:50, with brief pauses. Six slides, English narration. Source details are in PPT speaker notes, not spoken.

## Slide 1

Our project studies few-shot industrial anomaly detection. We want to find defects using only a small reference bank of normal products. We have implemented a baseline and a whole-image plus local-detail method called HiFusion. Today we show our implementation, preliminary results, and an important limitation: normal movement can trigger false alarms.

## Slide 2

Our implemented AnomalyDINO baseline uses a frozen DINOv2 encoder. Each query patch is matched against normal reference patches, and larger distances indicate unusual regions. The pipeline produces an image score and a defect heatmap. Our existing VisA evaluation covers twelve categories and 2,162 test images. The results shown here use four references and three reference seeds. HiFusion additionally uses fifty normal fitting images and fifty calibration images per category, so this is a research setting rather than a strict four-image total budget.

## Slide 3

Our current approach is HiFusion. A whole-image branch preserves the broad context, while four enlarged local crops retain more detail. Both branches use the same frozen feature encoder and normal-reference matching. We stitch the crop maps back into image coordinates, scale the branches using normal data, and fuse their anomaly maps. The backbone is not trained. The question is whether local detail improves detection without introducing extra false alarms. This diagram is conceptual; its heatmaps are illustrations rather than model predictions.

## Slide 4

These are completed clean-image results on all twelve VisA categories. HiFusion reaches about 95.05 percent image AUROC. The most informative ablation is whole-image matching with the same scoring rule. Adding local crops raises AUROC by 2.50 percentage points, recall by 7.64 points, and pixel average precision by 6.10 points, with similar clean false-positive rates. The historical AnomalyDINO and SubspaceAD rows provide context, but their resources and protocols differ. These results support a clean-image benefit, not a claim of general robustness.

## Slide 5

Here we show actual saved model outputs for a normal chewing-gum image. The upper row is clean; the lower row applies a small translation. There is no defect in either image. Stronger responses appear near the product boundary after the shift, and HiFusion changes from a correct normal prediction to a false alarm under the same threshold. This makes the limitation visible. It is one illustrative case, so it does not establish the general cause, but it motivates systematic robustness evaluation.

## Slide 6

In the completed three-category pilot, holding clean-calibrated thresholds fixed gives a shift false-positive rate of 11.81 percent for the controlled baseline and 30.11 percent for HiFusion. Our experimental ContextRoute structure uses a larger view to select a normal reference for each detail crop. It reduces this rate to 19.67 percent, but also loses clean recall, so it is not yet a solution. Next we will complete the twelve-category, one-shot and four-shot comparison, then align the evaluation with the official course protocol. Our priority is to preserve defect detection while controlling false alarms.

## Submission checklist (not spoken)

One MP4 per group, maximum five minutes. Record clear slides and narration. Submit by November17 noon, following the earlier instructor-announcement deadline; assignment UI shows13:00. Do not read source notes aloud. No submission has been made by this edit.
