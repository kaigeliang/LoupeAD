# AIAA3201 Project 2 report template

English CVPR two-column report scaffold for Spring 2027. Main file: main.tex.
Compiler: pdfLaTeX; bibliography: BibTeX. CAMERA-READY mode is enabled.
This is a course report, not a CVPR conference submission.

## Editing
- Replace title, author details, arXiv ID, and projectrepo in main.tex.
- Add real prose in sections/; the blue TODO text is drafting guidance.
- Tables deliberately contain dashes. No results or improvements are claimed.
- Part 3 remains undecided. Select the method after the evidence review.
- Replace figure placeholders with original diagrams and measured outputs.
- Introduction and Related Work now contain a cited first draft. The bibliography
  uses full author lists and primary-source metadata; exact reading versions and
  claim boundaries are recorded locally in research/outputs/writing_20261020.
  This source pass does not complete the full literature or code audit.

## Final length and deliverables
Target 6--8 body pages excluding references. This compact starter is shorter;
do not pad the draft with empty pages. Suggested budget: abstract/introduction
1; related work 0.75--1; method 1.5--2; experiments 2.5--3; conclusion 0.25--0.5.

Check: all ten Section 4 papers; GitHub URL at abstract end; arXiv ID on first
page; all three parts; VisA six named categories (all 12 optional); 1/2/4/8-shot,
at least three seeds; image AUROC/AP/FPR; pixel AUROC/AP/AUPRO with integration
limit; normal-only threshold selection; fair splits/resolution/preprocessing;
runtime/GPU memory/bank size; qualitative panels; at least 20 categorized FP/FN;
controlled ablations and negative results; runnable or recorded demo.

Creating this template does not publish the report, make a repository public,
submit to Canvas, or upload to arXiv. Those steps are future work.

## Style provenance
Official author kit: https://github.com/cvpr-org/author-kit
Pinned commit: 291758547e923160eb4d37079b7b9f0dfce82355
cvpr.sty and ieeenat_fullname.bst are copied unchanged.
Course requirements: supplied Spring2027 Project 2 PDF, pp. 2--6.
