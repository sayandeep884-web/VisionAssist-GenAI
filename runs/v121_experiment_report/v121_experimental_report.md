# VisionAssist-GenAI
## V12.1 Experimental Results Report

Generated: 2026-11-16 16:52

### Project Objective

Evaluate camera-based visual hazard proposal generation and ranking for an assistive navigation prototype.

### Evaluation Notes

- V9 development dataset contains 20 images.
- The proposal dataset contains 5,048 proposals.
- V11.4 and V12.0 use grouped five-fold cross-validation by image.
- V11.8 contains four independently collected diagnostic images.
- IoU-based proposal recall is not equivalent to navigation accuracy or user safety.

### V11.4 Hybrid Selection

| configuration   |   images |   matched_030 |   matched_050 |   recall_030 |   recall_050 |   average_best_iou |
|:----------------|---------:|--------------:|--------------:|-------------:|-------------:|-------------------:|
| baseline_only   |       20 |            12 |             6 |          0.6 |         0.3  |           0.385429 |
| rf_only         |       20 |            14 |             3 |          0.7 |         0.15 |           0.357915 |
| hybrid_4_1      |       20 |            14 |             6 |          0.7 |         0.3  |           0.404031 |
| hybrid_3_2      |       20 |            14 |             5 |          0.7 |         0.25 |           0.397335 |
| hybrid_2_3      |       20 |            14 |             5 |          0.7 |         0.25 |           0.397147 |
| hybrid_1_4      |       20 |            14 |             5 |          0.7 |         0.25 |           0.398497 |

### V11.5 Error Analysis

|   images |   improved |   worse |   unchanged |   recovered_030 |   lost_030 |   recovered_050 |   lost_050 |   baseline_average_iou |   hybrid_average_iou |   average_iou_difference |
|---------:|-----------:|--------:|------------:|----------------:|-----------:|----------------:|-----------:|-----------------------:|---------------------:|-------------------------:|
|       20 |          6 |       2 |          12 |               3 |          1 |               0 |          0 |               0.385429 |             0.404031 |                 0.018602 |

### V11.8 Independent Validation

| method        |   images |   recall_030 |   recall_050 |   avg_best_iou |
|:--------------|---------:|-------------:|-------------:|---------------:|
| baseline_only |        4 |         0.25 |            0 |       0.161945 |
| hybrid_4_1    |        4 |         0.25 |            0 |       0.14978  |

### V11.9 Ranking Diagnostic

| image        | category      |   oracle_id |   oracle_iou |   oracle_baseline_rank |   oracle_rf_rank |   baseline_best_iou |   hybrid_best_iou | hybrid_selected_ids   |
|:-------------|:--------------|------------:|-------------:|-----------------------:|-----------------:|--------------------:|------------------:|:----------------------|
| v118_001.jpg | ground_hazard |         221 |     0.656878 |                     29 |                4 |           0.095147  |         0.095147  | [0, 3, 4, 7, 8]       |
| v118_002.jpg | raised_object |           1 |     0.446343 |                      2 |               31 |           0.446343  |         0.446343  | [0, 1, 6, 3, 5]       |
| v118_003.jpg | flat_marking  |         108 |     0.222368 |                    143 |              130 |           0.0158008 |         0.0158008 | [0, 9, 1, 3, 133]     |
| v118_004.jpg | shadow        |         242 |     0.584009 |                    238 |              249 |           0.0904915 |         0.0418295 | [0, 6, 7, 9, 103]     |

### V12.0 Diversity Hybrid

| method              |   images |   recall_030 |   recall_050 |   avg_best_iou |
|:--------------------|---------:|-------------:|-------------:|---------------:|
| baseline_only       |       20 |         0.6  |          0.3 |       0.385429 |
| diversity_rf_hybrid |       20 |         0.55 |          0.3 |       0.380214 |
| hybrid_4_1          |       20 |         0.7  |          0.3 |       0.404031 |

### Key Findings

1. On the V9 development dataset, the original Hybrid 4:1 method achieved 70% Recall@IoU 0.30 and 30% Recall@IoU 0.50.

2. The baseline achieved 60% Recall@IoU 0.30 and 30% Recall@IoU 0.50.

3. The V12.0 diversity-aware RF hybrid achieved 55% Recall@IoU 0.30 and did not outperform the original hybrid.

4. The four-image V11.8 diagnostic evaluation showed weaker generalization performance. The original hybrid achieved 25% Recall@IoU 0.30.

5. V11.9 diagnostics identified both candidate-generation limitations and proposal-ranking failures.

### Limitations

- The development dataset is small.
- The four V11.8 images are insufficient for reliable generalization estimates.
- Some hazards are absent from the candidate pool or ranked too low.
- No real-world navigation safety has been established by these experiments.

### Recommended Next Steps

1. Freeze the Hybrid 4:1 method as the current development-stage reference.
2. Collect and annotate additional independent images.
3. Evaluate the frozen method on an untouched test dataset.
4. Report localization performance separately from end-to-end navigation results.
