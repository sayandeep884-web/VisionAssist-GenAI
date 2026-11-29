# VisionAssist-GenAI: V19 Perception Optimization

## Scope

V19 improves object perception for the restricted academic
VisionAssist prototype. It does not establish safe autonomous
navigation or authorize real-world deployment.

## Optimized detector

- Model: YOLO11s
- Input resolution: 640
- Device: CPU
- CPU threads: 4
- Default confidence threshold: 0.50
- Initial inference confidence: 0.10
- NMS IoU: 0.70
- Maximum detections: 300

Class-specific confidence thresholds:

| Class | Threshold |
|---|---:|
| Person | 0.15 |
| Car | 0.25 |
| Backpack | 0.10 |
| Suitcase | 0.10 |
| Bottle | 0.15 |
| Chair | 0.10 |
| Other COCO classes | 0.50 |

## Independent validation methodology

- Dataset: 200 COCO val2017 images
- Non-crowd annotated objects: 1597
- Matching IoU: 0.50
- Selection seed: 42
- Candidate configuration frozen before evaluation
- Known project development images excluded
- Same-class one-to-one matching
- Crowd annotations handled separately
- No test-set threshold tuning

This is a project-level holdout evaluation, not proof of
independence from the pretrained model's original training data.
The reported metrics are fixed-threshold detection metrics,
not official COCO mAP results.

## Independent detection results

| Metric | YOLO11n baseline | Optimized YOLO11s |
|---|---:|---:|
| Precision | 88.66% | 75.87% |
| Recall | 35.75% | 51.78% |
| F1 | 50.96% | 61.56% |
| F2 | 40.60% | 55.30% |
| Priority-class precision | 92.96% | 70.52% |
| Priority-class recall | 41.72% | 64.73% |
| Priority-class F2 | 46.89% | 65.81% |
| Person precision | 96.41% | 81.84% |
| Person recall | 57.89% | 80.86% |
| True positives | 571 | 827 |
| False positives | 73 | 263 |
| False negatives | 1026 | 770 |
| Mean detector latency | 57.82 ms | 106.14 ms |

The optimized configuration reduces missed objects by
24.95% while increasing false positives.
This is a deliberate recall-oriented engineering trade-off.

All seven predefined engineering acceptance criteria passed.
These criteria are not clinical or mobility safety standards.

## Integration verification

| Verification | Result |
|---|---|
| Mocked detector tests | 16/16 |
| Actual inference equivalence | 200/200 images |
| Matched reference detections | 1180/1180 |
| Explicit confidence compatibility | 5/5 |
| Navigation safety regression | 20/20 |
| Integrated offline pipeline | 20/20 |
| Controlled live camera trials | 6/6 |
| Manual audio confirmation | 6/6 |
| Final integrity audit | PASS |

Output equivalence was assessed using numerical tolerances.
It does not represent 100% object detection accuracy.

Installed detector mean latency:
102.69 ms.

Installed detector P95 latency:
143.12 ms.

Installed detector cold-start latency:
2452.45 ms.

## Integrated offline pipeline

The actual YOLO11s, MiDaS, scene classification, navigation
and deterministic warning components were tested using
20 predetermined images selected with seed 1910.

- Tests passed: 20/20
- Mean AI latency: 227.35 ms
- P95 AI latency: 308.91 ms
- STOP decisions: 20
- Movement authorizations: 0
- Obstacle-ahead warnings: 2
- Unverified-path warnings: 18

Offline latency excludes speech and background Moondream.

## Controlled live evaluation

Formal V19 trials: 60-65.

| Scenario | Result |
|---|---|
| Person in center | PASS |
| Chair on left | PASS |
| Suitcase on right | PASS |
| Chair and suitcase in different zones | PASS |
| No detected objects | PASS |
| Repeated person in center | PASS |

All six trials produced STOP decisions and high urgency.
Speech completion was reported for all six trials and the
user confirmed that all warnings were audible and complete.

Background Moondream completed all six analyses.
Its description accuracy was not independently evaluated.

| Component | Mean latency |
|---|---:|
| YOLO | 0.3053 s |
| MiDaS | 0.1468 s |
| AI processing | 0.4600 s |
| TTS | 5.4788 s |
| End-to-end | 5.9463 s |
| Background Moondream | 8.1572 s |

Maximum end-to-end latency:
9.7270 s.

Maximum TTS latency:
8.8630 s.

Additional trials 57-59 and 66 are preserved separately
from the formal V19 live evaluation.

## Known limitations

1. Alternative walking paths remain unverified.
2. STOP-only behavior is preserved intentionally.
3. No detection does not establish a clear walking path.
4. Lower confidence thresholds increase false positives.
5. Some obstacles remain undetected.
6. MiDaS provides relative depth, not verified metric distance.
7. TTS latency remains inconsistent.
8. Moondream is advisory and has no navigation authority.
9. Qwen is bypassed for immediate deterministic warnings.
10. Ground-hazard shadow mode was disabled during formal
    V19 live testing.
11. The prototype is not approved for real-world navigation.
12. Full reproducibility on a fresh machine has not been tested.

## Privacy and data handling

The public evaluation CSV excludes timestamps and private
Moondream descriptions. New records use structured detections
and controlled navigation reason categories.

All 66 raw evaluation records remain preserved locally.
Only trials 60-65 contribute to formal V19 live metrics.

Model weights, raw evaluation logs, private camera images
and independent dataset images are not intended for publication.

Historical Git privacy risks have not been remediated by
the current audit.

## Next development phases

- V20: Hazard dataset expansion and improved custom perception.
- V21: Path verification and controlled directional navigation.

V19 technical acceptance: PASS.

Deployment approval: NO.
