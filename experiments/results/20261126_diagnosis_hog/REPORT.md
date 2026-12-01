# FER — Input and preprocessing diagnosis

- **Motivation/Background**: Investigate repeated sadness predictions.
- **Purpose**: Separate ROI errors from preprocessing/model behavior.
- **Overview Pipeline**: Decode → whole-image or Haar ROI → exact shared features → model.
- **Detailed Plan**: Compare exact faces, stages, feature statistics and the E4 mask probe.
- **References**: [Diagnostics](summary.json), source model hash recorded there.
- **Created**: 2026-11-26T00:51:06+07:00
- **Last Updated**: 2026-11-26T00:51:06+07:00

> **5W1H**: What: predictions, not accuracy; Why: diagnose repeated labels; When: 2026-11-26T00:51:06+07:00; Where: local CPU and this folder; Who: FER project; How: same loaded model, exact shared feature extraction, both ROI modes; optional Haar failure is reported, not bypassed.

| Image | Mode | Condition | Prediction/error |
|---|---|---|---|
| anger.jpg | cropped_faces | original | sadness |
| anger.jpg | cropped_faces | shadow_25 | anger |
| anger.jpg | face_detection | — | Expected exactly one face; found 0. |
| disgust.jpg | cropped_faces | original | fear |
| disgust.jpg | cropped_faces | shadow_25 | sadness |
| disgust.jpg | face_detection | — | Expected exactly one face; found 0. |
| fear.jpg | cropped_faces | original | neutral |
| fear.jpg | cropped_faces | shadow_25 | neutral |
| fear.jpg | face_detection | — | Expected exactly one face; found 0. |
| happiness.jpg | cropped_faces | original | happiness |
| happiness.jpg | cropped_faces | shadow_25 | happiness |
| happiness.jpg | face_detection | — | Expected exactly one face; found 0. |
| neutral.jpg | cropped_faces | original | neutral |
| neutral.jpg | cropped_faces | shadow_25 | anger |
| neutral.jpg | face_detection | original | neutral |
| sadness.jpg | cropped_faces | original | fear |
| sadness.jpg | cropped_faces | shadow_25 | fear |
| sadness.jpg | face_detection | — | Expected exactly one face; found 0. |
| surprise.jpg | cropped_faces | original | surprise |
| surprise.jpg | cropped_faces | shadow_25 | surprise |
| surprise.jpg | face_detection | — | Expected exactly one face; found 0. |

The shadow probe blacks out the left 25% of a cropped face; it reproduces an E4 condition, not a real soft shadow. For raw LBP/HOG the Gamma/DoG/contrast panels are diagnostic comparisons only; the final Descriptor input panel is the actual input.

Decision scores are uncalibrated SVM scores, not probabilities or confidence. No accuracy is reported without verified ground-truth labels. A repeated label alone does not identify the cause. These are local file bytes; frontend JPEG re-encoding may change inputs slightly. To compare FE/BE, inspect the actual API Response as well.
