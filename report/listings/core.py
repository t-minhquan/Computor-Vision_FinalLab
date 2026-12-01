# Source: src/pipeline.py
def extract_features(face: np.ndarray, *, feature_type: str = "lbp") -> np.ndarray:
    if (
        face.shape != (128, 128)
        or not np.isfinite(face).all()
        or face.min() < 0
        or face.max() > 255
    ):
        raise ValueError("Expected a finite 128x128 grayscale face in [0, 255].")
    if feature_type == "hog":
        return extract_hog(face)
    if feature_type == "lbp_raw":
        return extract_lbp(face)
    if feature_type not in {"lbp", "lbp_gamma05"}:
        raise ValueError(f"Unknown feature type: {feature_type}")
    gamma = 0.5 if feature_type == "lbp_gamma05" else 0.2
    return extract_lbp(normalize_contrast(filter_dog(correct_gamma(face, gamma))))

# Source: src/emotion_recognition/svm_fer_classifier.py
def load_classifier(path: Path, *, feature_type: str = "lbp") -> SVC:
    if feature_type not in FEATURE_SPECS:
        raise ValueError(f"Unknown feature type: {feature_type}")
    # joblib can execute code: only load a trusted, locally trained artifact.
    artifact = joblib.load(path)
    if (
        not isinstance(artifact, dict)
        or artifact.get("feature_version") != FEATURE_SPECS[feature_type][1]
    ):
        raise ValueError("Model feature version does not match this pipeline.")
    classifier = artifact.get("classifier")
    validate_classifier(classifier, feature_type=feature_type)
    return classifier
