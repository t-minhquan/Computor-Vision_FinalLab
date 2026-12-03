# Source: src/pipeline.py
def extract_features(face: np.ndarray, *, feature_type: str = "lbp") -> np.ndarray:
    stages = preprocessing_stages(face, feature_type=feature_type)
    if feature_type == "hog":
        return extract_hog(stages["gray"])
    return extract_lbp(stages.get("contrast", stages["gray"]))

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
