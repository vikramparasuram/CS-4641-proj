# dataset_loader.py
from typing import List, Tuple
from ir_bag_features import encode_ir_bag_features

class DatasetLoader:
    """
    Expects a file with samples like:
        <IR_TEXT> ; <LABEL_INT> ;; <IR_TEXT> ; <LABEL_INT> ;; ...
    - Samples split by ';;'
    - IR text and label split by the FIRST ';' in each sample.
    """
    def __init__(self, path: str, num_actions: int = 4):
        self.num_actions = int(num_actions)
        self.samples: List[Tuple[str, int]] = []

        with open(path, "r", encoding="utf-8") as f:
            blob = f.read()

        # split into samples, ignore empties
        raw_samples = [s for s in blob.split(";;") if s.strip() != ""]

        for s in raw_samples:
            # split only on the first ';' so IR can contain ';' in comments/metadata
            try:
                ir_text, label_str = s.rsplit(";", 1)
            except ValueError:
                # Skip malformed sample if it doesn’t have a label at the end
                continue

            ir_text = ir_text.strip()
            label_str = label_str.strip()

            # label can have trailing whitespace/newlines
            try:
                label = int(label_str)
            except ValueError:
                # if there's extra semicolons after label, strip them
                label = int(label_str.split(";")[0].strip())
            self.samples.append((ir_text, label))

        # Precompute header once using the first valid IR (helps downstream)
        self.feature_header = None
        for ir, _ in self.samples:
            _, hdr, _ = encode_ir_bag_features(ir)
            self.feature_header = hdr
            break

    def _one_hot(self, cls: int) -> List[int]:
        ohe = [0] * self.num_actions
        if 0 <= cls < self.num_actions:
            ohe[cls] = 1
        return ohe

    def get_data(self) -> List[Tuple[List[float], List[int]]]:
        """
        Returns a list of (feature_vector, one_hot_label)
        - feature_vector: List[float] from bag-of-ops encoder
        - one_hot_label: length = num_actions
        """
        out: List[Tuple[List[float], List[int]]] = []
        for ir_text, label in self.samples:
            vec, _hdr, _feats = encode_ir_bag_features(ir_text)
            out.append((vec, self._one_hot(label)))
        return out

    def get_feature_header(self) -> List[str]:
        """Names for the columns of the feature vector returned by get_data()."""
        return self.feature_header or []

if __name__ == "__main__":
    dl = DatasetLoader("opt-driver/tmp.csv", num_actions=4)
    data = dl.get_data()
    print(f"#samples: {len(data)}  | feature_dim: {len(data[0][0]) if data else 0}")
    if dl.get_feature_header():
        print("first 10 feature names:", dl.get_feature_header()[:10])

    # print non-zero features for the first few samples
    hdr = dl.get_feature_header()
    for idx in range(min(3, len(data))):
        x, y = data[idx]
        nnz = [(name, val) for name, val in zip(hdr, x) if val != 0]
        print(f"\nSample {idx} label {y}: non-zero features ({len(nnz)}):")
        for name, val in nnz[:25]:  # first 25 non-zeros
            print(f"  {name}: {val}")

    # show first sample briefly
    if data:
        x0, y0 = data[0]
        print("x0[:10]:", x0[:10], " y0:", y0)
        print("\nFull first feature vector (x0):")
        print(x0)

