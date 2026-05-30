import json
import cv2
import numpy as np


class RoiCounter:
    """
    Avaliador de segmentação guiado por ROIs
    definidas no ground truth do AGAR Dataset.
    """

    def __init__(self, json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._rois = []

        for label in data["labels"]:
            x = int(label["x"])
            y = int(label["y"])
            w = int(label["width"])

            self._rois.append((x, y, w, w))

        self.total = len(self._rois)

    def _build_roi_mask(self, shape):
        H, W = shape

        mask = np.zeros((H, W), dtype=np.uint8)

        for x, y, w, h in self._rois:
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(W, x + w)
            y1 = min(H, y + h)

            mask[y0:y1, x0:x1] = 255

        return mask

    def evaluate(self, segmented_img):
        """
        Avalia a segmentação.

        Retorna:
            TP,                 # quantidade de regiões segmentadas que possuem ao menos 1 pixel dentro de uma ROI real;
            FP,                 # quantidade de regiões segmentadas que não possuem nenhum pixel dentro de uma ROI real;
            FN,                 # quantidade de regiões reais que não foram segmentadas;
            predicted_rois,     # quantidade de regiões preditas
            ground_truth_rois,  # quantidade de regiões verdadeiras
            visualization       # imagem com a visualização dos resultados
        """

        if segmented_img.ndim == 3:
            segmented_img = cv2.cvtColor(
                segmented_img,
                cv2.COLOR_BGR2GRAY
            )

        segmented_img = np.where(
            segmented_img > 0,
            255,
            0
        ).astype(np.uint8)

        H, W = segmented_img.shape

        roi_mask = self._build_roi_mask((H, W))

        # -------------------------
        # Matriz de confusão por pixel
        # -------------------------
        pred = segmented_img > 0
        gt = roi_mask > 0

        tp = np.sum(pred & gt) > 0
        fp = np.sum(pred & ~gt) > 0
        fn = np.sum(~pred & gt) > 0

        # -------------------------
        # Quantidade de regiões preditas
        # -------------------------
        n_labels, _, _, _ = cv2.connectedComponentsWithStats(
            segmented_img,
            connectivity=8
        )

        predicted_rois = n_labels - 1
        ground_truth_rois = self.total

        # -------------------------
        # Visualização
        # -------------------------
        vis = cv2.cvtColor(
            segmented_img,
            cv2.COLOR_GRAY2BGR
        )

        for _, (x, y, w, h) in enumerate(self._rois):
            x0 = max(0, x)
            y0 = max(0, y)
            x1 = min(W, x + w)
            y1 = min(H, y + h)

            hit = np.any(
                segmented_img[y0:y1, x0:x1] == 255
            )

            color = (
                (0, 255, 0)
                if hit else
                (0, 0, 255)
            )

            cv2.rectangle(
                vis,
                (x0, y0),
                (x1, y1),
                color,
                2
            )

        return {
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "predicted_rois": int(predicted_rois),
            "ground_truth_rois": int(ground_truth_rois),
            "visualization": vis
        }