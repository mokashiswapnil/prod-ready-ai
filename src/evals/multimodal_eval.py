"""
Topic 24: Multimodal RAG Evaluation (Bounding-Box IoU & Tabular Coordinate Alignment).

JS/TS Analogy:
    Multimodal geometry evaluation behaves like DOM/Canvas collision detection:
    ```typescript
    function computeIoU(boxA: BoundingBox, boxB: BoundingBox): number {
        const intersection = getIntersectionArea(boxA, boxB);
        const union = getArea(boxA) + getArea(boxB) - intersection;
        return intersection / union;
    }
    ```
"""

from typing import List, Dict, Any, Tuple
from pydantic import BaseModel, Field

# [WHY WE CHOSE THIS]:
# Multimodal RAG retrieves visual figures, architectural diagrams, and financial tables.
# Standard text metrics cannot verify if the model extracted the correct visual region or tabular cell.
# Bounding-Box IoU and Tabular Coordinate Alignment provide geometric rigor for multimodal eval pipelines.


class BoundingBox(BaseModel):
    """2D spatial bounding box coordinates for multimodal document visual localization."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def area(self) -> float:
        """
        Computes the 2D surface area of the bounding box for geometric IoU calculations.

        Returns:
            float: Computed numerical metric, similarity score, or count.
        """
        width = max(0.0, self.x_max - self.x_min)
        height = max(0.0, self.y_max - self.y_min)
        return width * height


class TabularCellCoordinate(BaseModel):
    """Structured matrix coordinate representing extracted table cells for alignment evaluation."""
    row_idx: int
    col_idx: int
    cell_value: str


class MultimodalEvaluator:
    """Evaluates spatial visual localization and structured tabular extraction."""

    @staticmethod
    def compute_iou(box_predicted: BoundingBox, box_ground_truth: BoundingBox) -> float:
        """
        Calculates Intersection-over-Union (IoU) between predicted and ground-truth bounding boxes.

        Score >= 0.5 indicates accurate visual region localization.

        Args:
            box_predicted (BoundingBox): Parameter for box predicted.
            box_ground_truth (BoundingBox): Parameter for box ground truth.

        Returns:
            float: Computed numerical metric, similarity score, or count.
        """
        # Determine intersection rectangle
        inter_x_min = max(box_predicted.x_min, box_ground_truth.x_min)
        inter_y_min = max(box_predicted.y_min, box_ground_truth.y_min)
        inter_x_max = min(box_predicted.x_max, box_ground_truth.x_max)
        inter_y_max = min(box_predicted.y_max, box_ground_truth.y_max)

        inter_width = max(0.0, inter_x_max - inter_x_min)
        inter_height = max(0.0, inter_y_max - inter_y_min)
        inter_area = inter_width * inter_height

        total_union_area = box_predicted.area + box_ground_truth.area - inter_area
        if total_union_area <= 0:
            return 0.0

        return inter_area / total_union_area

    @staticmethod
    def evaluate_tabular_alignment(
        predicted_cells: List[TabularCellCoordinate],
        ground_truth_cells: List[TabularCellCoordinate]
    ) -> float:
        """
        Evaluates exact tabular matrix cell extraction accuracy.

        Args:
            predicted_cells (List[TabularCellCoordinate]): Parameter for predicted cells.
            ground_truth_cells (List[TabularCellCoordinate]): Parameter for ground truth cells.

        Returns:
            float: Computed numerical metric, similarity score, or count.
        """
        if not ground_truth_cells:
            return 1.0

        gt_map = {(c.row_idx, c.col_idx): c.cell_value.strip().lower() for c in ground_truth_cells}
        pred_map = {(c.row_idx, c.col_idx): c.cell_value.strip().lower() for c in predicted_cells}

        correct_matches = 0
        for coord, expected_val in gt_map.items():
            if coord in pred_map and pred_map[coord] == expected_val:
                correct_matches += 1

        return correct_matches / len(gt_map)


multimodal_evaluator = MultimodalEvaluator()
