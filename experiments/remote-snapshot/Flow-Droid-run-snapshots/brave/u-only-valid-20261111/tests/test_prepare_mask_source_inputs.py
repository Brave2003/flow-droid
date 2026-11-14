import numpy as np
import pytest
import torch

from scripts.prepare_mask_source_inputs import select_observation_ids, union_instance_masks


def test_observations_use_saved_mapping_ids_not_video_keyframes():
    assert select_observation_ids([0, 4, 9], [0, 2, 8], 12) == [0, 4, 9]
    assert select_observation_ids([0, 4, 9], [0, 2, 8], 12, 2) == [0, 4]


def test_observations_require_order_and_a_past_uncertainty():
    with pytest.raises(ValueError):
        select_observation_ids([4, 2], [0, 2], 10)
    with pytest.raises(ValueError):
        select_observation_ids([1, 3], [2], 10)


def test_mask_union_selection_and_nearest_resize():
    masks = torch.tensor([[[1, 0], [0, 0]], [[0, 0], [0, 1]]], dtype=torch.float32)
    result = union_instance_masks(masks, torch.tensor([0, 2]), [0], (4, 4))
    expected = np.zeros((4, 4), dtype=bool)
    expected[:2, :2] = True
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.bool_


def test_no_detections_are_empty():
    assert not union_instance_masks(None, None, [0], (3, 5)).any()
