# Copyright (c) ModelScope Contributors. All rights reserved.
"""Under ray the driver's rows are ObjectRefs, so a driver-side row.get is an AttributeError: response
projection runs on the scoring ranks (output_frame='response') and the re-encode on the carrier actor."""
import pytest

ray = pytest.importorskip('ray')


@pytest.fixture(scope='module')
def ray_cluster():
    ray.init(address='local', num_cpus=2, include_dashboard=False, ignore_reinit_error=True,
             logging_level='ERROR')
    yield
    ray.shutdown()


def test_response_framed_scores_leave_reference_features_closed(ray_cluster):
    from swift.dev.utils.scoring import response_token_scores

    refs = [ray.put({'labels': [-100, 11, 12]}), ray.put({'labels': [-100, 13]})]
    frame = {'logps': [[1.0, 2.0], [3.0]], 'field_frames': {'logps': 'response'}}
    assert response_token_scores(frame, refs) == [[1.0, 2.0], [3.0]]
    with pytest.raises(RuntimeError, match='rows for'):
        response_token_scores({'logps': [[1.0]], 'field_frames': {'logps': 'response'}}, refs)
