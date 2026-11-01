"""Optional offline, fixed-reference deformation priors; no evidence is inferred here."""
import hashlib
import json
import math

import numpy as np
import torch
import torch.nn.functional as F


class DeformationPrior:
    @classmethod
    def load(cls, path, metadata, before_sha256, dynamic_row_ids, training_frame_ids,
             *, scale_weight=0., edge_weight=0., scale_scope='supported'):
        weights = (float(scale_weight), float(edge_weight))
        if any(not math.isfinite(v) or v < 0 for v in weights):
            raise ValueError('prior weights must be finite and nonnegative')
        if scale_scope not in ('all', 'supported'):
            raise ValueError('unknown scale scope')
        with open(metadata) as f:
            meta = json.load(f)
        digest = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(1048576), b''):
                digest.update(chunk)
        digest = digest.hexdigest()
        if (meta.get('schema') != 'flow4d-deformation-reference-cache-v2'
                or meta.get('before_sha256') != before_sha256
                or meta.get('reference_cache_sha256') != digest
                or meta.get('training_frame_ids') != list(training_frame_ids)):
            raise ValueError('reference provenance or training frames mismatch')
        with np.load(path, allow_pickle=False) as data:
            required = ('dynamic_row_ids', 'scale_ref', 'scale_supported', 'edges',
                        'edge_reference', 'edge_weights', 'edge_available_frame')
            if any(k not in data for k in required):
                raise ValueError('incomplete reference cache')
            values = {k: np.array(data[k], copy=True) for k in required}
        rows = values['dynamic_row_ids']
        expected = dynamic_row_ids.detach().cpu().numpy()
        n = len(rows)
        edge = values['edges']
        m = len(edge)
        if (rows.dtype != np.int64 or rows.shape != expected.shape or not np.array_equal(rows, expected)
                or len(np.unique(rows)) != n or values['scale_ref'].shape != (n,)
                or values['scale_supported'].shape != (n,) or values['scale_supported'].dtype != np.bool_
                or edge.shape != (m, 2) or not np.issubdtype(edge.dtype, np.integer)
                or any(values[k].shape != (m,) for k in ('edge_reference','edge_weights','edge_available_frame'))
                or not np.issubdtype(values['edge_available_frame'].dtype, np.integer)
                or not np.isfinite(values['scale_ref']).all() or (values['scale_ref'] <= 0).any()
                or not np.isfinite(values['edge_reference']).all() or (values['edge_reference'] <= 0).any()
                or not np.isfinite(values['edge_weights']).all() or (values['edge_weights'] <= 0).any()
                or (edge < 0).any() or (edge >= n).any() or (edge[:, 0] == edge[:, 1]).any()
                or any(int(v) not in training_frame_ids for v in values['edge_available_frame'])):
            raise ValueError('invalid reference arrays or dynamic row identity')
        obj = cls()
        obj.scale_weight, obj.edge_weight = weights
        obj.scale_scope, obj.cache_sha256 = scale_scope, digest
        obj.values = {k: torch.from_numpy(v).to(dynamic_row_ids.device) for k,v in values.items()}
        obj.calls = 0
        obj.scale_sum = obj.edge_sum = obj.scale_nonzero = obj.edge_nonzero = None
        return obj

    def loss(self, gs, frame, offset):
        dynamic = gs.dygs
        xyz = gs.get_xyz[dynamic] + offset
        zero = xyz.sum() * 0. + gs._scaling[dynamic].sum() * 0.
        result = zero
        values = self.values
        device = xyz.device
        birth = gs.unique_kfIDs.to(device)[dynamic]
        scale_loss = zero
        edge_loss = zero
        if self.scale_weight:
            mask = birth <= frame
            if self.scale_scope == 'supported':
                mask = mask & values['scale_supported']
            limit = values['scale_ref'][mask].to(dtype=xyz.dtype)
            growth = gs._scaling[dynamic][mask].max(dim=1).values - torch.log(1.5 * limit)
            scale_loss = torch.relu(growth).square().sum() / mask.sum().clamp_min(1)
            result = result + self.scale_weight * scale_loss
        if self.edge_weight:
            edges = values['edges'].long()
            active = ((values['edge_available_frame'] <= frame)
                      & (birth[edges[:, 0]] <= frame) & (birth[edges[:, 1]] <= frame))
            pair = edges[active]
            reference = values['edge_reference'][active].to(dtype=xyz.dtype)
            weight = values['edge_weights'][active].to(dtype=xyz.dtype)
            relative = (xyz[pair[:, 0]] - xyz[pair[:, 1]]).norm(dim=-1) / reference - 1.
            edge_loss = (weight * F.smooth_l1_loss(relative, torch.zeros_like(relative), reduction='none')).sum() / weight.sum().clamp_min(1e-12)
            result = result + self.edge_weight * edge_loss
        self.calls += 1
        sl, el = scale_loss.detach(), edge_loss.detach()
        if self.scale_sum is None:
            self.scale_sum, self.edge_sum = sl, el
            self.scale_nonzero, self.edge_nonzero = (sl > 0).to(torch.int64), (el > 0).to(torch.int64)
        else:
            self.scale_sum = self.scale_sum + sl
            self.edge_sum = self.edge_sum + el
            self.scale_nonzero = self.scale_nonzero + (sl > 0)
            self.edge_nonzero = self.edge_nonzero + (el > 0)
        return result

    def summary(self):
        if not self.calls:
            return {'calls': 0, 'scale_sum': 0., 'edge_sum': 0., 'scale_nonzero_calls': 0, 'edge_nonzero_calls': 0}
        return {'calls': self.calls, 'scale_sum': float(self.scale_sum), 'edge_sum': float(self.edge_sum),
                'scale_nonzero_calls': int(self.scale_nonzero), 'edge_nonzero_calls': int(self.edge_nonzero)}
