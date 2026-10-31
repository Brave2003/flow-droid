"""CPU mechanical contracts. Only CUDA mechanical APIs are mocked.

The exact source _run AST uses real ready/snapshot functions, CPU tensors,
weak references and a real Pipe. A concrete CPU consumer replaces Gaussian
render/optimization work; this is not a native mapping/accuracy test.

Install as tests/test_mapper_memory_boundaries.py. SRC_ROOT can explicitly
select a source root when running this file outside the formal tests directory.
"""
import ast
from contextlib import nullcontext
import copy
from multiprocessing import Pipe
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('SRC_ROOT', str(ROOT))).resolve()
sys.path.insert(0, str(ROOT))


def mapper_methods():
    """Compile only the two actual mapper methods, without importing models."""
    source = ROOT / 'src/flow_droid/mapping/flow4d_mapper.py'
    tree = ast.parse(source.read_text(), filename=str(source))
    original = next(node for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == 'Flow4DMapper')
    wanted = {'_run', '_release_unused_cuda_cache'}
    methods = [node for node in original.body
               if isinstance(node, ast.FunctionDef) and node.name in wanted]
    assert {node.name for node in methods} == wanted, 'actual mapper memory-boundary implementation is missing'
    selected = ast.ClassDef(name='CpuMethodSlice', bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = {'torch': torch, '__name__': 'src.flow_droid.mapping._cpu_memory_contract',
                 '__package__': 'src.flow_droid.mapping'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[])),
                 str(source), 'exec'), namespace)
    return namespace['CpuMethodSlice']


def make_mapper(device, options):
    mapper = mapper_methods()()
    mapper.device = torch.device(device)
    # Production has backend.options, not backend.memory_efficient.
    mapper.backend = SimpleNamespace(options=options)
    return mapper


def boundary(mapper):
    mapper._release_unused_cuda_cache()


class CpuBatchBackend:
    """Concrete files/options sink, used only for the pipe/snapshot lifetime."""
    def __init__(self, output):
        self.output, self.options = Path(output), {'memory_efficient': True}
        self.events = []

    def save(self, name='flow4d_map.pt'):
        self.events.append(('save', name))
        (self.output/name).write_text('CPU lifecycle fixture; no Gaussian model\n')

    def evaluate(self, name, **kwargs):
        self.events.append(('evaluate', name))


class CpuReader:
    poses = torch.eye(4).repeat(6,1,1)

    def __len__(self):return 6


class ObservedPipe:
    def __init__(self, connection, references, events):
        self.connection, self.references, self.events = connection, references, events
        self.retained_at_next_recv = []

    def recv(self):
        if self.references:
            self.retained_at_next_recv.append(self.references[-1]() is not None)
        self.events.append(('recv',))
        return self.connection.recv()

    def send(self, value):
        self.events.append(('send', value))
        self.connection.send(value)


class MemoryEfficientContracts(unittest.TestCase):
    def test_cpu_boundary_never_calls_cuda(self):
        mapper = make_mapper('cpu', {'memory_efficient': True})
        with patch('torch.cuda.device') as context, patch('torch.cuda.synchronize') as sync, \
             patch('torch.cuda.empty_cache') as release, patch('torch.cuda.ipc_collect') as ipc:
            boundary(mapper)
        for operation in (context, sync, release, ipc):operation.assert_not_called()

    def test_policy_missing_or_false_never_releases_even_for_cuda_device(self):
        for options in ({}, {'memory_efficient': False}):
            with self.subTest(options=options):
                mapper = make_mapper('cuda:0', options)
                with patch('torch.cuda.device') as context, patch('torch.cuda.synchronize') as sync, \
                     patch('torch.cuda.empty_cache') as release:
                    boundary(mapper)
                for operation in (context, sync, release):operation.assert_not_called()

    def test_enabled_cuda_boundary_only_syncs_then_returns_unused_cache(self):
        mapper = make_mapper('cuda:0', {'memory_efficient': True})
        calls = []
        def context(device):calls.append(('device', str(device)));return nullcontext()
        with patch('torch.cuda.device', side_effect=context), \
             patch('torch.cuda.synchronize', side_effect=lambda device:calls.append(('synchronize',str(device)))), \
             patch('torch.cuda.empty_cache', side_effect=lambda:calls.append(('empty_cache',))), \
             patch('torch.cuda.ipc_collect') as ipc:
            boundary(mapper)
        self.assertEqual(calls, [('device','cuda:0'),('synchronize','cuda:0'),('empty_cache',)])
        ipc.assert_not_called()

    def test_boundary_preserves_real_cpu_parameters_adam_gradients_and_rng(self):
        outcomes = []
        for enabled in (False, True):
            torch.manual_seed(43)
            parameter = torch.nn.Parameter(torch.randn(7,dtype=torch.float64))
            optimizer = torch.optim.Adam([parameter],lr=.01)
            mapper = make_mapper('cuda:0', {'memory_efficient': enabled})
            mapper.backend.parameter, mapper.backend.optimizer = parameter, optimizer
            with patch('torch.cuda.device', return_value=nullcontext()), \
                 patch('torch.cuda.synchronize') as sync, patch('torch.cuda.empty_cache') as release:
                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    (parameter.square().sum()+torch.rand(())*parameter.sum()).backward()
                    optimizer.step()
                    value, gradient, rng = parameter.detach().clone(),parameter.grad.clone(),torch.get_rng_state().clone()
                    moments = copy.deepcopy(optimizer.state_dict())
                    boundary(mapper)
                    self.assertIs(mapper.backend.parameter,parameter)
                    self.assertIs(mapper.backend.optimizer,optimizer)
                    torch.testing.assert_close(parameter,value,atol=0,rtol=0)
                    torch.testing.assert_close(parameter.grad,gradient,atol=0,rtol=0)
                    self.assertTrue(torch.equal(torch.get_rng_state(),rng))
                    for key in ('step','exp_avg','exp_avg_sq'):
                        torch.testing.assert_close(optimizer.state_dict()['state'][0][key],moments['state'][0][key],atol=0,rtol=0)
                self.assertEqual(release.call_count,3 if enabled else 0)
                self.assertEqual(sync.call_count,3 if enabled else 0)
            outcomes.append((parameter.detach().clone(),copy.deepcopy(optimizer.state_dict()),torch.get_rng_state().clone()))
        torch.testing.assert_close(outcomes[0][0],outcomes[1][0],atol=0,rtol=0)
        self.assertTrue(torch.equal(outcomes[0][2],outcomes[1][2]))
        for key in ('step','exp_avg','exp_avg_sq'):
            torch.testing.assert_close(outcomes[0][1]['state'][0][key],outcomes[1][1]['state'][0][key],atol=0,rtol=0)

    def test_finished_snapshot_is_dead_before_next_real_pipe_recv(self):
        mapper = make_mapper('cpu', {'memory_efficient': True})
        mapper.video = SimpleNamespace(counter=SimpleNamespace(value=6), device='cpu',
            cfg={'device':'cpu','tracking':{'buffer':8}}, timestamp=torch.arange(8,dtype=torch.float32),
            poses=torch.arange(56,dtype=torch.float32).reshape(8,7),
            uncertainties=torch.ones(8,2,2), images=torch.ones(8,3,4,4),
            affine_weights=torch.ones(8), get_lock=nullcontext)
        shared = {name:value.clone() for name,value in vars(mapper.video).items() if torch.is_tensor(value)}
        mapper.reader = CpuReader();mapper.observation_stride=2;mapper.pose_feedback=False
        mapper.frame_idxs=[];mapper.video_idxs=[];mapper.observation_journal=None
        references, events, mapped = [], [], []
        def consume(index,snapshot):
            self.assertIsNotNone(snapshot)
            references.append(weakref.ref(snapshot))
            # Exercise real owned tensor access and a write, with no retained owner.
            snapshot.video.poses[0].add_(1)
            mapped.append(index);events.append(('map',index))
            mapper.video_idxs.append(index);mapper.frame_idxs.append(index)
        mapper._map = consume
        local, remote = Pipe(duplex=True)
        try:
            mapper.pipe = ObservedPipe(local,references,events)
            messages = [dict(end=False,just_initialized=True,video_idx=0,timestamp=0)]
            messages += [dict(end=False,just_initialized=False,video_idx=index,timestamp=index) for index in range(1,6)]
            messages += [dict(end=True,just_initialized=False)]
            for message in messages:remote.send(message)
            with tempfile.TemporaryDirectory() as directory:
                mapper.backend = CpuBatchBackend(directory)
                with patch('torch.cuda.device',return_value=nullcontext()), \
                     patch('torch.cuda.synchronize') as sync, patch('torch.cuda.empty_cache') as release:
                    mapper._run()
                sync.assert_not_called();release.assert_not_called()
                self.assertEqual(mapper.backend.events,[('save','before_refine.pt'),('save','flow4d_map.pt'),('evaluate','before_refine')])
            self.assertEqual(mapped,[0,1,2,3,4,5])
            self.assertEqual(mapper.pipe.retained_at_next_recv,[False])
            self.assertTrue(all(reference() is None for reference in references))
            self.assertEqual([event for event in events if event[0]=='send'],[('send','continue')]*6)
            self.assertEqual(events[events.index(('map',0))-1],('send','continue'))
            for name,value in shared.items():torch.testing.assert_close(getattr(mapper.video,name),value,atol=0,rtol=0)
        finally:
            local.close();remote.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
