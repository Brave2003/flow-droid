import unittest
import torch

from src.flow_droid.mapping.u2d_model import DynamicCloud


def cloud():
    result = DynamicCloud(device='cpu', max_points=8, fourier_k=2)
    result.begin_frame(0, 0.)
    result.append(torch.tensor([[0., 0., 1.]]), torch.tensor([[.8, .2, .1]]),
                  torch.ones(1, 3) * .03, frame=0, anchor=0)
    return result


class DynamicTests(unittest.TestCase):
    def test_new_node_holds_last_position_not_birth(self):
        model = cloud()
        with torch.no_grad():
            model.offsets['0'][0, 0] = .2
        model.begin_frame(1, 1.)
        torch.testing.assert_close(model.state(1)['xyz'], torch.tensor([[.2, 0., 1.]]))

    def test_later_birth_invisible_in_past(self):
        model = cloud()
        model.begin_frame(1, 1.)
        model.append(torch.tensor([[.1, 0., 1.]]), torch.ones(1, 3)*.5,
                     torch.ones(1, 3)*.03, frame=1, anchor=1)
        self.assertEqual(float(model.state(0)['opacity'][1]), 0.)
        self.assertGreater(float(model.state(1)['opacity'][1]), .5)

    def test_growth_preserves_adam_moments(self):
        model = cloud()
        model.optimizer.zero_grad()
        model.state(0)['xyz'].sum().backward()
        model.optimizer.step()
        old = model.optimizer.state[model.offsets['0']]['exp_avg'].clone()
        model.append(torch.tensor([[.1, 0., 1.]]), torch.ones(1, 3)*.5,
                     torch.ones(1, 3)*.03, frame=0, anchor=0)
        state = model.optimizer.state[model.offsets['0']]['exp_avg']
        torch.testing.assert_close(state[:1], old)
        torch.testing.assert_close(state[1:], torch.zeros(1, 3))

    def test_dynamic_motion_loss_can_fit_without_changing_reference(self):
        model = cloud()
        base = model.reference.clone()
        target = torch.tensor([[.1, 0., 1.]])
        before = (model.state(0)['xyz']-target).square().mean().item()
        for _ in range(15):
            model.optimizer.zero_grad()
            (model.state(0)['xyz']-target).square().mean().backward()
            model.optimizer.step()
        self.assertLess((model.state(0)['xyz']-target).square().mean().item(), before)
        torch.testing.assert_close(model.reference, base)

    def test_capacity_is_bounded(self):
        model = DynamicCloud(device='cpu', max_points=1)
        model.begin_frame(0, 0.)
        self.assertEqual(model.append(torch.ones(2, 3), torch.ones(2, 3)*.5,
                                      torch.ones(2, 3)*.03, frame=0, anchor=0), 1)
        self.assertEqual(model.append(torch.ones(1, 3), torch.ones(1, 3)*.5,
                                      torch.ones(1, 3)*.03, frame=0, anchor=0), 0)

    def test_common_camera_revision_applies_once_per_timestamp(self):
        model = cloud()
        model.begin_frame(1, 1.)
        with torch.no_grad():
            model.offsets['1'][0, 0] = .1
        old = torch.eye(4)
        new = torch.eye(4)
        new[0, 3] = .2
        support = torch.tensor([True])
        model.revise_camera(0, old, new, support)
        model.revise_camera(1, old, new, support)
        torch.testing.assert_close(model.state(0)['xyz'], torch.tensor([[-.2, 0., 1.]]))
        torch.testing.assert_close(model.state(1)['xyz'], torch.tensor([[-.1, 0., 1.]]))

    def test_checkpoint_restores_motion_and_adam_for_next_update(self):
        model = cloud()
        model.begin_frame(1, 1.)
        model.optimizer.zero_grad()
        model.state(1)['xyz'].sum().backward()
        model.optimizer.step()
        payload = {'state': model.state_dict(), 'times': model.times,
                   'next_id': model.next_id, 'optimizer': model.optimizer.state_dict(),
                   'model': {'max_points': 8, 'fourier_k': 2, 'time_scale': 300.}}
        restored = DynamicCloud.from_checkpoint(payload, 'cpu')
        torch.testing.assert_close(restored.state(1)['xyz'], model.state(1)['xyz'])
        for instance in (model, restored):
            instance.optimizer.zero_grad()
            instance.state(1)['xyz'].square().mean().backward()
            instance.optimizer.step()
        torch.testing.assert_close(restored.state(1)['xyz'], model.state(1)['xyz'])


if __name__ == '__main__':
    unittest.main()
