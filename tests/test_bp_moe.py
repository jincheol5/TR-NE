import unittest

import pandas as pd
import torch

from graph import GNN_Graph
from model import BP_MoE


class BPMoETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = BP_MoE(172, 172, 4, 8, 8, n_neighbor=2, n_last_event=3)
        self.df = pd.DataFrame(dict(u=[1, 2, 1], i=[2, 3, 3], t=[1, 2, 3], idx=[1, 2, 3]))
        self.reset_graph()

    def reset_graph(self):
        self.model.set_graph(GNN_Graph(self.df))
        self.model.last_state.init_last_state(1)
        self.model.graph.set_last_state(self.model.last_state.last_state)

    def test_stream(self):
        model = self.model
        for rows in (self.df[:2], self.df[2:]):
            batch = [torch.tensor(rows[key].values) for key in rows]
            model.graph.update_in_adj(*batch)
            model.update_memory(*batch)
            _, dst, times, _ = batch
            logits = model(dst, times.max().expand_as(dst))
            self.assertEqual(logits.shape, dst.shape)
            model.zero_grad()
            (logits.mean() + model.aux_loss).backward()
            for layer in (model.gru, model.router.gate, model.router.noise):
                grad = next(layer.parameters()).grad
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        self.assertEqual(model.last_time.tolist(), [0, 3, 2, 3])
        self.reset_graph()
        self.assertFalse(model.memory.any())
        self.assertFalse(model.last_time.any())

    def test_empty_history_eval(self):
        self.model.eval()
        args = torch.tensor([1, 3]), torch.tensor([0, 0])
        first = self.model(*args)
        self.assertTrue(torch.isfinite(first).all())
        torch.testing.assert_close(first, self.model(*args))
