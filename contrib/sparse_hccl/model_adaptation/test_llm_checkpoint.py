import json
import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from deepseek_top32.llm_checkpoint import load_checkpoint


class Model:
    def __init__(self, tensors):
        self.params = {k: torch.nn.Parameter(v) for k,v in tensors.items()}
    def to(self, device):
        return self
    def state_dict(self):
        return self.params
    def named_parameters(self):
        return self.params.items()
    def named_buffers(self):
        return []


class CheckpointTests(unittest.TestCase):
    def run_load(self, hf, model, rank=0):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save_file(hf, str(path/'part.safetensors'))
            (path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:'part.safetensors' for k in hf}}))
            return load_checkpoint(model, path, rank, 2, torch.device('cpu'))

    def test_exact_precision_and_parameter_identity(self):
        value = torch.tensor([[1.0001, -0.0],[2.0001, 3.0001]], dtype=torch.float32)
        model = Model({'hc_head.hc_fn.weight':torch.zeros_like(value,dtype=torch.bfloat16)})
        original = model.params['hc_head.hc_fn.weight']
        original.sequence_parallel = True
        result = self.run_load({'hc_head_fn':value}, model)
        self.assertIs(model.params['hc_head.hc_fn.weight'],original)
        self.assertTrue(original.sequence_parallel)
        self.assertTrue(torch.equal(original.detach().view(torch.uint8),value.view(torch.uint8)))
        self.assertTrue(result['bitwise_readback'])

    def test_tp_gate_up_and_down(self):
        a=torch.arange(16,dtype=torch.bfloat16).reshape(4,4)
        b=a+20
        c=a+40
        model=Model({'decoder.layers.0.mlp.experts.linear_fc1.weight0':torch.zeros(4,4,dtype=torch.bfloat16),
                     'decoder.layers.0.mlp.experts.linear_fc2.weight0':torch.zeros(4,2,dtype=torch.bfloat16)})
        result=self.run_load({'layers.0.ffn.experts.0.w1.weight':a,
                              'layers.0.ffn.experts.0.w3.weight':b,
                              'layers.0.ffn.experts.0.w2.weight':c},model,rank=1)
        self.assertTrue(torch.equal(model.params['decoder.layers.0.mlp.experts.linear_fc1.weight0'],torch.cat([a[2:],b[2:]])))
        self.assertTrue(torch.equal(model.params['decoder.layers.0.mlp.experts.linear_fc2.weight0'],c[:,2:]))
        self.assertEqual(result['loaded_tensors'],2)

    def test_unloaded_main_key_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unloaded checkpoint keys'):
            self.run_load({'unknown':torch.ones(2)},Model({}))

if __name__=='__main__': unittest.main()
