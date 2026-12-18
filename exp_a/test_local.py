import unittest
from bank import groups,schedule
from sensors import energy_fields
class Tests(unittest.TestCase):
    def test_bank(self):
        a=groups()
        self.assertEqual(sum(len(g)==5 for g in a),8)
        self.assertEqual(len(schedule('pilot',1,1)),24)
        for g in schedule('baseline',3,4):
            if len(g)>1:self.assertEqual([q['turn'] for q in g],[1,2,3,4,5])
    def test_energy(self):
        self.assertEqual(energy_fields(1,2001,1,1,None)['net_gpu_j'],1)
        self.assertIsNone(energy_fields(3,3,1,1,None)['gpu_j'])
    def test_generate(self):
        from transformers import LlamaConfig,LlamaForCausalLM,PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from engine import infer
        import torch
        torch.manual_seed(1)
        tok=PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({'test':0,'unk':1,'eos':2,'pad':3},unk_token='unk')),unk_token='unk',eos_token='eos',pad_token='pad')
        tok.chat_template="{% for m in messages %}{{ m.content }}{% endfor %}"
        m=LlamaForCausalLM(LlamaConfig(vocab_size=4,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,intermediate_size=32,eos_token_id=None)).eval()
        x=infer(m,tok,[dict(role='user',content='test')],dict(thinking=False,max_new_tokens=4,carbon_g_per_kwh=None),'x','validate')
        self.assertEqual((x['isl'],x['osl'],x['tokens'][-1]['context']),(1,4,4))
        import tempfile,subprocess,sys,json
        from pathlib import Path
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as d:
            for i in (1,2):
                folder=Path(d)/'tiny'/'validate'/f'r{i:03}'
                folder.mkdir(parents=True)
                x.update(qid='one',round=i,request=str(i),model='tiny',mode='validate',history=[],replay=None)
                (folder/'one.json').write_text(json.dumps(x))
            subprocess.run([sys.executable,'report.py',d],check=True)
            self.assertEqual(pq.read_table(Path(d)/'exports/tokens.parquet').num_rows,8)
if __name__=='__main__':unittest.main()
