"""Create a tiny local model/tokenizer and synthetic Parquet for a training smoke."""
import argparse
import json
from pathlib import Path

import torch
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast
import model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    vocab={'[UNK]':0,'[EOS]':1,'[PAD]':2}
    vocab.update({f'word{i}':i+3 for i in range(125)})
    tokenizer=Tokenizer(WordLevel(vocab,unk_token='[UNK]'))
    tokenizer.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',eos_token='[EOS]',pad_token='[PAD]')
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/tiny.json').read_text())
    config.update(vocab_size=128,eos_token_id=1,pad_token_id=2,msa_topk=2,max_position_embeddings=4096)
    path=args.output/'config.json';path.write_text(json.dumps(config,indent=2)+'\n')
    torch.manual_seed(42)
    net=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path),attn_implementation='eager').to(torch.bfloat16)
    net.save_pretrained(args.output/'model');tokenizer.save_pretrained(args.output/'model')
    data=args.output/'data';data.mkdir()
    texts=[' '.join(f'word{(j+i)%125}' for j in range(60+(i%3)*70)) for i in range(120)]
    pq.write_table(pa.table({'text':texts}),data/'train.parquet')
    print(args.output.resolve())


if __name__=='__main__':main()
