import torch
import torch.nn as nn
from torch.utils.data import Dataset 
from typing import Any

class BillingualDataset(Dataset):


    def __init__(self, ds, tokenizer_src,tokenizer_tgt,src_lang,tgt_lang,seq_len) -> None:
        super().__init__()
        
        self.seq_len = seq_len
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        
        self.sos_token = torch.tensor(tokenizer_src.token_to_id("[SOS]"), dtype=torch.int64)
        self.eos_token = torch.tensor(tokenizer_src.token_to_id("[EOS]"), dtype=torch.int64)
        self.pad_token = torch.tensor(tokenizer_src.token_to_id("[PAD]"), dtype=torch.int64)



    def __len__(self):
        return len(self.ds)
    
    #there s type here 
    #Be beack here for nuber 3
    def __getitem__(self, index: Any) -> Any:

        src_target_pair = self.ds[index]

        src_col = "english" if self.src_lang == "en" else "tagalog"
        tgt_col = "english" if self.tgt_lang == "en" else "tagalog"

        src_text = src_target_pair[src_col]
        tgt_text = src_target_pair[tgt_col]

        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1

        if len(enc_input_tokens) > self.seq_len - 2:
            enc_input_tokens = enc_input_tokens[: self.seq_len - 2]

        if len(dec_input_tokens) > self.seq_len - 1:
            dec_input_tokens = dec_input_tokens[: self.seq_len - 1]

        enc_num_padding_tokens = self.seq_len - len(enc_input_tokens) - 2
        dec_num_padding_tokens = self.seq_len - len(dec_input_tokens) - 1

        #Add SOS and EOS to the source text
        encoder_input = torch.cat(
            [
                torch.tensor([self.sos_token.item()], dtype=torch.int64),
                torch.tensor(enc_input_tokens, dtype=torch.int64),
                torch.tensor([self.eos_token.item()], dtype=torch.int64),
                torch.tensor([self.pad_token.item()] * enc_num_padding_tokens, dtype=torch.int64),


            ]
        )
        
        # Add SOS to the decoder input
        decoder_input = torch.cat(
            [
                torch.tensor([self.sos_token.item()], dtype=torch.int64),
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                torch.tensor([self.pad_token.item()] * dec_num_padding_tokens, dtype=torch.int64),

            ]

        )
        
        # From te expected output from the decoder we add a EOS to the label
        label = torch.cat(
            [
                torch.tensor(dec_input_tokens, dtype=torch.int64),
                torch.tensor([self.eos_token.item()], dtype=torch.int64),
                torch.tensor([self.pad_token.item()] * dec_num_padding_tokens, dtype=torch.int64),

            ]
        )

        assert encoder_input.size(0) == self.seq_len
        assert decoder_input.size(0) == self.seq_len 
        assert label.size(0) == self.seq_len

        return {
            "encoder_input": encoder_input, # (Seq_len)
            "decoder_input": decoder_input, # (Seq_Len)
            "encoder_mask" : (encoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int(), # (1,1,Seq_Len)
            "decoder_mask" : (decoder_input != self.pad_token).unsqueeze(0).unsqueeze(0).int() & causal_mask(decoder_input.size(0)),
            "label": label,
            "src_text": src_text,
            "tgt_text": tgt_text
        }
    
def causal_mask(size):
    mask = torch.triu(torch.ones(1,size,size), diagonal=1).type(torch.int)
    return mask == 0



         