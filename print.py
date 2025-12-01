import torch
from model import GPTModel


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # 模型参数
    model_param = {
        "d_model": 768,
        "d_ff": 2048,
        "d_k": 64,
        "d_v": 64,
        "n_layers": 6,
        "n_heads": 8,
        "vocab_size": 4825,
        "max_pos": 1800,
        "device": device,
    }

    model = GPTModel(**model_param)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型总参数量: {total_params}")
    print(model)


if __name__=="__main__":
    main()

"""
模型总参数量: 37128409
GPTModel(
  (decoder): Decoder(
    (embedding): Embedding(4825, 768)      
    (pos_encoding): PositionalEncoding(    
      (pos_embedding): Embedding(1800, 768)
    )
    (layers): ModuleList(
      (0-5): 6 x DecoderLayer(
        (attention): MultiHeadAttention(
          (w_q): Linear(in_features=768, out_features=512, bias=False)
          (w_k): Linear(in_features=768, out_features=512, bias=False)
          (w_v): Linear(in_features=768, out_features=512, bias=False)
          (fc): Linear(in_features=512, out_features=768, bias=False)
          (layernorm): LayerNorm((768,), eps=1e-05, elementwise_affine=True)
        )
        (pos_ffn): PoswiseFeedForwardNet(
          (fc): Sequential(
            (0): Linear(in_features=768, out_features=2048, bias=False)
            (1): ReLU()
            (2): Linear(in_features=2048, out_features=768, bias=False)
          )
          (layernorm): LayerNorm((768,), eps=1e-05, elementwise_affine=True)
        )
      )
    )
  )
  (projection): Linear(in_features=768, out_features=4825, bias=True)
)
"""

