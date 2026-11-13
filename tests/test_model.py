import torch
from initial_transformer.model import *
from initial_transformer.config import ModelConfig



def test_end_to_end_shapes_loss_and_gradient():
    torch.manual_seed(10)
    cfg = ModelConfig(vocab_size=30,d_model=16,n_heads=4,n_layers=2,
                            d_ff=32,max_seq_len=12,dropout=0.0)
    model = DecoderOnlyTransformer(cfg).eval()
    ids = torch.randint(3,30,(2,9))
    labels = torch.randint(3,30,(2,9))
    logits,loss = model(ids,labels)
    assert tuple(logits.shape)==(2,9,30)
    assert torch.isfinite(loss)  
    loss.backward()
    assert model.tokens.embedding.weight.grad is not None
    assert torch.isfinite(model.tokens.embedding.weight.grad).all()
    assert model.parameter_count()>0
        
def test_future_tokens_cannot_change_prefix_logits():
    torch.manual_seed(11)
    model = DecoderOnlyTransformer(ModelConfig(32,32,4,2,64,12,0.0)).eval()
    a = torch.tensor([[3,4,5,6,7,8]])
    b = torch.tensor([[3,4,5,6,7,21]])
    la,_ = model(a)
    lb,_ = model(b)
    assert torch.allclose(la[:,:-1],lb[:,:-1],atol=1e-5,rtol=1e-5)
        