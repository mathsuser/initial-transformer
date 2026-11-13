# From root directory, run the following command to execute the test:
# python -m pytest tests/test_components.py -v

from initial_transformer.decoder_block import *
from initial_transformer.embeddings import *
from initial_transformer.feed_forward import *
from initial_transformer.attention import *
from initial_transformer.positional_encoding import *
import torch

def SetUp(): 
    torch.manual_seed(42)
    x = torch.randn(4, 10, 20)
    return x

def  test_embedding():
    token_ids = torch.tensor([[4,5,4],[5,4,5]])
    emb = TokenEmbedding(8,16)
    out = emb(token_ids)
    assert tuple(out.shape)==(2,3,16)
    assert torch.equal(out[0,0],out[0,2])

def test_positions():
    for cls in (SinusoidalPositionalEncoding,LearnedPositionalEncoding):
        model = cls(20,16)
        x = SetUp()
        out = model(x)
        assert tuple(out.shape)== tuple(x.shape)
        assert not torch.allclose(out,x)   

def test_single_head_causal_mask_and_shape():
        head = SingleHeadSelfAttention(20,5,0.0)
        x = SetUp()
        out,w = head(x,return_weights=True)
        assert tuple(out.shape) == (4,10,5)
        assert tuple(w.shape) == (4, 10, 10)
        assert torch.all(w.triu(diagonal=1)==0)        
        assert torch.allclose(w.sum(-1),torch.ones(4,10),atol=1e-6)


def test_multi_head_causality_and_gradients():
        model = MultiHeadSelfAttention(20,5,0.0).eval() # .eval() turns on evaluation mode so no dropout 
        x = SetUp()
        x = x.clone().requires_grad_() # creates an independent copy of the tensor x and tells PyTorch to start tracking mathematical operations on it for backpropagation
        out,w = model(x,return_weights=True)
        assert tuple(out.shape) == (4, 10, 20) # testing shape of multi head attention output
        assert tuple(w.shape) == (4, 5, 10, 10) # testing the shape of weights # Each head produces an attention-weight matrix of shape (B, T, T). Stacking N heads wrt columns give a shape (B, N, T, T). 
        assert torch.all(w.triu(diagonal=1)==0)
        corrupted = x.detach().clone()
        corrupted[:,-1] += 1000
        assert torch.allclose(model(x)[:,:-1],model(corrupted)[:,:-1],atol=1e-5)
        out.square().mean().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()

def test_ffn_is_positionwise():
        model = PositionwiseFeedForward(20,64).eval()
        x = SetUp()
        corrupted = x.clone()
        corrupted[:,-1] += 100
        assert torch.equal(model(x)[:,:-1],model(corrupted)[:,:-1])

def test_decoder_block_preserves_shape():
        block = DecoderBlock(20,4,64).eval()
        x = SetUp()
        assert tuple(block(x).shape)==(4,10,20)