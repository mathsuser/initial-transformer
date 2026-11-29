from types import SimpleNamespace
import torch
from torch import nn
import initial_transformer.inference as inference_module


class ControlledModel(nn.Module):
    def __init__(self, vocab_size=5, max_seq_len=4, fixed_logits=None):
        super().__init__()

        self.vocab_size = vocab_size
        self.config = SimpleNamespace(max_seq_len=max_seq_len)
        self.fixed_logits = fixed_logits
        self.seen_lengths = []
        self.grad_enabled_states = []
        self.training_states = []

    def forward(self, input_ids):
        self.grad_enabled_states.append(torch.is_grad_enabled())
        self.training_states.append(self.training)
        B, T = input_ids.shape
        self.seen_lengths.append(T)
        # Construct logits for every position: (B, T, V)
        logits = torch.zeros(
            B, T, self.vocab_size,
            device=input_ids.device
        )
        if self.fixed_logits is not None:
            # Assign the same vocabulary scores to every context position.
            logits[:] = self.fixed_logits
            return logits, None
        # Define a deterministic rule:
        # Each token predicts its successor modulo vocabulary size.
        next_ids = (input_ids + 1) % self.vocab_size

        # Assign the highest logit (10.0) to the expected next token.
        logits.scatter_(2, next_ids.unsqueeze(-1), 10.0)

        return logits, None


def test_greedy_decoding():
    model = ControlledModel()
    input_ids = torch.tensor([
    [0, 1, 2],
    [2, 3, 4]
])
    logits, _ = model(input_ids) # has  has shape (2, 3, 5): five vocabulary scores for each token position.
    # generate_out has shape (2, 6): the original three tokens plus three generated tokens.
    generate_out = inference_module.generate(model, input_ids,max_new_tokens=3, greedy=True)
    
       
    expected_next = logits[:, -1, :].argmax(dim=-1)
    actual_next = generate_out[:, input_ids.shape[1]]

    expected_output = torch.tensor([ # \[\text{next token}=(\text{current token}+1)\bmod 5,\]
    [0, 1, 2, 3, 4, 0],
    [2, 3, 4, 0, 1, 2]
    ])

    assert torch.equal(generate_out, expected_output)
    assert torch.equal(expected_next, actual_next)


def test_top_k_decoding(monkeypatch):
    model = ControlledModel(
    fixed_logits=torch.tensor([1.0, 4.0, 2.0, 5.0, 0.5]))
    input_ids = torch.tensor([
    [0, 1, 2],
    [2, 3, 4]
])
    top_k = 3

    probas = []

    # Preserve the original PyTorch sampling function
    original_multinomial = torch.multinomial

    def record_multinomial(probs, num_samples, **kwargs):

        # Record the probability distribution received by multinomial
        probas.append(probs.detach().clone())

        # Execute the original sampling operation
        return original_multinomial(
            probs,
            num_samples=num_samples,
            **kwargs
        )

    monkeypatch.setattr(
        inference_module.torch,
        "multinomial",
        record_multinomial
    )    
    

    # generate_out has shape (2, 6): the original three tokens plus three generated tokens.
    generate_out = inference_module.generate(model, input_ids,max_new_tokens=3, greedy=False, top_k = top_k)
    
    
    
    
    # Three generation steps produce three probability tensors
    assert len(probas) == 3

    for p in probas:
        # Excluded tokens must have zero probability
        assert torch.all(p[:, [0, 4]] == 0)

        # Retained tokens must have positive probability
        assert torch.all(p[:, [1, 2, 3]] > 0)

        # Probabilities must sum to one for each batch element
        assert torch.allclose(
            p.sum(dim=-1),
            torch.ones(p.shape[0])
    )
    
  
    
def test_stochastic_sampling_and_reproducibility():
    model = ControlledModel(
    fixed_logits=torch.tensor([1.0, 4.0, 2.0, 5.0, 0.5])
)
    input_ids = torch.tensor([
        [0, 1, 2],
        [2, 3, 4]
    ])
    torch.manual_seed(42)
    output_1 = inference_module.generate(model = model, 
                                         input_ids=input_ids,
                                         max_new_tokens=3,
                                         greedy=False)

    torch.manual_seed(42)
    output_2 = inference_module.generate(model = model, 
                                         input_ids=input_ids,
                                         max_new_tokens=3,
                                         greedy=False)

    assert torch.equal(output_1, output_2)

def test_context_window_handling():
    model = ControlledModel()
    input_ids = torch.tensor([
            [0, 1, 2],
            [2, 3, 4]
        ])
    generate_out = inference_module.generate(model = model, 
                                         input_ids=input_ids,
                                         max_new_tokens=5,
                                         greedy=False)


    assert model.seen_lengths == [3, 4, 4, 4, 4]
    assert generate_out.shape == (2, 8)

def test_EOS_termination():
    model = ControlledModel()
    eos_id = 4
    input_ids = torch.tensor([
    [0, 1, 3],
    [2, 0, 3]
])
    generate_out = inference_module.generate(model = model, 
                                         input_ids=input_ids,
                                         max_new_tokens=5,
                                         greedy=True, 
                                         eos_id=eos_id)

    expected_out = torch.tensor([
    [0, 1, 3, 4],
    [2, 0, 3, 4]
])
    
    assert torch.equal(generate_out, expected_out)

def test_sequences_stop_independently_at_eos():
    model = ControlledModel()
    input_ids = torch.tensor([
        [2, 3],
        [0, 1],
    ])

    generated = inference_module.generate(
        model=model,
        input_ids=input_ids,
        max_new_tokens=5,
        greedy=True,
        eos_id=4,
    )

    expected = torch.tensor([
        [2, 3, 4, 4, 4],
        [0, 1, 2, 3, 4],
    ])
    assert torch.equal(generated, expected)


def test_model_mode_preservation_and_gradient_isolation():
    
    model = ControlledModel()
    input_ids = torch.tensor([
                [0, 1, 2],
                [2, 3, 4]
            ])
    model.train()
    generate_out = inference_module.generate(model = model, 
                                             input_ids=input_ids,
                                             max_new_tokens=5,
                                             greedy=True)
    assert model.training_states
    assert all(state is False for state in model.training_states)
    assert model.grad_enabled_states
    assert all(not state for state in model.grad_enabled_states)
    assert model.training is True

    model.grad_enabled_states.clear()
    model.training_states.clear()
    model.eval()
    generate_out = inference_module.generate(model = model, 
                                                 input_ids=input_ids,
                                                 max_new_tokens=5,
                                                 greedy=True)
    assert model.training_states
    assert all(state is False for state in model.training_states)
    assert model.grad_enabled_states
    assert all(not state for state in model.grad_enabled_states)
    assert model.training == False
   