
# Scope
The test suite described in this document concern the set of tests that have been chosen in order to establish the correctness of the training workflow. 

- The test_config tests cover basic configuration behaviour.
- The test_tokenizer cover the tokenizer behaviour.
- The test_component establishes the correctness of each component of the decoder only transformer. More precisely: 
    1. The causal attention test establishes that earlier token outputs must not depend on future token inputs;
    2. The Attention weights test establishes that Allowed attention probabilities sum to one;
    3. The Decoder output shape ensures that (B,T,D) input produces (B,T,D) output;
    4. The Language-model logits ensures that Shape must equal (B,T,V)
