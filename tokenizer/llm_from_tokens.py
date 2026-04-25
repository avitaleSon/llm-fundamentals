""" This script compares different ways to obtain outputs from LLM.
Firstly, a pipeline object is created after specifying model and tokenizer.
Altenatively, the tokenizer can be used to convert text into tokens, which are then fed into the model to get the output.
"""
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
# Warning control
import warnings
warnings.filterwarnings('ignore')

if __name__ == "__main__":
    model_name = 'gpt2'
    
    input_prompt = "The biggest city in Italy is"

    # Define Tokenizer and Model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Using pipeline
    generator = pipeline(
        "text-generation",
        tokenizer=tokenizer,
        model=model,
        return_full_text=False, # False means to not include the prompt text in the returned text
        max_new_tokens=5, 
        do_sample=False, # no randomness in the generated text
    )
    output = generator(input_prompt)
    pipeline_text = output[0]['generated_text']
    print("Pipeline Output:", pipeline_text)   

    # Using tokenizer and model directly (same approach for comparison)
    input_ids = tokenizer(input_prompt, return_tensors='pt').input_ids
    # Get model output with hidden states
    model_output = model(input_ids, output_hidden_states=True) # B, Num Sequence, 768
    # Extract hidden states from the last layer (before lm_head)
    hidden_states = model_output.hidden_states[-1]  # 1xVocab_size=50257
    print(f"Hidden States Shape: {hidden_states.shape}")
    # Get the output of the last sequence for the lm_head
    # LLM predicts next token based on the last hidden state.
    # Run lm-head prediection on last hidden state
    last_hidden_state = hidden_states[0, -1]  # Shape: (768,)
    lm_head_output = model.lm_head(last_hidden_state)
    print(f"LM Head Output Shape: {lm_head_output.shape}")
    full_output = tokenizer.decode(lm_head_output.argmax(dim=-1), skip_special_tokens=True)
    
    print(f"Direct Model Output: {full_output}\n{'-'*50}\n")