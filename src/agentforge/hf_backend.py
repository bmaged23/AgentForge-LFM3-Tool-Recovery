"""Transformers generation backend for calibration and evaluation runs.

``torch`` is imported lazily so the CPU tests run without it.
"""
import time

DECODING_KEYS = ('max_new_tokens', 'do_sample', 'temperature', 'top_k', 'repetition_penalty', 'use_cache')


def builtin_config(config):
    """Make Transformers' built-in LFM3 apply the checkpoint's partial rotation.

    The pinned checkpoint config marks full-attention RoPE as ``default`` with
    ``partial_rotary_factor`` 0.5. Transformers 5.24.0 ignores that factor for
    ``default`` and rotates every dimension. Its ``proportional`` type gives the
    same frequencies as the repository model code.
    """
    parameters = config.rope_parameters
    full = parameters['full_attention']
    if full.get('partial_rotary_factor') != 0.5 or full.get('rope_type') not in ('default', 'proportional'):
        raise ValueError('unexpected full-attention RoPE settings')
    config.rope_parameters = {**parameters, 'full_attention': {**full, 'rope_type': 'proportional'}}
    return config


def check_partial_rotation(model):
    """Fail unless full-attention layers rotate only half of their frequencies."""
    frequencies = model.model.rotary_emb.full_attention_inv_freq
    rotated = int((frequencies != 0).sum())
    if rotated * 2 != len(frequencies):
        raise ValueError(f'full-attention RoPE rotates {rotated} of {len(frequencies)} frequencies')


class Backend:
    def __init__(self, model, tokenizer, enable_thinking=False):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.enable_thinking = enable_thinking

    def _generate(self, messages, tools, enable_thinking, settings):
        import torch
        inputs = self.tokenizer.apply_chat_template(
            messages, tools=tools, enable_thinking=enable_thinking, add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors='pt').to(self.model.device)
        length = int(inputs['input_ids'].shape[1])
        with torch.inference_mode():
            output = self.model.generate(**inputs, **settings)
        # Moving the tokens to the host also waits for any queued GPU work.
        return length, output[0, length:].tolist()

    def greedy(self, prompt, max_new_tokens, use_cache):
        """Return new token IDs for one prompt without sampling or penalties."""
        _, tokens = self._generate(prompt['messages'], prompt['tools'], self.enable_thinking, {
            'max_new_tokens': max_new_tokens, 'do_sample': False, 'use_cache': use_cache})
        return tokens

    def factory(self, seed, decoding, template_settings):
        """Seed the sampler and return a ``generate`` that records its usage."""
        import torch
        settings = {key: decoding[key] for key in DECODING_KEYS}
        thinking = template_settings['enable_thinking']
        torch.manual_seed(seed)

        def generate(messages, tools):
            start = time.monotonic()
            length, tokens = self._generate(messages, tools, thinking, settings)
            generate.usage.append({'input_tokens': length, 'output_tokens': len(tokens),
                                   'hit_cap': len(tokens) >= settings['max_new_tokens'],
                                   'seconds': round(time.monotonic() - start, 3)})
            return self.tokenizer.decode(tokens, skip_special_tokens=False)

        generate.usage = []
        return generate
