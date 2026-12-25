"""Token-level training labels that cover only the model's own replies.

Each assistant turn is located by rendering the prompt exactly as evaluation
does (generation prompt, thinking disabled) and the same conversation with the
reply. Every other token, including tool results, gets ``IGNORE``.
"""
IGNORE = -100
END = '<|im_end|>'


def _render(tokenizer, messages, tools, generation_prompt):
    return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, enable_thinking=False,
                                         add_generation_prompt=generation_prompt)


def reply_spans(record, tokenizer):
    """Return the full text and one ``(start, end)`` character span per reply."""
    messages, tools = record['messages'], record['tools']
    text = _render(tokenizer, messages, tools, False)
    spans = []
    for index, message in enumerate(messages):
        if not record['assistant_loss_mask'][index]:
            continue
        if message['role'] != 'assistant':
            raise ValueError('loss mask covers a non-assistant message')
        prompt = _render(tokenizer, messages[:index], tools, True)
        turn = _render(tokenizer, messages[:index + 1], tools, False)
        if not turn.startswith(prompt) or not text.startswith(turn):
            raise ValueError('inference prompt is not a prefix of the training text')
        end = turn.rindex(END) + len(END)
        spans.append((len(prompt), end))
    if not spans:
        raise ValueError('record has no training target')
    return text, spans


def encode(record, tokenizer, max_length=None):
    """Return token IDs, labels and the prompt length before each reply."""
    text, spans = reply_spans(record, tokenizer)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded['input_ids']), encoded['offset_mapping']
    labels = [IGNORE] * len(ids)
    starts = []
    for start, end in spans:
        inside = [i for i, (a, b) in enumerate(offsets) if a >= start and b <= end]
        straddling = [i for i, (a, b) in enumerate(offsets) if a < end and b > start and i not in inside]
        if not inside or straddling or offsets[inside[0]][0] != start or offsets[inside[-1]][1] != end:
            raise ValueError('a token crosses the boundary of a reply')
        for i in inside:
            labels[i] = ids[i]
        starts.append(inside[0])
    if max_length is not None and len(ids) > max_length:
        # Truncating would drop targets or the instructions, so refuse instead.
        raise ValueError(f'record needs {len(ids)} tokens, over the limit of {max_length}')
    return {'input_ids': ids, 'labels': labels, 'reply_starts': starts}
