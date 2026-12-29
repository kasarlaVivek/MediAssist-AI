"""Small, model-independent token-prefix and terminal-line helpers for text generation."""
def completed(text,marker="END"):
    # The parser still validates all preceding lines. Never trim a malformed output.
    return isinstance(text,str) and bool(text.strip()) and text.strip().splitlines()[-1].strip()==marker

class PrefixChoices:
    """Trie for a finite set of complete token sequences. No selection without model decoding."""
    def __init__(self, sequences, eos_ids):
        self.tree={}
        self.eos=tuple(sorted(set(eos_ids)))
        if not self.eos or not sequences:
            raise ValueError("Missing choices or end tokens.")
        for seq in sequences:
            if not seq or any(t in self.eos for t in seq):
                raise ValueError("Unexpected end token in choice.")
            node=self.tree
            for t in seq:
                node=node.setdefault(int(t),{})
            node[None]=True

    def allowed(self, continuation):
        node=self.tree
        for t in continuation:
            if int(t) not in node:
                raise ValueError("Model left constrained response grammar.")
            node=node[int(t)]
        result=[k for k in node if k is not None]
        if None in node:
            result+=list(self.eos)
        if not result:
            raise ValueError("Empty response grammar.")
        return sorted(set(result))

def finite_choice_sequences(tokenizer, choices, cap, eos_ids):
    """Check distinct, round-trippable choices with room for a real end token."""
    sequences={}
    for choice in choices:
        seq=tuple(tokenizer.encode(choice,add_special_tokens=False))
        if (not seq or len(seq)+1>cap or any(t in eos_ids for t in seq) or
            tokenizer.decode(seq,skip_special_tokens=True).strip()!=choice or seq in sequences):
            raise ValueError("Invalid or ambiguous finite choice encoding.")
        sequences[seq]=choice
    if set(sequences.values())!=set(choices):
        raise ValueError("Incomplete finite choice encoding.")
    return sequences

def finished_choice(tokens, sequences, eos_ids):
    """Only a complete allowed sequence followed by EOS is accepted."""
    tokens=tuple(tokens)
    if not tokens or tokens[-1] not in eos_ids:
        return None
    return sequences.get(tokens[:-1])
