import torch


def _select(scores, prefix, options, sample):
    if options is not None:
        allowed = sorted(
            {
                s[len(prefix)]
                for s in options
                if len(s) > len(prefix) and s[: len(prefix)] == prefix
            }
        )
        if not allowed:
            raise ValueError("Prefix matches no candidate")
        masked = torch.full_like(scores, -torch.inf)
        masked[:, allowed] = scores[:, allowed]
        scores = masked
    if sample:
        from transformers.generation.logits_process import TopPLogitsWarper

        scores = TopPLogitsWarper(0.95)(None, scores)
        return torch.multinomial(scores.softmax(-1), 1)
    return scores.argmax(-1, keepdim=True)


@torch.inference_mode()
def generate(
    runtime,
    decoder,
    pixels,
    history,
    question,
    *,
    max_new_tokens=16,
    sample=False,
    options=None,
):
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    requests = [(history, question, pixels)]
    if history:
        requests.extend([([], question, pixels), ([], question, None)])
    states = [runtime.start(*request) for request in requests]
    candidates = None
    if options is not None:
        candidates = []
        for option in options:
            targets = [
                runtime.target(h, q, option, image is not None) for h, q, image in requests
            ]
            suffixes = [[x for x in target["labels"] if x != -100] for target in targets]
            if any(s != suffixes[0] for s in suffixes):
                raise ValueError("Candidate tokenization differs between branches")
            candidates.append(suffixes[0])
        if len(set(map(tuple, candidates))) != len(options) or not candidates:
            raise ValueError("Expected distinct candidate sequences")
        if max(map(len, candidates)) > max_new_tokens:
            raise ValueError("Increase max_new_tokens to cover every option and EOS")

    tokens, gates = [], []
    for _ in range(max_new_tokens):
        outputs = [runtime.step(s) for s in states]
        if history:
            scores, weight = decoder(*outputs)
            gates.append(weight.item())
        else:
            scores = outputs[0][0]
        token = _select(scores, tokens, candidates, sample)
        tokens.append(token.item())
        if tokens[-1] in runtime.eos:
            break
        for state in states:
            state["ids"] = torch.cat([state["ids"], token], dim=-1)
    if candidates is not None and tokens not in candidates:
        raise RuntimeError("Incomplete candidate sequence")
    return tokens, gates
