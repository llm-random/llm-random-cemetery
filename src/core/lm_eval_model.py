"""A model as lm-eval sees it: how likely a continuation is after a context.

documents/notes/downstream_tasks.md. What surrounds the forward pass is lm-eval's own
`TemplateLM`: how a context and its continuation are split into tokens, and the
end-of-text token that stands in for an empty context (BLiMP's sentences have none).
This file adds the batching and the arithmetic, which is lm-eval's HFLM's: the model
reads `context + continuation` without its last token, at most `max_length` tokens of
it, cut from the left. tests/test_downstream.py compares the two on one model.
"""

import contextlib

import torch
from lm_eval.api.model import TemplateLM

# Tokens per forward, padding included. AME's reference kernel holds the scores of a
# whole batch, rows x heads x n^2: 5.4 GB at h20 for rows of 2048.
BATCH_TOKENS = 32768
# Positions scored at once: each needs the logits of the whole vocabulary in fp32.
HEAD_CHUNK = 4096


class ScoringLM(TemplateLM):
    """Log-likelihood requests only; every task of the suites is made of them.

    `body(input_ids)` gives the last hidden states `[rows, n, d]` and `head(hidden)`
    their logits, so the head runs on the scored positions alone. `context` is entered
    around both, e.g. autocast.
    """

    def __init__(
        self,
        body,
        head,
        tokenizer,
        max_length,
        device,
        context=contextlib.nullcontext,
        batch_tokens=BATCH_TOKENS,
    ):
        super().__init__()
        self.body = body
        self.head = head
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.context = context
        self.batch_tokens = batch_tokens
        self.truncated = 0  # requests longer than max_length, over the LM's life
        self._device = torch.device(device)

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=False)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kwargs):
        pairs = [(context, continuation) for _, context, continuation in requests]

        def tokens_read(i):
            return max(1, min(sum(map(len, pairs[i])) - 1, self.max_length))

        # Longest first: a batch's rows are then of about one length, and a batch that
        # does not fit in memory fails at the start.
        order = sorted(range(len(pairs)), key=tokens_read, reverse=True)
        answers = [None] * len(pairs)
        start = 0
        while start < len(order):
            rows = max(1, self.batch_tokens // tokens_read(order[start]))
            batch = order[start : start + rows]
            for i, answer in zip(batch, self._score([pairs[i] for i in batch])):
                answers[i] = answer
            start += rows
        return answers

    @torch.no_grad()
    def _score(self, batch):
        """(log-likelihood of the continuation, whether greedy decoding gives it) for
        each (context tokens, continuation tokens) of one batch."""
        inputs, targets, rows, columns = [], [], [], []
        for row, (context, continuation) in enumerate(batch):
            if not context or not continuation:
                raise ValueError("a request needs a context and a continuation token")
            if len(continuation) > self.max_length:
                raise ValueError(
                    f"a continuation of {len(continuation)} tokens does not fit in "
                    f"max_length={self.max_length}"
                )
            tokens = context + continuation
            if len(tokens) > self.max_length + 1:
                self.truncated += 1
                tokens = tokens[-(self.max_length + 1) :]
            inputs.append(tokens[:-1])
            # The logits at position p predict token p + 1.
            first = len(tokens) - 1 - len(continuation)
            rows.extend([row] * len(continuation))
            columns.extend(range(first, len(tokens) - 1))
            targets.extend(continuation)

        # Padded on the right, where causal attention never looks from a real token.
        width, pad = max(map(len, inputs)), self.eot_token_id
        padded = [tokens + [pad] * (width - len(tokens)) for tokens in inputs]
        input_ids = torch.tensor(padded, device=self._device)
        rows = torch.tensor(rows, device=self._device)
        columns = torch.tensor(columns, device=self._device)
        targets = torch.tensor(targets, device=self._device)

        logprobs, greedy = [], []
        with self.context():
            hidden = self.body(input_ids)[rows, columns]
            for part, target in zip(
                hidden.split(HEAD_CHUNK), targets.split(HEAD_CHUNK)
            ):
                logits = self.head(part).float()
                greedy.append(logits.argmax(-1) == target)
                logprobs.append(
                    logits.log_softmax(-1).gather(-1, target[:, None])[:, 0].double()
                )
        total = torch.zeros(len(batch), dtype=torch.float64, device=self._device)
        total.index_add_(0, rows, torch.cat(logprobs))
        missed = torch.zeros(len(batch), dtype=torch.long, device=self._device)
        missed.index_add_(0, rows, (~torch.cat(greedy)).long())
        return list(zip(total.tolist(), (missed == 0).tolist()))

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        raise NotImplementedError(
            "the downstream suites hold no whole-text likelihoods"
        )

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError("the downstream suites hold no generation tasks")


def export_lm(loaded, device, batch_tokens=BATCH_TOKENS) -> ScoringLM:
    """The ScoringLM of a model loaded from an export (src.core.export.load_export)."""
    from transformers import AutoTokenizer

    from src.core.ame import AMEAttention

    model = loaded.model
    for module in model.modules():
        if isinstance(module, AMEAttention):
            # The kernel that materializes the scores. Flex, which AME trains with,
            # compiles once per input shape, and here every batch has its own. The
            # two compute the same function (tests/test_ame.py).
            module.backend = "reference"
    return ScoringLM(
        body=lambda ids: model.encoder(model.embedding(ids), ids),
        head=model.head,
        tokenizer=AutoTokenizer.from_pretrained(loaded.meta["tokenizer"]),
        # A row of sequence_length tokens is sequence_length - 1 inputs and targets.
        max_length=loaded.meta["sequence_length"] - 1,
        device=device,
        context=loaded.forward_context,
        batch_tokens=batch_tokens,
    )
