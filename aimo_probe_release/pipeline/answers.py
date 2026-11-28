"""Conservative final-answer parsing, with exact integer storage.

This is our versioned research parser, not the organizers' unpublished scorer.
An answer must end the response (apart from formatting). For truncated responses
the caller additionally requires a visible transition out of thinking.
"""
import math
import numbers
import re

PARSER_VERSION = 'final-v2'


def canonical_integer(value):
    """Strings preserve integers beyond int64; unsafe legacy floats are unknown."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return str(int(value)) if math.isfinite(value) and value == int(value) and abs(value) <= 2**53 else None
    s = str(value).strip().replace('\N{MINUS SIGN}', '-')
    if not re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)', s):
        return None
    return str(int(s.replace(',', '')))


def legacy_parse(text):
    m = re.findall(r'ANSWER:\s*\**\s*(-?\d+)', text) or re.findall(r'\\boxed\{\s*(-?\d+)\s*\}', text)
    return int(m[-1]) if m else None


def _unwrap(value):
    value = value.strip()
    # Formatting only: never strip decimal/fraction content or explanatory words.
    for _ in range(8):
        previous = value
        for left, right in [('**','**'), ('`','`'), ('$$','$$'), ('$','$'), ('\\(','\\)'), ('\\[','\\]')]:
            if value.startswith(left) and value.endswith(right) and len(value) >= len(left)+len(right):
                value = value[len(left):-len(right)].strip()
        for command in ('boxed','text','mathrm','mathbf'):
            prefix = '\\'+command+'{'
            if value.startswith(prefix) and value.endswith('}'):
                value = value[len(prefix):-1].strip()
        if previous == value:
            break
    return value


def _strip_unmatched_tail(value):
    """Closing formatting whose opener stood before the marker: `\\[ \\boxed{5} \\]`, `**ANSWER: 5**`."""
    for _ in range(8):
        previous = value
        value = value.rstrip()
        if value.endswith('.'):
            value = value[:-1].rstrip()
        for closer, opener in (('\\]', '\\['), ('\\)', '\\(')):
            if value.endswith(closer) and value.count(opener) < value.count(closer):
                value = value[:-len(closer)]
        for mark in ('$$', '**', '$', '`'):
            if value.endswith(mark) and value.count(mark) % 2:
                value = value[:-len(mark)]
                break
        if previous == value:
            break
    return value.strip()


def parse_response(text):
    result = dict(pred=None, nan_ans=False, final_valid=False, final_boundary=False,
                  parse_status='missing_final_answer', parser_verified=True)
    if not isinstance(text, str):
        return result
    # Accommodate retained Harmony final-channel delimiters and thinking models.
    # gpt-oss: Harmony special tokens are stripped in the saved texts, so the channel looks like 'analysis...assistantfinal'
    boundary = list(re.finditer(r'</think>|<\|(?:start|im_start)\|>assistant<\|(?:channel|meta_sep)\|>final(?:<\|(?:message|im_sep)\|>)?|assistantfinal', text))
    if boundary:
        text = text[boundary[-1].end():]
        result['final_boundary'] = True
    if '<think>' in text:
        result['parse_status'] = 'unfinished_thinking'
        return result
    text = re.sub(r'(?:<\|(?:im_end|fim_suffix|endoftext)\|>\s*)+$', '', text).strip()
    # The last explicit answer declaration overrides earlier candidates even if
    # malformed. A final boxed answer may override an earlier ANSWER marker.
    markers = [(m.start(), m.end(), 'answer') for m in re.finditer(r'\bANSWER\s*:\s*', text, re.I)]
    boxes = [(m.start(), m.start(), 'box') for m in re.finditer(r'\\boxed\{', text)]
    if not markers and not boxes:
        return result
    chosen = max(markers + boxes)
    if markers and chosen[2] == 'box':
        last_marker = markers[-1]
        if last_marker[0] < chosen[0] and re.fullmatch(r'[\s*$`]*(?:\\\(|\\\[)?', text[last_marker[1]:chosen[0]]):
            chosen = last_marker
    _, start, kind = chosen
    value = text[start:].strip()
    # Allow a closing code fence or bold marker on the label and a final period.
    value = re.sub(r'\s*```\s*$', '', value).strip()
    if kind == 'answer' and value.startswith('**') and value.count('**') == 1:
        value = value[2:].strip()
    # marker inside \text{ANSWER: }: the closing brace of \text follows the label directly
    if kind == 'answer' and value.startswith('}') and text[:start].rstrip().endswith('\\text{ANSWER:'):
        value = value[1:].strip()
    if value.endswith('.'):
        value = value[:-1].rstrip()
    value = _unwrap(_strip_unmatched_tail(value))
    pred = canonical_integer(value)
    is_nan = value.lower() == 'nan'
    result.update(pred=pred, nan_ans=is_nan, final_valid=pred is not None or is_nan,
                  parse_status='integer' if pred is not None else 'nan' if is_nan else 'invalid_final_answer')
    return result
