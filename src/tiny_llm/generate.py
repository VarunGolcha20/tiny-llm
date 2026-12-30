import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper
from .qwen3_week1 import Qwen3ModelWeek1
from .qwen3_week2 import Qwen3ModelWeek2
from typing import Callable


def _release_kv_cache(kv_cache):
    if kv_cache is None:
        return
    for layer in kv_cache:
        layer.release()


def simple_generate(
    model: Qwen3ModelWeek1,
    tokenizer: TokenizerWrapper,
    prompt: str,
    sampler: Callable[[mx.array], mx.array] | None,
    max_tokens: int = 256,
) -> None:
    toks=mx.array(tokenizer.encode(prompt,add_special_tokens=False))
    assert toks is not None and toks.size!=0
    def _step(model, y):
        y=y.reshape(1,y.shape[0])
        logits=model(y)
        logits = logits[:, -1, :]#1XVocab
        c=mx.max(logits,axis=-1,keepdims=True)
        lse=c+mx.log(mx.sum(mx.exp(logits-c),axis=-1,keepdims=True))
        #probs=mx.exp(logits-lse)
        if sampler is None: 
            return (logits-lse).argmax(axis=-1)
        return sampler(logits-lse)
        pass
    detokenizer=tokenizer.detokenizer
    detokenizer.reset()
    while(max_tokens>0):
        token=_step(model,toks)
        toks=mx.concatenate([toks,token])
        if token.item() == tokenizer.eos_token_id:
            break
        max_tokens-=1
        detokenizer.add_token(token.item())
        print(detokenizer.last_segment, end="", flush=True)
    detokenizer.finalize()
    print(detokenizer.last_segment, end="", flush=True)
    return None

def simple_generate_with_kv_cache(
    model: Qwen3ModelWeek2,
    tokenizer: TokenizerWrapper,
    prompt: str,
    max_tokens: int = 256,
    use_bounded_kv_capacity: bool | None = None,
) -> str:
    toks=mx.array(tokenizer.encode(prompt,add_special_tokens=False))
    assert toks is not None and toks.size!=0
    kv_cache=model.create_kv_cache()
    def _step(model, y, offset, kv_cache):
        y=y.reshape(1,y.shape[0])
        logits=model(y,offset,kv_cache)
        logits = logits[:, -1, :]#1XVocab
        c=mx.max(logits,axis=-1,keepdims=True)
        lse=c+mx.log(mx.sum(mx.exp(logits-c),axis=-1,keepdims=True))
        #probs=mx.exp(logits-lse)
        # if sampler is None: 
        return (logits-lse).argmax(axis=-1)
        # return sampler(logits-lse)
    detokenizer=tokenizer.detokenizer
    detokenizer.reset()
    token=None
    offset=len(toks)
    try:
        while(max_tokens>0):
            if(token is None):
                token=_step(model,toks,0,kv_cache)
            else:
                token=_step(model,token,offset,kv_cache)
                offset+=1
            #toks=mx.concatenate([toks,token])
            if token.item() == tokenizer.eos_token_id:
                break
            max_tokens-=1
            detokenizer.add_token(token.item())
            print(detokenizer.last_segment, end="", flush=True)
    finally:
        _release_kv_cache(kv_cache)
    detokenizer.finalize()
    print(detokenizer.last_segment, end="", flush=True)
    return detokenizer.text


def speculative_generate(
    draft_model: Qwen3ModelWeek2,
    model: Qwen3ModelWeek2,
    draft_tokenizer: TokenizerWrapper,
    tokenizer: TokenizerWrapper,
    prompt: str,
    proposal_length: int = 4,
    max_tokens: int = 256,
) -> str:
    pass
