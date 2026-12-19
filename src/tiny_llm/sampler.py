import mlx.core as mx
import copy


def make_sampler(temp: float, top_p: float | None, top_k: int | None):
    def sample(logprobs: mx.array):
        if temp == 0:
            return mx.argmax(logprobs, axis=-1)
        if top_k is not None and top_k>0:
            if top_k>logprobs.shape[-1]:
                raise ValueError(f"top_k={top_k} is larger than the vocabulary")
            # indices of everything outside the top k (argpartition on -logprobs puts the k largest first)
            mask=mx.argpartition(-logprobs,kth=top_k-1,axis=-1)[...,top_k:]
            logprobs=mx.put_along_axis(logprobs,mask,mx.array(-mx.inf,logprobs.dtype),axis=-1)
        if top_p is not None and top_p>0:
            order=mx.argsort(-logprobs,axis=-1)                   # order[j] = vocab id of the j-th most likely token
            sorted_lp=mx.take_along_axis(logprobs,order,axis=-1)  # gather: sorted_lp[j] = logprobs[order[j]]
            probs=mx.exp(sorted_lp)
            before=mx.cumsum(probs,axis=-1)-probs                 # prob mass of all tokens ranked above j
            sorted_lp=mx.where(before<top_p,sorted_lp,-mx.inf)    # mask in sorted order; keeps the threshold-crossing token
            # scatter (inverse of the gather): out[order[j]] = sorted_lp[j]. order is a permutation,
            # so every vocab slot is overwritten; logprobs only supplies shape/dtype.
            logprobs=mx.put_along_axis(logprobs,order,sorted_lp,axis=-1)
        logprobs=logprobs/temp
        return mx.random.categorical(logprobs,axis=-1)
        pass

    return sample
