from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import mlx.core as mx

if TYPE_CHECKING:
    from .paged_kv_cache import PagedKvMetadata


class TinyKvCache(ABC):
    @abstractmethod
    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        """
        Update the key-value cache and fetch the updated key-value cache.

        Args:
            key: The key to update the cache with.
            value: The value to update the cache with.
            mask_length: The length of the mask (only used in batching mode)
            mask: The mask to use (only used in batching mode)

        Returns:
            The updated keys, updated values, sequence length, and mask. On
            On Week 2 Day 1, the mask is passed through unchanged. Week 3 Day 1
            uses the sequence length and mask to construct a dense batch.
        """


    def release(self):
        pass

    def materialize(self):
        """Evaluate owned K/V storage without changing its logical layout."""
        pass

    def update_and_fetch_paged(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def rewind(self, n: int):
        pass


class BatchingKvCache(TinyKvCache):
    def __init__(self, max_active_requests: int, max_seq_len: int | None = None):
        self.max_active_requests = max_active_requests
        self.max_seq_len = max_seq_len

    def update_and_fetch(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        pass

    def update_and_fetch_paged(
        self,
        keys: mx.array,
        values: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> "PagedKvMetadata":
        pass

    def add_request(self, prefilled: TinyKvCache, id: int):
        pass

    def remove_request(self, id: int):
        pass


class TinyKvFullCache(TinyKvCache):
    def __init__(self, capacity: int | None = None, growth_step: int = 256):
        if capacity is not None and (
            not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 0
        ):
            raise ValueError("capacity must be a non-negative integer or None")
        if type(growth_step) is not int or growth_step <= 0:
            raise ValueError("growth_step must be a positive integer")
        self.key_values = None
        self.offset = 0
        self.capacity = capacity
        self.growth_step = growth_step
        self.logical_copy_bytes = 0
        self.physical_growth_copy_bytes = 0
        self.slice_write_bytes = 0
        self.growth_copy_bytes = 0

    @property
    def uses_capacity(self) -> bool:
        return self.capacity is not None

    @property
    def allocated_capacity(self) -> int:
        """Number of allocated slots; distinct from the optional hard bound."""
        return 0 if self.key_values is None else self.key_values[0].shape[2]
        pass

    def _logical_key_values(self) -> tuple[mx.array, mx.array]:
        """Return only initialized tokens, never the unused physical tail."""
        return self.key_values[0][:,:,:self.offset,:], self.key_values[1][:,:,:self.offset,:]
        pass

    def update_and_fetch(
        self,
        key: mx.array,
        value: mx.array,
        mask_length: int | None = None,
        mask: mx.array | str | None = None,
    ) -> tuple[mx.array, mx.array, int, Optional[mx.array]]:
        length=key.shape[2]
        end=self.offset+length
        if(self.capacity is not None and end>self.capacity):
            raise ValueError(f"capacity {self.capacity} exceeded")
        curr_capacity=self.allocated_capacity
        if(end>curr_capacity):
            new_cap = (end + self.growth_step - 1) // self.growth_step
            slots = new_cap * self.growth_step
            if self.capacity is not None: slots = min(slots, self.capacity)
            new_storage = (
                mx.zeros((key.shape[0], key.shape[1], slots, key.shape[3]), dtype=key.dtype),
                mx.zeros((value.shape[0], value.shape[1], slots, value.shape[3]), dtype=value.dtype)
            )
            if self.key_values is not None and self.offset > 0:
                new_storage[0][:,:,:self.offset,:] = self.key_values[0][:,:,:self.offset,:]
                new_storage[1][:,:,:self.offset,:] = self.key_values[1][:,:,:self.offset,:]
                copied = 2 * self.key_values[0][:,:,:self.offset,:].nbytes   # K + V prefix
                self.logical_copy_bytes += copied
                self.physical_growth_copy_bytes += copied
                self.growth_copy_bytes += copied
            self.key_values=new_storage
        self.key_values[0][:,:,self.offset:end,:] = key
        self.key_values[1][:,:,self.offset:end,:] = value
        self.slice_write_bytes += key.nbytes + value.nbytes
        self.offset=end
        return (*self._logical_key_values(), self.offset, mask)
        pass

    def materialize(self):
        pass

    def reset(self):
        """Reset logical length while retaining the allocated chunks."""
        self.offset=0
        pass

    def rewind(self, n: int):
        if type(n) is not int or n < 0 or n > self.offset: raise ValueError(f"invalid rewind {n}")
        self.offset-=n
        pass
